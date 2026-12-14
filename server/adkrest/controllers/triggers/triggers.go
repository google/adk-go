// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package triggers

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"regexp"
	"strings"
	"time"

	"github.com/gorilla/mux"
	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/artifact"
	"google.golang.org/adk/memory"
	"google.golang.org/adk/runner"
	"google.golang.org/adk/server/adkrest/controllers"
	"google.golang.org/adk/server/adkrest/internal/models"
	"google.golang.org/adk/session"
)

type RetriableRunner struct {
	sessionService  session.Service
	agentLoader     agent.Loader
	memoryService   memory.Service
	artifactService artifact.Service
	pluginConfig    runner.PluginConfig
	triggerConfig   TriggerConfig
}

func (r *RetriableRunner) RunAgent(ctx context.Context, appName, userID, messageContent string) ([]*session.Event, error) {
	// Each retry = new session
	sessReq := &session.CreateRequest{
		AppName: appName,
		UserID:  userID,
	}
	sessResp, err := r.sessionService.Create(ctx, sessReq)
	if err != nil {
		return nil, fmt.Errorf("failed to create session: %v", err)
	}

	userMessage := genai.Content{
		Role: "user",
		Parts: []*genai.Part{
			{Text: messageContent},
		},
	}

	curAgent, err := r.agentLoader.LoadAgent(appName)
	if err != nil {
		return nil, fmt.Errorf("failed to load agent: %v", err)
	}

	runR, err := runner.New(runner.Config{
		AppName:         appName,
		Agent:           curAgent,
		SessionService:  r.sessionService,
		MemoryService:   r.memoryService,
		ArtifactService: r.artifactService,
		PluginConfig:    r.pluginConfig,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create runner: %v", err)
	}

	return r.runAgentWithRetry(ctx, runR, sessResp.Session.UserID(), sessResp.Session.ID(), &userMessage)
}

// runAgentWithRetry uses exponential backoff with jitter to handle 429 rate-limit errors.
// After MaxRetries is exhausted, raises an error to signal the upstream service (Pub/Sub, Eventarc) to retry at a higher level.
func (r *RetriableRunner) runAgentWithRetry(ctx context.Context, runR *runner.Runner, userID, sessionID string, userMessage *genai.Content) ([]*session.Event, error) {
	var runErr error
	events := []*session.Event{}
	for i := 0; i <= r.triggerConfig.MaxRetries; i++ {
		resp := runR.Run(ctx, userID, sessionID, userMessage, agent.RunConfig{StreamingMode: agent.StreamingModeNone})

		isThrottled := false
		for event, err := range resp {
			if err != nil {
				runErr = err
				if isResourceExhausted(err) {
					isThrottled = true
				}
				break
			}
			events = append(events, event)
		}

		if !isThrottled && runErr == nil {
			return events, nil // Success
		}

		if i < r.triggerConfig.MaxRetries && isThrottled {
			delay := calculateBackoff(i, r.triggerConfig.BaseDelay, r.triggerConfig.MaxDelay)
			select {
			case <-time.After(delay):
			case <-ctx.Done():
				return nil, ctx.Err()
			}
			runErr = nil // Clear error for next attempt
			continue
		}
		break // Not throttled (but error raised) or max retries reached
	}
	return nil, runErr
}

func respondError(w http.ResponseWriter, code int, msg string) {
	resp := models.TriggerResponse{Status: msg}
	controllers.EncodeJSONResponse(resp, code, w)
}

func respondSuccess(w http.ResponseWriter) {
	resp := models.TriggerResponse{Status: "success"}
	controllers.EncodeJSONResponse(resp, http.StatusOK, w)
}

// end429 ends a 429 match: the end of the text, an ASCII character other than
// a letter, a digit, '_', '-', '.', ',', '%' or '/', or a '.' or ',' that no
// digit follows. A non-ASCII character does not end it, so "429µs" is a
// duration.
const end429 = `(?:$|[^\w.,%/\-\x{80}-\x{10FFFF}]|[.,](?:$|\D))`

// exitStatus matches the label of a process exit status ("exit status 429",
// "exited with status 429"), which isResourceExhausted removes so that the
// status alternative does not read the exit status as an HTTP one.
var exitStatus = regexp.MustCompile(`(?i)\bexit(?:ed)?(?: with)?[ -]status`)

// rateLimitText matches a 429 only where it is written as a status: next to a
// reason phrase ("429 Too Many Requests", "429: Quota Exceeded", "rate limited
// (429)"), after a status or code field ("status_code=429", "httpStatus: 429",
// "error code 429", "(code: 429)", "map[code:429"), after HTTP ("HTTP/1.1
// 429"), in genai's "Error 429," and googleapi's "Error 429:", as a JSON error
// object's "code", and in the Google auth and metadata clients' token errors.
// It also matches gRPC's ResourceExhausted code.
//
// adk-python's _is_transient_error in trigger_routes.py also matches the bare
// digits and phrases such as "rate limit" and "quota"; this does not, because
// each retry reruns the whole agent on the same session.
var rateLimitText = regexp.MustCompile(
	`(?i:(?:^|[^\w:.])429[ \t]*(?:[-:][ \t]*)?\(?(?:too[ _]many[ _]requests|rate[ _]limit|quota[ _]exceeded|slow[ _]?down|resource[ _]exhausted))` +
		`|(?i:\bmessage:429[ \t]*(?:[-:][ \t]*)?\(?(?:too[ _]many[ _]requests|rate[ _]limit|quota[ _]exceeded|slow[ _]?down|resource[ _]exhausted))` +
		`|(?i:\b(?:too many requests|rate[ -]limit(?:ed|ing)?(?: (?:exceeded|reached))?|quota exceeded|resource[ _]exhausted|slow ?down)[ \t]*(?:[-:,][ \t]*)?(?:\(429\)|\[429\]|429(?:$|[\r\n;,:")\]]|\.(?:$|\D))))` +
		`|(?i:\b(?:http_?|response_?)?status(?:[ _-]?code)?"?(?:[ \t]*[:=][ \t]*|[ \t]+)(?:"429"|429))` + end429 +
		`|(?i:(?:\b(?:error|response|http)[ _-]?code"?|(?:^|[(\[{,;][ \t]*|:[ \t]+)code)(?:[ \t]*[:=][ \t]*|[ \t]+)(?:"429"|429))` + end429 +
		`|(?i:\bhttp(?:/\d(?:\.\d)?)?(?:[ \t]+error)?(?:[ \t]*:[ \t]+|[ \t]+)429)` + end429 +
		`|(?i:\berror 429[,:](?:$|\D))` +
		`|(?i:(?:"error"\s*:\s*|error while streaming:\s*)\{(?:[^{}]|\{[^{}]*\})*"code"\s*:\s*(?:"429"|429))` + end429 +
		`|(?i:\b(?:cannot fetch token|compute: received):?[ \t]+429)` + end429 +
		`|ResourceExhausted`,
)

// isResourceExhausted reports whether err is a rate limit worth retrying. It
// reads err.Error(), so a wrapper that replaces its cause's text hides a rate
// limit.
func isResourceExhausted(err error) bool {
	if err == nil {
		return false
	}
	text := err.Error()
	// Every rateLimitText match contains one of these. Checking them first
	// keeps the regexp off long error bodies that cannot match.
	if !strings.Contains(text, "429") && !strings.Contains(text, "ResourceExhausted") {
		return false
	}
	return rateLimitText.MatchString(exitStatus.ReplaceAllLiteralString(text, "#"))
}

func calculateBackoff(attempt int, base, maxDelay time.Duration) time.Duration {
	backoff := float64(base) * math.Pow(2, float64(attempt))
	delay := min(time.Duration(backoff), maxDelay)
	jitter := time.Duration(rand.Float64() * float64(delay) * 0.5)
	return delay + jitter
}

// Resolve the target app name from the request.
func appName(r *http.Request) (string, error) {
	vars := mux.Vars(r)
	appName := vars["app_name"]
	if appName == "" {
		return "", fmt.Errorf("no application name provided")
	}
	return appName, nil
}
