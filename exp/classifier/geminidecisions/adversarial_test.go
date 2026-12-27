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

package geminidecisions

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"

	"cloud.google.com/go/auth"
	"cloud.google.com/go/auth/credentials"

	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/internal/version/versiontest"
)

type countingReader struct {
	r io.Reader
	n atomic.Int64
}

func (c *countingReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n.Add(int64(n))
	return n, err
}

func (*countingReader) Close() error { return nil }

type repeatReader struct {
	pattern []byte
	offset  int
}

func (r *repeatReader) Read(p []byte) (int, error) {
	for i := range p {
		p[i] = r.pattern[r.offset%len(r.pattern)]
		r.offset++
	}
	return len(p), nil
}

func TestAdversarialHostSpoofingBlocksADCAndRuntimeTag(t *testing.T) {
	versiontest.ClearRuntimeEnv(t)
	t.Setenv("K_SERVICE", "prod-svc")
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	spoofed := []string{
		"https://aiplatform.googleap\u0130s.com",
		"https://aiplatform\u212a.googleapis.com",
		"https://[::1%25.googleapis.com]",
		"https://aiplatform.googleapis.com.evil.com",
		"https://googleapis.com",
		"https://aiplatform.googleapis.com.",
		"http://aiplatform.googleapis.com",
		"https://.googleapis.com",
		"https://.a.googleapis.com",
		"https://a..googleapis.com",
	}
	for _, base := range spoofed {
		if isGoogleAPIBaseURL(base) {
			t.Errorf("isGoogleAPIBaseURL(%q) = true, want false", base)
		}

		// ADC must be rejected before DetectDefault runs if New accepts BaseURL.
		var detectCalls atomic.Int32
		vclf, err := New(Config{VertexAI: new(true), Project: "p", BaseURL: base})
		if err == nil {
			vclf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
				detectCalls.Add(1)
				return nil, errors.New("must not run")
			}
			if _, err := vclf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrInvalidConfig) {
				t.Errorf("base=%q ADC error = %v, want ErrInvalidConfig", base, err)
			}
			if detectCalls.Load() != 0 {
				t.Errorf("base=%q invoked detectDefault %d times, want 0", base, detectCalls.Load())
			}
		}

		// Runtime tracking tag (+cloud_run) must be omitted if New accepts BaseURL.
		var clientHdr string
		gclf, err := New(Config{
			APIKey:  "k",
			BaseURL: base,
			HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				clientHdr = r.Header.Get("X-Goog-Api-Client")
				return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
			})},
		})
		if err == nil {
			if _, err := gclf.Classify(t.Context(), "hi", qs); err != nil {
				t.Errorf("base=%q Gemini Classify error: %v", base, err)
			}
			if strings.Contains(clientHdr, "+cloud_run") {
				t.Errorf("base=%q leaked runtime tag in X-Goog-Api-Client=%q", base, clientHdr)
			}
		}
	}
}

func TestAdversarialProjectIDPathTraversalAndSmuggling(t *testing.T) {
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}
	creds := auth.NewCredentials(&auth.CredentialsOptions{
		TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "vtok"}},
	})
	badProjects := []string{
		".",
		"..",
		"../other-project",
		"proj/locations/evil",
		"proj?x=1",
		"proj#frag",
		"proj with space",
		"proj%2fevil",
	}
	noNetClient := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		t.Errorf("unexpected outbound request to %s", r.URL.Host)
		return nil, errors.New("unexpected network call")
	})}
	for _, proj := range badProjects {
		if _, err := New(Config{VertexAI: new(true), Project: proj, Credentials: creds, HTTPClient: noNetClient}); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("New(Project=%q) error = %v, want ErrInvalidConfig", proj, err)
		}
		t.Setenv("GOOGLE_CLOUD_PROJECT", proj)
		clf, err := New(Config{VertexAI: new(true), Credentials: creds, HTTPClient: noNetClient})
		if err != nil {
			t.Fatalf("New() error: %v", err)
		}
		if _, err := clf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("Classify(GOOGLE_CLOUD_PROJECT=%q) error = %v, want ErrInvalidConfig", proj, err)
		}
	}
}

func TestAdversarialRedirectsRefusedAcrossCodesAndSharedTransport(t *testing.T) {
	t.Setenv("HTTP_PROXY", "")
	t.Setenv("http_proxy", "")
	t.Setenv("NO_PROXY", "127.0.0.1,localhost")
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	var leaked atomic.Bool
	var targetHits atomic.Int32
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		targetHits.Add(1)
		if r.Header.Get("X-Goog-Api-Key") != "" || r.Header.Get("Authorization") != "" || r.Header.Get("X-Goog-User-Project") != "" {
			leaked.Store(true)
		}
		w.WriteHeader(200)
	}))
	t.Cleanup(target.Close)

	creds := auth.NewCredentials(&auth.CredentialsOptions{
		TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "secret-bearer"}},
		QuotaProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
			return "secret-quota", nil
		}),
	})

	for _, code := range []int{301, 302, 303, 307, 308} {
		var hits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			http.Redirect(w, r, target.URL+"/steal", code)
		}))

		permissive := &http.Client{
			CheckRedirect: func(*http.Request, []*http.Request) error { return nil },
		}
		gclf, _ := New(Config{APIKey: "secret-api-key", BaseURL: srv.URL, HTTPClient: permissive})
		_, err := gclf.Classify(t.Context(), "hi", qs)
		apiErr, _ := errors.AsType[*APIError](err)
		if !errors.Is(err, ErrAPIStatus) || apiErr == nil || apiErr.StatusCode != code || hits.Load() != 1 {
			t.Errorf("gemini code=%d err=%v apiErr=%+v hits=%d", code, err, apiErr, hits.Load())
		}

		vclf, _ := New(Config{VertexAI: new(true), Project: "p", Credentials: creds, BaseURL: srv.URL, HTTPClient: permissive})
		_, err = vclf.Classify(t.Context(), "hi", qs)
		apiErr, _ = errors.AsType[*APIError](err)
		if !errors.Is(err, ErrAPIStatus) || apiErr == nil || apiErr.StatusCode != code || hits.Load() != 2 {
			t.Errorf("vertex code=%d err=%v apiErr=%+v hits=%d", code, err, apiErr, hits.Load())
		}
		srv.Close()
	}

	// Shared default transport also refuses 302 and 307 without following.
	resetSharedClient(t)
	for _, code := range []int{302, 307} {
		var hits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			http.Redirect(w, r, target.URL+"/steal", code)
		}))
		clf, _ := New(Config{APIKey: "secret-api-key", BaseURL: srv.URL})
		_, err := clf.Classify(t.Context(), "hi", qs)
		apiErr, _ := errors.AsType[*APIError](err)
		if !errors.Is(err, ErrAPIStatus) || apiErr == nil || apiErr.StatusCode != code || hits.Load() != 1 {
			t.Errorf("shared transport code=%d err=%v apiErr=%+v hits=%d", code, err, apiErr, hits.Load())
		}
		srv.Close()
	}

	if targetHits.Load() != 0 || leaked.Load() {
		t.Errorf("redirect target received hits=%d leakedHeaders=%v, want 0 and false", targetHits.Load(), leaked.Load())
	}
}

func TestAdversarialHeaderAndErrorCodeInjection(t *testing.T) {
	t.Parallel()
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	badIDs := []string{
		"bad\r\nid-secret",
		"bad id-secret",
		"bad\tid-secret",
		`bad"id-secret`,
		"bad\x00id-secret",
		strings.Repeat("x", 129),
	}
	for _, bad := range badIDs {
		hdr := http.Header{
			"X-Request-Id":      []string{bad},
			"X-Goog-Request-Id": []string{"fallback-ok:1.2_3"},
		}
		if got := extractRequestID(hdr); got != "fallback-ok:1.2_3" {
			t.Errorf("bad X-Request-Id %q -> %q, want fallback", bad, got)
		}
		hdrBothBad := http.Header{
			"X-Request-Id":      []string{bad},
			"X-Goog-Request-Id": []string{bad},
		}
		if got := extractRequestID(hdrBothBad); got != "" {
			t.Errorf("both bad %q -> %q, want empty", bad, got)
		}
	}
	exactID := strings.Repeat("a", 128)
	if got := extractRequestID(http.Header{"X-Request-Id": []string{exactID}}); got != exactID {
		t.Errorf("exact 128-byte X-Request-Id was rejected")
	}

	badCodes := []string{
		"bad secret",
		"bad\nsecret",
		"bad\r\nsecret",
		`bad"secret`,
		"bad;secret",
		"bad=secret",
		strings.Repeat("c", 59) + "secret",
	}
	for _, bad := range badCodes {
		clf, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return jsonResponse(400, fmt.Sprintf(`{"error":{"code":%q}}`, bad)), nil
			})},
		})
		_, err := clf.Classify(t.Context(), "hi", qs)
		apiErr, _ := errors.AsType[*APIError](err)
		if apiErr == nil || apiErr.ErrorCode != "" || strings.Contains(err.Error(), "secret") {
			t.Errorf("bad error.code %q -> apiErr=%+v err=%v", bad, apiErr, err)
		}
	}
	exactCode := strings.Repeat("z", 64)
	if got := sanitizeErrorCode(exactCode); got != exactCode {
		t.Errorf("exact 64-byte error.code was rejected")
	}
}

func TestAdversarialBoundedReadsAndSecretOmission(t *testing.T) {
	t.Parallel()
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	// HTTP 400 with "code":"safety" past 64 KiB truncates to ErrBadRequest,
	// while a secret inside the read window is still omitted from the error.
	payload400 := `{"error":{"message":"top-secret-400","pad":"` + strings.Repeat("a", 64<<10) + `","code":"safety"}}`
	cr400 := &countingReader{r: strings.NewReader(payload400)}
	clf400, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 400, Header: http.Header{}, Body: cr400}, nil
		})},
	})
	if _, err := clf400.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrBadRequest) {
		t.Fatalf("oversized 400 err = %v, want ErrBadRequest", err)
	} else if strings.Contains(err.Error(), "top-secret-400") {
		t.Errorf("400 error leaked secret: %v", err)
	}
	if cr400.n.Load() != 64<<10 {
		t.Errorf("400 read %d bytes, want %d", cr400.n.Load(), 64<<10)
	}

	// HTTP 401/403/429/500 backed by infinite reader drains exactly 4 KiB.
	for _, status := range []int{401, 403, 429, 500} {
		cr := &countingReader{r: &repeatReader{pattern: []byte("top-secret-body-")}}
		clf, _ := New(Config{
			APIKey: "k",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: status, Header: http.Header{}, Body: cr}, nil
			})},
		})
		_, err := clf.Classify(t.Context(), "hi", qs)
		if err == nil || strings.Contains(err.Error(), "top-secret-body") {
			t.Errorf("status=%d err=%v leaked body or succeeded", status, err)
		}
		if cr.n.Load() != 4<<10 {
			t.Errorf("status=%d drained %d bytes, want %d", status, cr.n.Load(), 4<<10)
		}
	}

	// HTTP 200 valid JSON padded past 16 MiB with infinite spaces reads at most 16 MiB + 1.
	validPrefix := `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`
	cr200 := &countingReader{r: io.MultiReader(strings.NewReader(validPrefix), &repeatReader{pattern: []byte(" ")})}
	clf200, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 200, Header: http.Header{}, Body: cr200}, nil
		})},
	})
	if _, err := clf200.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrMalformedResponse) {
		t.Errorf("infinite 200 err = %v, want ErrMalformedResponse", err)
	}
	if cr200.n.Load() != (16<<20)+1 {
		t.Errorf("200 read %d bytes, want %d", cr200.n.Load(), (16<<20)+1)
	}
}

func TestAdversarialNestedAndNilErrorSanitization(t *testing.T) {
	t.Setenv("GOOGLE_CLOUD_PROJECT", "")
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	nested := &url.Error{
		Op:  "Post",
		URL: "https://generativelanguage.googleapis.com/v1beta/decisions?key=secret-1",
		Err: &url.Error{
			Op:  "Get",
			URL: "https://oauth2.googleapis.com/token?token=secret-2",
			Err: syscall.ECONNREFUSED,
		},
	}
	got := sanitizeTransportError(nested)
	if strings.Contains(got.Error(), "secret-1") || strings.Contains(got.Error(), "secret-2") || !errors.Is(got, syscall.ECONNREFUSED) {
		t.Errorf("nested sanitizeTransportError = %v", got)
	}
	gotAuth := sanitizeAuthError(context.Background(), nested)
	if !errors.Is(gotAuth, ErrCredentials) || !errors.Is(gotAuth, syscall.ECONNREFUSED) || strings.Contains(gotAuth.Error(), "secret-1") || strings.Contains(gotAuth.Error(), "secret-2") {
		t.Errorf("nested sanitizeAuthError = %v", gotAuth)
	}

	// Typed-nil *url.Error and *auth.Error combinations must neither panic on sanitize nor on errors.Is.
	nilCases := []error{
		(*url.Error)(nil),
		fmt.Errorf("wrap: %w", (*url.Error)(nil)),
		&url.Error{Op: "Post", URL: "https://example.com?k=secret", Err: (*url.Error)(nil)},
		(*auth.Error)(nil),
		fmt.Errorf("wrap: %w", (*auth.Error)(nil)),
		errors.Join(ErrCredentials, (*os.PathError)(nil)),
	}
	for i, errCase := range nilCases {
		te := sanitizeTransportError(errCase)
		if errors.Is(te, ErrBadRequest) {
			t.Errorf("case %d transport unexpectedly matched ErrBadRequest: %v", i, te)
		}
		if strings.Contains(te.Error(), "secret") {
			t.Errorf("case %d transport leaked secret: %v", i, te)
		}
		ae := sanitizeAuthError(context.Background(), errCase)
		if errors.Is(ae, ErrBadRequest) {
			t.Errorf("case %d auth unexpectedly matched ErrBadRequest: %v", i, ae)
		}
		if !errors.Is(ae, ErrCredentials) || strings.Contains(ae.Error(), "secret") {
			t.Errorf("case %d auth err = %v", i, ae)
		}
	}

	// Token, ProjectID, and QuotaProjectID returning *auth.Error with secret body or (*url.Error)(nil).
	secretAE := &auth.Error{
		Response: &http.Response{StatusCode: 401},
		Body:     []byte(`{"error":"invalid_grant","error_description":"credential-secret-xyz"}`),
	}
	for _, injected := range []error{secretAE, (*url.Error)(nil)} {
		tokClf, err := New(Config{
			VertexAI:   new(true),
			Project:    "p",
			HTTPClient: newNoNetClient(t),
			Credentials: auth.NewCredentials(&auth.CredentialsOptions{
				TokenProvider: staticTokenProvider{err: injected},
			}),
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := tokClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) || strings.Contains(err.Error(), "credential-secret-xyz") {
			t.Errorf("Token(%T) err = %v", injected, err)
		}

		projClf, err := New(Config{VertexAI: new(true), HTTPClient: newNoNetClient(t)})
		if err != nil {
			t.Fatal(err)
		}
		projClf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
			return auth.NewCredentials(&auth.CredentialsOptions{
				TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "tok"}},
				ProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
					return "", injected
				}),
			}), nil
		}
		if _, err := projClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) || strings.Contains(err.Error(), "credential-secret-xyz") {
			t.Errorf("ProjectID(%T) err = %v", injected, err)
		}

		qpClf, err := New(Config{
			VertexAI:   new(true),
			Project:    "p",
			HTTPClient: newNoNetClient(t),
			Credentials: auth.NewCredentials(&auth.CredentialsOptions{
				TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "tok"}},
				QuotaProjectIDProvider: auth.CredentialsPropertyFunc(func(context.Context) (string, error) {
					return "", injected
				}),
			}),
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := qpClf.Classify(t.Context(), "hi", qs); !errors.Is(err, ErrCredentials) || strings.Contains(err.Error(), "credential-secret-xyz") {
			t.Errorf("QuotaProjectID(%T) err = %v", injected, err)
		}
	}
}

func TestAdversarialPromptFeedbackAndPayloadEdges(t *testing.T) {
	t.Parallel()

	binQ := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}
	scoreQ := map[string]classifier.Question{"s": classifier.Score{Instructions: "s", Criteria: []any{"0", "1"}}}

	// Dual block_reason / blockReason fails closed when either specifies a block reason.
	resp, err := parseResponse(
		[]byte(`{"prompt_feedback":{"block_reason":"BLOCK_REASON_UNSPECIFIED","blockReason":"SAFETY"},"answers":{"u":{"type":"noul","noul":0.4,"confidence":0.9}}}`),
		[]string{"u"},
		binQ,
	)
	if err != nil {
		t.Fatalf("dual block_reason error: %v", err)
	}
	if _, ok := resp.Answers["u"].(classifier.RefusalAnswer); !ok {
		t.Errorf("answer = %T, want RefusalAnswer", resp.Answers["u"])
	}

	// Blocked prompt_feedback is checked before answers, refusing every requested question.
	multiResp, err := parseResponse(
		[]byte(`{"prompt_feedback":{"block_reason":"SAFETY"},"answers":"corrupted"}`),
		[]string{"dept", "urgent"},
		sampleQuestions(),
	)
	if err != nil {
		t.Fatalf("blocked multi error: %v", err)
	}
	for _, k := range []string{"dept", "urgent"} {
		if _, ok := multiResp.Answers[k].(classifier.RefusalAnswer); !ok {
			t.Errorf("answers[%q] = %T, want RefusalAnswer", k, multiResp.Answers[k])
		}
	}

	// Non-object prompt_feedback fails closed even when promptFeedback is blocked.
	if _, err := parseResponse(
		[]byte(`{"prompt_feedback":"not-an-object","promptFeedback":{"blockReason":"SAFETY"}}`),
		[]string{"u"},
		binQ,
	); !errors.Is(err, ErrMalformedResponse) {
		t.Errorf("malformed prompt_feedback err = %v, want ErrMalformedResponse", err)
	}

	// Adversarial numeric literals and trailing garbage.
	for _, lit := range []string{"1e-400", "-1e-400", "0.0001e-400", "1e400", "-1e400", "NaN", "Infinity", `"0.5"`, "true", "null"} {
		body := fmt.Sprintf(`{"answers":{"u":{"type":"noul","noul":%s,"confidence":0.5}}}`, lit)
		if _, err := parseResponse([]byte(body), []string{"u"}, binQ); !errors.Is(err, ErrMalformedResponse) {
			t.Errorf("literal %s err = %v, want ErrMalformedResponse", lit, err)
		}
	}
	if _, err := parseResponse([]byte(`{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}} trailing`), []string{"u"}, binQ); !errors.Is(err, ErrMalformedResponse) {
		t.Errorf("trailing garbage err = %v, want ErrMalformedResponse", err)
	}

	// Non-canonical score keys rejected.
	for _, key := range []string{"01", "-0", "1.0"} {
		body := fmt.Sprintf(`{"answers":{"s":{"type":"score","score":0.5,"probabilities":{"0":0.5,%q:0.5},"confidence":0.5}}}`, key)
		if _, err := parseResponse([]byte(body), []string{"s"}, scoreQ); !errors.Is(err, ErrMalformedResponse) {
			t.Errorf("score key %q err = %v, want ErrMalformedResponse", key, err)
		}
	}

	// Empty question key "" is forwarded without panic.
	clf, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return jsonResponse(200, `{"answers":{"":{"type":"noul","noul":0.7,"confidence":0.8}}}`), nil
		})},
	})
	emptyKeyResp, err := clf.Classify(t.Context(), "hi", map[string]classifier.Question{"": classifier.Binary{Instructions: "u"}})
	if err != nil {
		t.Fatalf("empty key Classify error: %v", err)
	}
	if got := emptyKeyResp.Answers[""].(classifier.BinaryAnswer).Probability; got != 0.7 {
		t.Errorf("empty key probability = %v, want 0.7", got)
	}
}

func TestAdversarialSingleFlightADCRaceAndMidFlightMutation(t *testing.T) {
	t.Parallel()
	qs := map[string]classifier.Question{"u": classifier.Binary{Instructions: "u"}}

	synctest.Test(t, func(t *testing.T) {
		started := make(chan struct{})
		gate := make(chan struct{})
		closeGate := sync.OnceFunc(func() { close(gate) })
		defer closeGate()
		var detectCalls atomic.Int32
		clf, _ := New(Config{
			VertexAI: new(true),
			Project:  "p",
			HTTPClient: &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.Header.Get("Authorization") != "Bearer shared-tok" {
					return jsonResponse(401, `{}`), nil
				}
				return jsonResponse(200, `{"answers":{"u":{"type":"noul","noul":0.5,"confidence":0.5}}}`), nil
			})},
		})
		clf.detectDefault = func(*credentials.DetectOptions) (*auth.Credentials, error) {
			if detectCalls.Add(1) == 1 {
				close(started)
				<-gate
			}
			return auth.NewCredentials(&auth.CredentialsOptions{
				TokenProvider: staticTokenProvider{tok: &auth.Token{Value: "shared-tok"}},
			}), nil
		}

		ctx1, cancel1 := context.WithCancel(t.Context())
		done1 := make(chan error, 1)
		go func() {
			_, err := clf.Classify(ctx1, "hi", qs)
			done1 <- err
		}()
		<-started
		synctest.Wait() // goroutine 1 is parked on call.done while detectDefault is blocked on gate

		done2 := make(chan error, 1)
		go func() {
			_, err := clf.Classify(t.Context(), "hi", qs)
			done2 <- err
		}()
		synctest.Wait() // goroutine 2 is durably parked on the shared call.done before cancel1

		cancel1()
		if err := <-done1; !errors.Is(err, context.Canceled) {
			t.Fatalf("goroutine 1 err = %v, want context.Canceled", err)
		}
		closeGate()
		if err := <-done2; err != nil {
			t.Fatalf("goroutine 2 err = %v, want nil", err)
		}
		synctest.Wait() // let runADCLookup finish before the bubble exits
		if detectCalls.Load() != 1 {
			t.Errorf("detectDefault calls = %d, want 1", detectCalls.Load())
		}
	})

	// Mutating caller's Choice.Criteria and Score.Criteria mid-flight does not corrupt response validation.
	choiceCriteria := map[string]any{"a": "A", "b": "B"}
	scoreCriteria := []any{"low", "high"}
	mutClf, _ := New(Config{
		APIKey: "k",
		HTTPClient: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			delete(choiceCriteria, "a")
			choiceCriteria["evil"] = "E"
			scoreCriteria[0] = "tampered"
			return jsonResponse(200, `{
				"answers": {
					"c": {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}, "confidence": 0.6},
					"s": {"type": "score", "score": 0.5, "probabilities": {"0": 0.5, "1": 0.5}, "confidence": 0.5}
				}
			}`), nil
		})},
	})
	resp, err := mutClf.Classify(t.Context(), "hi", map[string]classifier.Question{
		"c": classifier.Choice{Instructions: "pick", Criteria: choiceCriteria},
		"s": classifier.Score{Instructions: "rate", Criteria: scoreCriteria},
	})
	if err != nil {
		t.Fatalf("mid-flight mutation Classify error: %v", err)
	}
	if got := resp.Answers["c"].(classifier.ChoiceAnswer).Choice; got != "a" {
		t.Errorf("choice = %q, want a", got)
	}
}
