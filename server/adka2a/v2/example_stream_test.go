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

package adka2a_test

import (
	"context"
	"fmt"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// newGreeterExecutor returns an executor of the agent "greeter" whose runner answers "hello", configured by cfg.
func newGreeterExecutor(cfg adka2a.ExecutorConfig) (*adka2a.Executor, error) {
	greeter, err := agent.New(agent.Config{Name: "greeter"})
	if err != nil {
		return nil, err
	}
	cfg.RunnerProvider = func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (adka2a.RunnerConfig, adka2a.Runner, error) {
		return adka2a.RunnerConfig{AppName: "example", Agent: greeter, SessionService: session.InMemoryService()}, helloRunner{}, nil
	}
	return adka2a.NewExecutor(cfg), nil
}

// greeterRequest is a request that starts the task task-1 in ctx-1 with the text "hi".
func greeterRequest() *a2asrv.ExecutorContext {
	task := a2a.TaskInfo{TaskID: "task-1", ContextID: "ctx-1"}
	return &a2asrv.ExecutorContext{
		TaskID:    task.TaskID,
		ContextID: task.ContextID,
		Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi")),
	}
}

func ExampleExecutorConfig_stream() {
	// The zero value of Stream picks the stream per request.
	executor, err := newGreeterExecutor(adka2a.ExecutorConfig{})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	withoutExtension := context.Background()
	withExtension, _ := a2asrv.NewCallContext(context.Background(), a2asrv.NewServiceParams(map[string][]string{
		a2a.SvcParamExtensions: {adka2a.ADKExtensionURI},
	}))
	for _, ctx := range []context.Context{withoutExtension, withExtension} {
		for event, err := range executor.Execute(ctx, greeterRequest()) {
			if err != nil {
				fmt.Println("error:", err)
				return
			}
			// The first event is the submitted Task; only the new stream marks it with the extension key.
			if _, ok := event.Meta()[adka2a.ADKExtensionURI]; ok {
				fmt.Println("new")
			} else {
				fmt.Println("legacy")
			}
			break
		}
	}

	// Output:
	// legacy
	// new
}

func ExampleExecutorConfig_legacyEventConverter() {
	executor, err := newGreeterExecutor(adka2a.ExecutorConfig{
		LegacyEventConverter: func(ctx adka2a.InterceptorContext, event *session.Event, partConverter adka2a.GenAIPartConverter) ([]a2a.Event, error) {
			// Start from the default conversion; a converter may add, change or drop events here.
			return adka2a.LegacyEventToA2AEvents(ctx, event, partConverter)
		},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	state := func(s a2a.TaskState) string {
		return strings.ToLower(strings.TrimPrefix(string(s), "TASK_STATE_"))
	}
	for event, err := range executor.Execute(context.Background(), greeterRequest()) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		switch v := event.(type) {
		case *a2a.Task:
			fmt.Println("task:" + state(v.Status.State))
		case *a2a.TaskStatusUpdateEvent:
			fmt.Println("status:" + state(v.Status.State))
		case *a2a.TaskArtifactUpdateEvent:
			fmt.Println("artifact")
		}
	}

	// Output:
	// task:submitted
	// status:working
	// status:working
	// artifact
	// status:completed
}
