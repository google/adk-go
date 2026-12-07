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

package model_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

type scriptedLiveModel struct{}

func (scriptedLiveModel) Name() string { return "gemini-3.8-live" }

func (scriptedLiveModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (scriptedLiveModel) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {}
}

func (scriptedLiveModel) Connect(_ context.Context, req *model.LLMRequest) (model.LiveConnection, error) {
	conn := &scriptedLiveConn{
		instruction: "initial instruction",
		tools:       []string{"lookup_order"},
		inbox:       make(chan *model.LLMResponse, 4),
	}
	if req != nil && req.Config != nil && req.Config.SystemInstruction != nil && len(req.Config.SystemInstruction.Parts) > 0 {
		conn.instruction = req.Config.SystemInstruction.Parts[0].Text
	}
	return conn, nil
}

type scriptedLiveConn struct {
	mu          sync.Mutex
	instruction string
	tools       []string
	closed      bool
	inbox       chan *model.LLMResponse
}

func (c *scriptedLiveConn) SendHistory(context.Context, []*genai.Content) error { return nil }
func (c *scriptedLiveConn) SendRealtime(context.Context, any) error             { return nil }
func (c *scriptedLiveConn) SendAudioStreamEnd(context.Context) error            { return nil }

func (c *scriptedLiveConn) SendContextUpdate(_ context.Context, update model.LiveContextUpdate) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return model.ErrLiveConnectionClosed
	}
	if update.SystemInstruction != "" {
		c.instruction = update.SystemInstruction
	}
	if update.Tools != nil {
		c.tools = nil
		for _, t := range update.Tools {
			if t == nil {
				continue
			}
			for _, d := range t.FunctionDeclarations {
				c.tools = append(c.tools, d.Name)
			}
		}
	}
	return nil
}

func (c *scriptedLiveConn) SendContent(_ context.Context, content *genai.Content, partial bool) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return model.ErrLiveConnectionClosed
	}
	if partial || content == nil {
		return nil
	}
	summary := fmt.Sprintf("instruction=%q tools=%v", c.instruction, c.tools)
	c.inbox <- &model.LLMResponse{
		Content:      genai.NewContentFromText(summary, genai.RoleModel),
		TurnComplete: true,
	}
	return nil
}

func (c *scriptedLiveConn) Recv(ctx context.Context) (*model.LLMResponse, error) {
	select {
	case resp, ok := <-c.inbox:
		if !ok {
			return nil, model.ErrLiveConnectionClosed
		}
		return resp, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (c *scriptedLiveConn) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.closed {
		c.closed = true
		close(c.inbox)
	}
	return nil
}

// LiveConnector opens a bidirectional LiveConnection, and SendContextUpdate
// updates the open session's system instruction or declared tools without
// reconnecting. An empty SystemInstruction keeps the current instruction; a
// nil Tools slice keeps current tools, while a non-nil empty slice clears them.
// Once Close is called, Recv returns ErrLiveConnectionClosed.
func ExampleLiveConnector() {
	ctx := context.Background()
	var llm model.LLM = scriptedLiveModel{}

	connector, ok := llm.(model.LiveConnector)
	if !ok {
		log.Fatal("model does not support live sessions")
	}
	conn, err := connector.Connect(ctx, &model.LLMRequest{Model: llm.Name()})
	if err != nil {
		log.Fatal(err)
	}

	// Replace the system instruction while keeping current tools (Tools: nil).
	if err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{
		SystemInstruction: "Answer in French.",
	}); err != nil {
		log.Fatal(err)
	}
	if err := conn.SendContent(ctx, genai.NewContentFromText("Hello", genai.RoleUser), false); err != nil {
		log.Fatal(err)
	}
	resp, err := conn.Recv(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("turn 1:", resp.Content.Parts[0].Text)

	// Clear all declared tools while keeping the system instruction (SystemInstruction: "").
	if err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{
		Tools: []*genai.Tool{},
	}); err != nil {
		log.Fatal(err)
	}
	if err := conn.SendContent(ctx, genai.NewContentFromText("Hello again", genai.RoleUser), false); err != nil {
		log.Fatal(err)
	}
	resp, err = conn.Recv(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("turn 2:", resp.Content.Parts[0].Text)

	if err := conn.Close(); err != nil {
		log.Fatal(err)
	}
	_, err = conn.Recv(ctx)
	fmt.Println("recv after close is ErrLiveConnectionClosed:", errors.Is(err, model.ErrLiveConnectionClosed))

	// Output:
	// turn 1: instruction="Answer in French." tools=[lookup_order]
	// turn 2: instruction="Answer in French." tools=[]
	// recv after close is ErrLiveConnectionClosed: true
}
