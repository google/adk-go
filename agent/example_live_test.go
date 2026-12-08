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

package agent_test

import (
	"context"
	"errors"
	"fmt"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
)

// describeLiveRequest returns a one-line description of req.
func describeLiveRequest(req agent.LiveRequest) string {
	switch {
	case req.Close:
		return "close"
	case req.AudioStreamEnd:
		return "audio stream end"
	case req.Content != nil:
		return fmt.Sprintf("content %q, state delta %v", req.Content.Parts[0].Text, req.StateDelta)
	}
	switch v := req.RealtimeInput.(type) {
	case *genai.ActivityStart:
		return "activity start"
	case *genai.ActivityEnd:
		return "activity end"
	case *genai.Blob:
		return fmt.Sprintf("blob %s, %d bytes", v.MIMEType, len(v.Data))
	}
	return "empty"
}

// A LiveRequestQueue holds the requests a caller sends to a live run, in the
// order they were sent; a run started with the queue reads them with Get. The
// Send methods never block. Send copies the top-level StateDelta map, so a
// later change to the caller's map does not reach the queued request.
//
// Close queues a close request behind the earlier ones and marks the queue
// closed for good: Closed stays true after the close request is read. Sends
// after Close are still queued, but a live run stops reading at the first
// close request. Get on an empty queue waits until a request arrives or its
// context is done.
func ExampleLiveRequestQueue() {
	q := agent.NewLiveRequestQueue()

	delta := map[string]any{"topic": "geography"}
	q.Send(agent.LiveRequest{
		Content:    genai.NewContentFromText("What is the capital of France?", genai.RoleUser),
		StateDelta: delta,
	})
	delta["topic"] = "changed after Send"
	q.SendActivityStart()
	q.SendRealtime(&genai.Blob{MIMEType: "audio/pcm;rate=16000", Data: make([]byte, 320)})
	q.SendActivityEnd()
	q.SendAudioStreamEnd()
	q.Close()
	q.SendContent(genai.NewContentFromText("sent after Close", genai.RoleUser))
	fmt.Println("closed:", q.Closed())

	ctx := context.Background()
	for range 7 {
		req, err := q.Get(ctx)
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		fmt.Println(describeLiveRequest(req))
	}
	fmt.Println("closed after the close request was read:", q.Closed())

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	_, err := q.Get(canceled)
	fmt.Println("Get on an empty queue with a canceled context:", errors.Is(err, context.Canceled))

	// Output:
	// closed: true
	// content "What is the capital of France?", state delta map[topic:geography]
	// activity start
	// blob audio/pcm;rate=16000, 320 bytes
	// activity end
	// audio stream end
	// close
	// content "sent after Close", state delta map[]
	// closed after the close request was read: true
	// Get on an empty queue with a canceled context: true
}

// WithLiveRequestQueue attaches a LiveRequestQueue to a context for direct
// agent.RunLive invocations, and LiveRequestQueueFromContext retrieves it.
// Passing nil clears any queue inherited from a parent context.
func ExampleWithLiveRequestQueue() {
	q := agent.NewLiveRequestQueue()
	ctx := agent.WithLiveRequestQueue(context.Background(), q)
	fmt.Println("attached matches:", agent.LiveRequestQueueFromContext(ctx) == q)

	cleared := agent.WithLiveRequestQueue(ctx, nil)
	fmt.Println("cleared is nil:", agent.LiveRequestQueueFromContext(cleared) == nil)

	// Output:
	// attached matches: true
	// cleared is nil: true
}
