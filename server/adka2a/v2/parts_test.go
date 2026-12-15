// Copyright 2025 Google LLC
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

package adka2a

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aevent"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

func TestPartsTwoWayConversion(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	testCases := []struct {
		name      string
		a2aPart   *a2a.Part
		genaiPart *genai.Part
		// genaiFromA2A is what ToGenAIParts returns for a2aPart, when it
		// differs from genaiPart.
		genaiFromA2A           *genai.Part
		longRunningFunctionIDs []string
	}{
		{
			name:      "text",
			a2aPart:   a2a.NewTextPart("Hello"),
			genaiPart: &genai.Part{Text: "Hello"},
		},
		{
			name: "thought",
			a2aPart: func() *a2a.Part {
				p := a2a.NewTextPart("Hello")
				p.SetMeta(ToA2AMetaKey("thought"), true)
				return p
			}(),
			genaiPart: &genai.Part{Text: "Hello", Thought: true},
		},
		{
			name: "file uri",
			a2aPart: func() *a2a.Part {
				p := a2a.NewFileURLPart("https://cat.example.com/cat.jpeg", "image/jpeg")
				p.Filename = "cat.jpeg"
				return p
			}(),
			genaiPart: &genai.Part{
				FileData: &genai.FileData{FileURI: "https://cat.example.com/cat.jpeg", MIMEType: "image/jpeg", DisplayName: "cat.jpeg"},
			},
			// The default file URI policy denies the URI, which AllowAll
			// would admit.
			genaiFromA2A: genai.NewPartFromText(`[File reference not loaded: name="cat.jpeg", mime="image/jpeg"]`),
		},
		{
			name: "file bytes",
			a2aPart: func() *a2a.Part {
				p := a2a.NewRawPart([]byte{0xfF})
				p.MediaType = "image/jpeg"
				p.Filename = "cat.jpeg"
				return p
			}(),
			genaiPart: &genai.Part{
				InlineData: &genai.Blob{Data: []byte{0xfF}, MIMEType: "image/jpeg", DisplayName: "cat.jpeg"},
			},
		},
		{
			name: "file bytes with video metadata",
			a2aPart: func() *a2a.Part {
				p := a2a.NewRawPart([]byte{0xfF})
				p.MediaType = "video/mp4"
				p.SetMeta("adk_video_metadata", map[string]any{"startOffset": "10s", "endOffset": "25s", "fps": 2.0})
				return p
			}(),
			genaiPart: &genai.Part{
				InlineData:    &genai.Blob{Data: []byte{0xfF}, MIMEType: "video/mp4"},
				VideoMetadata: &genai.VideoMetadata{StartOffset: 10 * time.Second, EndOffset: 25 * time.Second, FPS: new(2.0)},
			},
		},
		{
			name: "function call",
			a2aPart: func() *a2a.Part {
				p := a2a.NewDataPart(map[string]any{
					"id":   "get_weather",
					"args": map[string]any{"city": "Warsaw"},
					"name": "GetWeather",
				})
				p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
				p.SetMeta(a2aDataPartMetaLongRunningKey, false)
				return p
			}(),
			genaiPart: &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   "get_weather",
					Args: map[string]any{"city": "Warsaw"},
					Name: "GetWeather",
				},
			},
		},
		{
			name: "long running function call",
			a2aPart: func() *a2a.Part {
				p := a2a.NewDataPart(map[string]any{
					"id":   "get_weather",
					"args": map[string]any{"city": "Warsaw"},
					"name": "GetWeather",
				})
				p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
				p.SetMeta(a2aDataPartMetaLongRunningKey, true)
				return p
			}(),
			genaiPart: &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   "get_weather",
					Args: map[string]any{"city": "Warsaw"},
					Name: "GetWeather",
				},
			},
			longRunningFunctionIDs: []string{"get_weather"},
		},
		{
			name: "function response",
			a2aPart: func() *a2a.Part {
				p := a2a.NewDataPart(map[string]any{
					"id":         "get_weather",
					"scheduling": string(genai.FunctionResponseSchedulingInterrupt),
					"response":   map[string]any{"temperature": "7C"},
					"name":       "GetWeather",
				})
				p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionResponse)
				return p
			}(),
			genaiPart: &genai.Part{
				FunctionResponse: &genai.FunctionResponse{
					ID:         "get_weather",
					Scheduling: genai.FunctionResponseSchedulingInterrupt,
					Response:   map[string]any{"temperature": "7C"},
					Name:       "GetWeather",
				},
			},
		},
		{
			name: "code execution result",
			a2aPart: func() *a2a.Part {
				p := a2a.NewDataPart(map[string]any{"outcome": string(genai.OutcomeOK), "output": "4"})
				p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecResult)
				return p
			}(),
			genaiPart: &genai.Part{
				CodeExecutionResult: &genai.CodeExecutionResult{
					Outcome: genai.OutcomeOK,
					Output:  "4",
				},
			},
		},
		{
			name: "code execution result",
			a2aPart: func() *a2a.Part {
				p := a2a.NewDataPart(map[string]any{"code": "print(2+2)", "language": string(genai.LanguagePython)})
				p.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecutableCode)
				return p
			}(),
			genaiPart: &genai.Part{
				ExecutableCode: &genai.ExecutableCode{
					Code:     "print(2+2)",
					Language: genai.LanguagePython,
				},
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			toA2A, err := ToA2AParts([]*genai.Part{tc.genaiPart}, tc.longRunningFunctionIDs)
			if err != nil {
				t.Errorf("toA2AParts() error = %v, want nil", err)
			}
			if diff := cmp.Diff([]*a2a.Part{tc.a2aPart}, toA2A); diff != "" {
				t.Errorf("toA2AParts() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", toA2A, tc.a2aPart, diff)
			}

			toGenAI, err := ToGenAIParts([]*a2a.Part{tc.a2aPart})
			if err != nil {
				t.Errorf("toGenAIParts() error = %v, want nil", err)
			}
			wantGenAI := tc.genaiPart
			if tc.genaiFromA2A != nil {
				wantGenAI = tc.genaiFromA2A
			}
			if diff := cmp.Diff([]*genai.Part{wantGenAI}, toGenAI); diff != "" {
				t.Errorf("toGenAIParts() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", toA2A, tc.a2aPart, diff)
			}
		})
	}
}

func TestPartsDataPartConversionRoundTrip(t *testing.T) {
	a2aPart := a2a.NewDataPart(map[string]any{"arbitrary": "data"})
	wantGenAI := &genai.Part{InlineData: &genai.Blob{Data: []byte("<a2a_datapart_json>{\"arbitrary\":\"data\"}</a2a_datapart_json>"), MIMEType: "text/plain"}}

	gotGenAI, err := ToGenAIParts([]*a2a.Part{a2aPart})
	if err != nil {
		t.Fatalf("toGenAI() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*genai.Part{wantGenAI}, gotGenAI); diff != "" {
		t.Fatalf("toGenAI() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", gotGenAI, a2aPart, diff)
	}

	gotbackA2A, err := ToA2AParts(gotGenAI, nil)
	if err != nil {
		t.Fatalf("toA2AParts() error = %v, want nil", err)
	}
	if diff := cmp.Diff([]*a2a.Part{a2aPart}, gotbackA2A); diff != "" {
		t.Fatalf("toA2AParts() wrong result (+got,-want)\ngot = %v\nwant = %v\ndiff = %s", gotbackA2A, a2aPart, diff)
	}
}

func TestPartsNonObjectDataPartRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		data any
	}{
		{name: "array", data: []any{"a", "b"}},
		{name: "string", data: "hello"},
		{name: "number", data: float64(42)},
		{name: "boolean", data: true},
		{name: "null", data: nil},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			a2aPart := a2a.NewDataPart(tc.data)

			genaiParts, err := ToGenAIParts([]*a2a.Part{a2aPart})
			if err != nil {
				t.Fatalf("ToGenAIParts() error = %v, want nil", err)
			}
			if len(genaiParts) != 1 {
				t.Fatalf("ToGenAIParts() returned %d parts, want 1", len(genaiParts))
			}

			got, err := ToA2AParts(genaiParts, nil)
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v, want nil", err)
			}
			if diff := cmp.Diff([]*a2a.Part{a2aPart}, got); diff != "" {
				t.Fatalf("ToA2AParts() wrong result (+got,-want)\ndiff = %s", diff)
			}
		})
	}
}

func TestPartsEmptyArraySurvivesTaskUpdate(t *testing.T) {
	testCases := []struct {
		name string
		data any
		want string
	}{
		{name: "top-level", data: []any{}, want: "[]"},
		{name: "nested in object", data: map[string]any{"items": []any{}}, want: `{"items":[]}`},
		{name: "nested in array", data: []any{[]any{}}, want: "[[]]"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			gen, err := ToGenAIPart(a2a.NewDataPart(tc.data))
			if err != nil {
				t.Fatalf("ToGenAIPart() error = %v", err)
			}
			back, err := ToA2APart(gen, nil)
			if err != nil {
				t.Fatalf("ToA2APart() error = %v", err)
			}

			task := &a2a.Task{ID: "task", ContextID: "context"}
			update := a2a.NewArtifactUpdateEvent(task, "artifact", back)
			update.Append = false
			shallow, err := a2aevent.ApplyShallowUpdate(task, update)
			if err != nil {
				t.Fatalf("ApplyShallowUpdate() error = %v", err)
			}
			deep, err := a2aevent.ApplyUpdate(task, update)
			if err != nil {
				t.Fatalf("ApplyUpdate() error = %v", err)
			}

			parts := []struct {
				name string
				part *a2a.Part
			}{
				{name: "converter", part: back},
				{name: "shallow", part: shallow.Artifacts[0].Parts[0]},
				{name: "deep", part: deep.Artifacts[0].Parts[0]},
			}
			for _, p := range parts {
				t.Run(p.name, func(t *testing.T) {
					encoded, err := json.Marshal(p.part.Data())
					if err != nil {
						t.Fatalf("json.Marshal() error = %v", err)
					}
					if string(encoded) != tc.want {
						t.Errorf("data JSON = %s, want %s", encoded, tc.want)
					}
				})
			}
		})
	}
}

func TestPartsEmptyArraySurvivesServerResponse(t *testing.T) {
	emptyPart, err := ToGenAIPart(a2a.NewDataPart([]any{}))
	if err != nil {
		t.Fatalf("ToGenAIPart() error = %v", err)
	}

	for _, mode := range []OutputMode{OutputArtifactPerRun, OutputArtifactPerEvent} {
		t.Run(string(mode), func(t *testing.T) {
			testAgent, err := newEventReplayAgent([]*session.Event{{LLMResponse: modelResponseFromParts(emptyPart)}}, nil)
			if err != nil {
				t.Fatalf("newEventReplayAgent() error = %v", err)
			}
			executor := NewExecutor(ExecutorConfig{
				RunnerConfig: runner.Config{
					AppName:        testAgent.Name(),
					Agent:          testAgent,
					SessionService: session.InMemoryService(),
				},
				OutputMode: mode,
			})
			handler := a2asrv.NewHandler(executor)
			res, err := handler.SendMessage(t.Context(), &a2a.SendMessageRequest{
				Message: a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("hi")),
			})
			if err != nil {
				t.Fatalf("SendMessage() error = %v", err)
			}
			task, ok := res.(*a2a.Task)
			if !ok {
				t.Fatalf("SendMessage() result = %T, want *a2a.Task", res)
			}
			if len(task.Artifacts) == 0 || len(task.Artifacts[0].Parts) == 0 {
				t.Fatalf("task has no artifact parts: %+v", task)
			}
			encoded, err := json.Marshal(task.Artifacts[0].Parts[0].Data())
			if err != nil {
				t.Fatalf("json.Marshal() error = %v", err)
			}
			if string(encoded) != "[]" {
				t.Errorf("data JSON = %s, want []", encoded)
			}
		})
	}
}

func TestToGenAIPartsEmptyText(t *testing.T) {
	thought := a2a.NewTextPart("")
	thought.SetMeta(ToA2AMetaKey("thought"), true)

	testCases := []struct {
		name  string
		parts []*a2a.Part
		want  []*genai.Part
	}{
		{
			name:  "empty text",
			parts: []*a2a.Part{a2a.NewTextPart("")},
			want:  []*genai.Part{{Text: ""}},
		},
		{
			name:  "empty text after text",
			parts: []*a2a.Part{a2a.NewTextPart("Hello"), a2a.NewTextPart("")},
			want:  []*genai.Part{{Text: "Hello"}, {Text: ""}},
		},
		{
			name:  "empty thought",
			parts: []*a2a.Part{thought},
			want:  []*genai.Part{{Text: "", Thought: true}},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ToGenAIParts(tc.parts)
			if err != nil {
				t.Fatalf("ToGenAIParts() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("ToGenAIParts() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIPartsReadsVideoMetadata(t *testing.T) {
	videoPart := func(meta any) *a2a.Part {
		p := a2a.NewRawPart([]byte{0xfF})
		p.MediaType = "video/mp4"
		p.SetMeta("adk_video_metadata", meta)
		return p
	}

	testCases := []struct {
		name string
		part *a2a.Part
		want *genai.Part
	}{
		{
			name: "fps only",
			part: videoPart(map[string]any{"fps": 30.0}),
			want: &genai.Part{
				InlineData:    &genai.Blob{Data: []byte{0xfF}, MIMEType: "video/mp4"},
				VideoMetadata: &genai.VideoMetadata{FPS: new(30.0)},
			},
		},
		{
			name: "fractional offsets",
			part: videoPart(map[string]any{"startOffset": "1.5s", "endOffset": "3.25s"}),
			want: &genai.Part{
				InlineData:    &genai.Blob{Data: []byte{0xfF}, MIMEType: "video/mp4"},
				VideoMetadata: &genai.VideoMetadata{StartOffset: 1500 * time.Millisecond, EndOffset: 3250 * time.Millisecond},
			},
		},
		{
			name: "null is absent",
			part: videoPart(nil),
			want: &genai.Part{InlineData: &genai.Blob{Data: []byte{0xfF}, MIMEType: "video/mp4"}},
		},
		{
			name: "unprefixed key is ignored",
			part: func() *a2a.Part {
				p := a2a.NewRawPart([]byte{0xfF})
				p.MediaType = "video/mp4"
				p.SetMeta("video_metadata", map[string]any{"fps": 30.0})
				return p
			}(),
			want: &genai.Part{InlineData: &genai.Blob{Data: []byte{0xfF}, MIMEType: "video/mp4"}},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ToGenAIPart(tc.part)
			if err != nil {
				t.Fatalf("ToGenAIPart() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("ToGenAIPart() wrong result (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToGenAIPartsRejectsMalformedVideoMetadata(t *testing.T) {
	testCases := []struct {
		name string
		meta any
	}{
		{name: "not an object", meta: "peer-supplied-text"},
		{name: "unparsable offset", meta: map[string]any{"startOffset": "peer-supplied-offset"}},
		{name: "non-numeric fps", meta: map[string]any{"fps": "peer-supplied-fps"}},
		{name: "not encodable", meta: make(chan int)},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			p := a2a.NewRawPart([]byte{0xfF})
			p.MediaType = "video/mp4"
			p.SetMeta("adk_video_metadata", tc.meta)

			got, err := ToGenAIPart(p)
			if err == nil {
				t.Fatalf("ToGenAIPart() = %v, want error", got)
			}
			// The error goes back to the A2A client and into logs, so it must
			// not quote what the peer sent.
			if strings.Contains(err.Error(), "peer-supplied") {
				t.Errorf("ToGenAIPart() error = %q, want no peer-supplied value in it", err)
			}
		})
	}
}
