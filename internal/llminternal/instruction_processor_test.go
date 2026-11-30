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

package llminternal

import (
	"context"
	"errors"
	"io/fs"
	"iter"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/adkcontext"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
)

func TestInjectSessionState(t *testing.T) {
	// Define the structure for our test cases
	testCases := []struct {
		name                  string                 // Name of the sub-test
		template              string                 // Input template string
		state                 map[string]any         // Initial session state
		artifacts             map[string]*genai.Part // Artifacts for the mock service
		customArtifactService artifact.Service       // Optional custom artifact service (overrides default)
		expectNilService      bool                   // Flag to test with a nil artifact service
		want                  string                 // Expected successful output
		wantErr               bool                   // Whether we expect an error
		wantErrMsg            string                 // A substring of the expected error message
	}{
		// Corresponds to: test_inject_session_state
		{
			name:     "successful state injection",
			template: "Hello {user_name}, you are in {app_state} state.",
			state:    map[string]any{"user_name": "Foo", "app_state": "active"},
			want:     "Hello Foo, you are in active state.",
		},
		// Corresponds to: test_inject_session_state_with_artifact
		{
			name:     "successful artifact injection",
			template: "The artifact content is: {artifact.my_file}",
			artifacts: map[string]*genai.Part{
				"my_file": {Text: "This is my artifact content."},
			},
			want: "The artifact content is: This is my artifact content.",
		},
		// Corresponds to: test_inject_session_state_with_optional_state
		// and test_inject_session_state_with_optional_missing_state_returns_empty
		{
			name:     "optional missing state variable",
			template: "Optional value: {optional_value?}",
			state:    map[string]any{},
			want:     "Optional value: ",
		},
		// Corresponds to: test_inject_session_state_with_missing_state_raises_key_error
		{
			name:       "missing required state variable",
			template:   "Hello {missing_key}!",
			state:      map[string]any{"user_name": "Foo"},
			wantErr:    true,
			wantErrMsg: "state key does not exist",
		},
		// Corresponds to: test_inject_session_state_preserves_literal_dollar_brace_patterns
		{
			name:     "dollar-brace pattern is not replaced",
			template: "The formatString supports interpolation via ${expression} syntax.",
			state:    map[string]any{},
			want:     "The formatString supports interpolation via ${expression} syntax.",
		},
		// Corresponds to: test_inject_session_state_with_dollar_brace_and_session_state
		{
			name:     "dollar-brace pattern next to state variable",
			template: "Hello {user_name}! Interpolation via ${expression} syntax.",
			state:    map[string]any{"user_name": "Foo"},
			want:     "Hello Foo! Interpolation via ${expression} syntax.",
		},
		// Corresponds to: test_inject_session_state_preserves_escaped_braces
		{
			name:     "escaped braces are not replaced",
			template: `Literal \{expression\} syntax.`,
			state:    map[string]any{},
			want:     `Literal \{expression\} syntax.`,
		},
		{
			name:     "escaped opening brace is not replaced",
			template: `Literal \{expression} syntax.`,
			state:    map[string]any{"expression": "foo"},
			want:     `Literal \{expression} syntax.`,
		},
		// Corresponds to: test_inject_session_state_preserves_dollar_double_brace_patterns
		{
			name:     "dollar-double-brace pattern is not replaced",
			template: "Workflow syntax: ${{expression}} and {user_name}.",
			state:    map[string]any{"expression": "foo", "user_name": "bar"},
			want:     "Workflow syntax: ${{expression}} and bar.",
		},
		{
			name:     "placeholder at start of template",
			template: "{user_name}, welcome",
			state:    map[string]any{"user_name": "Foo"},
			want:     "Foo, welcome",
		},
		{
			name:     "dollar-brace pattern at start of template",
			template: "${user_name}, welcome",
			state:    map[string]any{"user_name": "Foo"},
			want:     "${user_name}, welcome",
		},
		{
			name:     "double-brace placeholder is replaced",
			template: "Say {{user_name}}",
			state:    map[string]any{"user_name": "Foo"},
			want:     "Say Foo",
		},
		// A text artifact can come back as inline data rather than Text:
		// gcsartifact stores a text Part as a text/plain object and loads it
		// back as bytes. adk-python injects the decoded text
		// (_instructions_utils.py, _artifact_to_text).
		{
			name:     "text artifact loaded as inline data",
			template: "The artifact content is: {artifact.notes.txt}",
			artifacts: map[string]*genai.Part{
				"notes.txt": genai.NewPartFromBytes([]byte("hello from GCS"), "text/plain"),
			},
			want: "The artifact content is: hello from GCS",
		},
		{
			name:     "text artifact with a charset parameter",
			template: "The artifact content is: {artifact.notes}",
			artifacts: map[string]*genai.Part{
				"notes": genai.NewPartFromBytes([]byte("café"), "Text/Markdown; charset=utf-8"),
			},
			want: "The artifact content is: café",
		},
		{
			name:     "json artifact with a charset parameter",
			template: "Config: {artifact.config}",
			artifacts: map[string]*genai.Part{
				"config": genai.NewPartFromBytes([]byte(`{"k":"v"}`), "application/JSON; charset=utf-8"),
			},
			want: `Config: {"k":"v"}`,
		},
		{
			name:     "text file uploaded as octet-stream",
			template: "Rows: {artifact.rows.csv}",
			artifacts: map[string]*genai.Part{
				"rows.csv": genai.NewPartFromBytes([]byte("a,b\n1,2"), "application/octet-stream"),
			},
			want: "Rows: a,b\n1,2",
		},
		{
			name:     "binary artifact still renders empty",
			template: "Image: {artifact.photo.png}",
			artifacts: map[string]*genai.Part{
				"photo.png": genai.NewPartFromBytes([]byte{0x89, 'P', 'N', 'G'}, "image/png"),
			},
			want: "Image: ",
		},
		// A binary artifact with a text file name is not decoded: Gemini
		// accepts its MIME type inline. TestArtifactText covers each rule.
		{
			name:     "pdf named like a text file is not decoded",
			template: "Doc: {artifact.notes.txt}",
			artifacts: map[string]*genai.Part{
				"notes.txt": genai.NewPartFromBytes([]byte("%PDF-1.7\n%\xe2\xe3\xcf\xd3"), "application/pdf"),
			},
			want: "Doc: ",
		},
		// Corresponds to: test_inject_session_state_with_missing_artifact_raises_key_error
		{
			name:     "missing required artifact",
			template: "The artifact content is: {artifact.missing_file}",
			artifacts: map[string]*genai.Part{
				"my_file": {Text: "This is my artifact content."},
			},
			wantErr:    true,
			wantErrMsg: "failed to load artifact missing_file: artifact not found: file does not exist",
		},
		// Corresponds to: test_inject_session_state_with_invalid_state_name_returns_original
		{
			name:     "invalid state name is not replaced",
			template: "Hello {invalid-key}!",
			state:    map[string]any{"user_name": "Foo"},
			want:     "Hello {invalid-key}!",
		},
		// Corresponds to: test_inject_session_state_with_invalid_prefix_state_name_returns_original
		{
			name:     "invalid prefix state name is not replaced",
			template: "Hello {invalid:key}!",
			state:    map[string]any{"user_name": "Foo"},
			want:     "Hello {invalid:key}!",
		},
		// Corresponds to: test_inject_session_state_with_valid_prefix_state
		{
			name:     "valid prefixed state variable",
			template: "Hello {app:user_name}!",
			state:    map[string]any{"app:user_name": "Foo"},
			want:     "Hello Foo!",
		},
		// Python's str.isidentifier accepts combining marks after the first
		// character, as in Thai and Devanagari words.
		{
			name:     "state name with combining marks is replaced",
			template: "Hello {ชื่อ} and {नाम}!",
			state:    map[string]any{"ชื่อ": "Somchai", "नाम": "Asha"},
			want:     "Hello Somchai and Asha!",
		},
		{
			name:     "prefixed state name with combining marks is replaced",
			template: "Hello {user:नाम}!",
			state:    map[string]any{"user:नाम": "Asha"},
			want:     "Hello Asha!",
		},
		{
			// U+216B ROMAN NUMERAL TWELVE is a letter number, which may start
			// an identifier; decimal digits may follow the first character.
			name:     "state names with a letter number and a digit are replaced",
			template: "Hello {\u216b} and {item1}!",
			state:    map[string]any{"\u216b": "Foo", "item1": "Bar"},
			want:     "Hello Foo and Bar!",
		},
		{
			name:       "missing state name with combining marks is an error",
			template:   "Hello {नाम}!",
			state:      map[string]any{},
			wantErr:    true,
			wantErrMsg: "state key does not exist",
		},
		{
			// U+2E2F VERTICAL TILDE is a modifier letter but also
			// Pattern_Syntax, so no identifier may contain it.
			name:     "state name with a pattern syntax character is not replaced",
			template: "Hello {a\u2e2f}!",
			state:    map[string]any{"a\u2e2f": "Foo"},
			want:     "Hello {a\u2e2f}!",
		},
		{
			// U+309B and U+309C are Other_ID_Start but not XID_Continue, so
			// str.isidentifier rejects them.
			name:     "state name with a kana voiced sound mark is not replaced",
			template: "Hello {a\u309b}!",
			state:    map[string]any{"a\u309b": "Foo"},
			want:     "Hello {a\u309b}!",
		},
		{
			// U+203F UNDERTIE is connector punctuation (Pc).
			name:     "state name with connector punctuation is replaced",
			template: "Hello {a\u203fb}!",
			state:    map[string]any{"a\u203fb": "Foo"},
			want:     "Hello Foo!",
		},
		{
			// U+00B7 MIDDLE DOT is Other_ID_Continue.
			name:     "state name with an other ID_Continue character is replaced",
			template: "Hello {a\u00b7b}!",
			state:    map[string]any{"a\u00b7b": "Foo"},
			want:     "Hello Foo!",
		},
		{
			// U+2118 SCRIPT CAPITAL P is Other_ID_Start.
			name:     "state name with an other ID_Start character is replaced",
			template: "Hello {\u2118}!",
			state:    map[string]any{"\u2118": "Foo"},
			want:     "Hello Foo!",
		},
		{
			// U+093E DEVANAGARI VOWEL SIGN AA is ID_Continue but not
			// ID_Start, so it may not be the first character.
			name:     "state name starting with a combining mark is not replaced",
			template: "Hello {\u093eb}!",
			state:    map[string]any{"\u093eb": "Foo"},
			want:     "Hello {\u093eb}!",
		},
		// Corresponds to: test_inject_session_state_with_none_state_value_returns_empty
		{
			name:     "state value is nil",
			template: "Value: {test_key}",
			state:    map[string]any{"test_key": nil},
			want:     "Value: ",
		},
		// Corresponds to: test_inject_session_state_with_optional_missing_artifact_returns_empty
		{
			name:     "optional missing artifact",
			template: "Optional artifact: {artifact.missing_file?}",
			artifacts: map[string]*genai.Part{
				"my_file": {Text: "This is my artifact content."},
			},
			want: "Optional artifact: ",
		},
		// Systemic artifact error on an optional placeholder must propagate, not silently render empty.
		{
			name:                  "optional artifact with systemic backend error propagates",
			template:              "Content: {artifact.my_file?}",
			customArtifactService: &errArtifactService{err: errArtifactBackendDown},
			wantErr:               true,
			wantErrMsg:            "backend down",
		},
		// fs.ErrNotExist returned by the service still renders empty for optional placeholders.
		{
			name:                  "optional artifact with fs.ErrNotExist renders empty",
			template:              "Content: {artifact.my_file?}",
			customArtifactService: &errArtifactService{err: fs.ErrNotExist},
			want:                  "Content: ",
		},
		// Corresponds to: test_inject_session_state_artifact_service_not_initialized_raises_value_error
		{
			name:             "artifact service not initialized",
			template:         "The artifact content is: {artifact.my_file}",
			expectNilService: true,
			wantErr:          true,
			wantErrMsg:       "artifact service is not initialized",
		},
		// Corresponds to: test_inject_session_state_with_empty_artifact_name_raises_key_error
		{
			name:       "empty artifact name",
			template:   "The artifact content is: {artifact.}",
			artifacts:  map[string]*genai.Part{},
			wantErr:    true,
			wantErrMsg: "failed to load artifact : request validation failed: invalid load request: missing required fields: FileName",
		},
		// Corresponds to: test_inject_session_state_with_multiple_variables_and_artifacts
		{
			name: "complex template with mixed variables and artifacts",
			template: `
Hello {user_name},
You are {user_age} years old.
Your favorite color is {favorite_color}.
The artifact says: {artifact.my_file}
And another optional artifact: {artifact.other_file?}
`,
			state: map[string]any{
				"user_name":      "Foo",
				"user_age":       30,
				"favorite_color": "blue",
			},
			artifacts: map[string]*genai.Part{
				"my_file": {Text: "This is my artifact content."},
			},
			want: `
Hello Foo,
You are 30 years old.
Your favorite color is blue.
The artifact says: This is my artifact content.
And another optional artifact: 
`,
		},
	}

	// Iterate over the test cases
	for _, tc := range testCases {
		// t.Run creates a sub-test, which makes test output cleaner and more organized.
		t.Run(tc.name, func(t *testing.T) {
			// Setup, create inMemorySessionService, inMemoryArtifactService and wrappers.
			sessionService := session.InMemoryService()
			createResp, err := sessionService.Create(t.Context(), &session.CreateRequest{
				AppName:   "testApp",
				UserID:    "testUser",
				SessionID: "testSession",
				State:     tc.state,
			})
			if err != nil {
				t.Fatalf("Failed to create session: %v", err)
			}

			// Setup Artifacts
			var artifacts agent.Artifacts
			if !tc.expectNilService {
				svc := artifact.InMemoryService()
				if tc.customArtifactService != nil {
					svc = tc.customArtifactService
				}
				artifacts = &artifactinternal.Artifacts{
					Service:   svc,
					AppName:   "testApp",
					UserID:    "testUser",
					SessionID: "testSession",
				}
			}
			for filename, part := range tc.artifacts {
				if _, err := artifacts.Save(t.Context(), filename, part); err != nil {
					t.Fatalf("Failed to save artifact: %v", err)
				}
			}
			// Create invocation context
			ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
				Artifacts: artifacts,
				Session:   createResp.Session,
			})

			// --- Execution ---
			got, err := InjectSessionState(ctx, tc.template)

			// --- Assertion ---
			if tc.wantErr {
				if err == nil {
					t.Fatal("expected an error but got none")
				}
				if tc.wantErrMsg != "" && !strings.Contains(err.Error(), tc.wantErrMsg) {
					t.Errorf("expected error message to contain %q, but got %q", tc.wantErrMsg, err.Error())
				}
			} else {
				if err != nil {
					t.Fatalf("did not expect an error but got: %v", err)
				}
				if got != tc.want {
					// Use %q to clearly show differences in strings, especially with whitespace.
					t.Errorf("got %q, want %q", got, tc.want)
				}
			}
		})
	}
}

// TestArtifactText pins each rule artifactText applies to inline data, in
// adk-python's order: MIME types Gemini accepts inline are never decoded,
// then text MIME types and text file extensions are.
func TestArtifactText(t *testing.T) {
	t.Parallel()
	testCases := []struct {
		name, fileName, mimeType, data, want string
	}{
		// Gemini accepts these inline, so they are not decoded, whatever the name.
		{name: "pdf", fileName: "notes.txt", mimeType: "application/pdf", data: "%PDF-1.7\n%\xe2\xe3\xcf\xd3", want: ""},
		{name: "image", fileName: "photo.xml", mimeType: "image/png", data: "\x89PNG", want: ""},
		{name: "audio", fileName: "memo.csv", mimeType: "audio/wav", data: "RIFF\x24\x00\x00\x00WAVE", want: ""},
		{name: "video", fileName: "clip.json", mimeType: "video/mp4", data: "\x00\x00\x00\x18ftyp", want: ""},
		// Gemini rejects SVG and XML images inline, so adk-python decodes them.
		{name: "svg image", fileName: "logo", mimeType: "image/svg", data: "<svg/>", want: "<svg/>"},
		{name: "svg+xml image", fileName: "logo", mimeType: "image/svg+xml", data: "<svg/>", want: "<svg/>"},
		{name: "xml image", fileName: "logo", mimeType: "image/xml", data: "<svg/>", want: "<svg/>"},
		{name: "csv", fileName: "rows", mimeType: "application/csv", data: "a,b", want: "a,b"},
		{name: "svg+xml application", fileName: "logo", mimeType: "application/svg+xml", data: "<svg/>", want: "<svg/>"},
		{name: "xml application", fileName: "feed", mimeType: "application/xml", data: "<feed/>", want: "<feed/>"},
		{name: "space before the parameters", fileName: "config", mimeType: "application/json ; charset=utf-8", data: `{"k":"v"}`, want: `{"k":"v"}`},
		{name: "txt extension", fileName: "readme.txt", mimeType: "application/octet-stream", data: "read me", want: "read me"},
		{name: "upper-case json extension", fileName: "config.JSON", mimeType: "application/octet-stream", data: `{"k":"v"}`, want: `{"k":"v"}`},
		{name: "xml extension", fileName: "layout.xml", mimeType: "application/octet-stream", data: "<a/>", want: "<a/>"},
		{name: "other binary", fileName: "blob.bin", mimeType: "application/octet-stream", data: "\x00\x01", want: ""},
		// One U+FFFD per run of invalid bytes. Python's errors='replace' gives
		// "caf\uFFFD \uFFFD\uFFFD" here.
		{name: "invalid UTF-8", fileName: "notes", mimeType: "text/plain", data: "caf\xe9 \xe2\xe3", want: "caf\uFFFD \uFFFD"},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := artifactText(tc.fileName, genai.NewPartFromBytes([]byte(tc.data), tc.mimeType))
			if got != tc.want {
				t.Errorf("artifactText(%q, %q) = %q, want %q", tc.fileName, tc.mimeType, got, tc.want)
			}
		})
	}
}

var errDatabaseFailure = errors.New("database connection refused")

// errArtifactBackendDown is a sentinel for a systemic artifact service failure.
var errArtifactBackendDown = errors.New("backend down")

// errArtifactService is a mock artifact.Service that always returns a fixed error from Load.
type errArtifactService struct {
	err error
}

func (s *errArtifactService) Save(_ context.Context, _ *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	return nil, errors.ErrUnsupported
}

func (s *errArtifactService) Load(_ context.Context, _ *artifact.LoadRequest) (*artifact.LoadResponse, error) {
	return nil, s.err
}

func (s *errArtifactService) Delete(_ context.Context, _ *artifact.DeleteRequest) error {
	return errors.ErrUnsupported
}

func (s *errArtifactService) List(_ context.Context, _ *artifact.ListRequest) (*artifact.ListResponse, error) {
	return nil, errors.ErrUnsupported
}

func (s *errArtifactService) Versions(_ context.Context, _ *artifact.VersionsRequest) (*artifact.VersionsResponse, error) {
	return nil, errors.ErrUnsupported
}

func (s *errArtifactService) GetArtifactVersion(_ context.Context, _ *artifact.GetArtifactVersionRequest) (*artifact.GetArtifactVersionResponse, error) {
	return nil, errors.ErrUnsupported
}

type errorMockState struct{}

func (s *errorMockState) Get(key string) (any, error) {
	if key == "systemic_error" {
		return nil, errDatabaseFailure
	}
	return nil, session.ErrStateKeyNotExist
}

func (s *errorMockState) Set(_ string, _ any) error {
	return nil
}

func (s *errorMockState) All() iter.Seq2[string, any] {
	return nil
}

// The session is consulted only when a placeholder names a state key, so an
// invocation without one can still use an instruction that names none.
func TestInjectSessionState_NoSessionWithoutStatePlaceholder(t *testing.T) {
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	const template = "Answer briefly. {not a state name}"
	got, err := InjectSessionState(ctx, template)
	if err != nil {
		t.Fatalf("InjectSessionState() failed: %v", err)
	}
	if got != template {
		t.Errorf("InjectSessionState() = %q, want %q", got, template)
	}
}

type errorMockSession struct{}

func (s *errorMockSession) ID() string {
	return "testSession"
}

func (s *errorMockSession) AppName() string {
	return "testApp"
}

func (s *errorMockSession) UserID() string {
	return "testUser"
}

func (s *errorMockSession) State() session.State {
	return &errorMockState{}
}

func (s *errorMockSession) Events() session.Events {
	return nil
}

func (s *errorMockSession) LastUpdateTime() time.Time {
	return time.Now()
}

func TestProcessStateVariable_SystemicErrorPropagates(t *testing.T) {
	ctx := icontext.NewInvocationContext(context.Background(), icontext.InvocationContextParams{
		Session: &errorMockSession{},
	})

	t.Run("missing optional key", func(t *testing.T) {
		val, err := replaceMatch(ctx, invocationSource{ctx}, "{missing_key?}")
		if err != nil {
			t.Fatalf("expected no error for missing optional key, got: %v", err)
		}
		if val != "" {
			t.Errorf("expected empty string, got: %q", val)
		}
	})

	t.Run("missing required key", func(t *testing.T) {
		_, err := replaceMatch(ctx, invocationSource{ctx}, "{missing_key}")
		if err == nil || !errors.Is(err, session.ErrStateKeyNotExist) {
			t.Fatalf("expected ErrStateKeyNotExist, got: %v", err)
		}
	})

	t.Run("systemic error on optional key", func(t *testing.T) {
		_, err := replaceMatch(ctx, invocationSource{ctx}, "{systemic_error?}")
		if err == nil || !errors.Is(err, errDatabaseFailure) {
			t.Fatalf("expected systemic error to propagate even for optional key, got: %v", err)
		}
	})
}

// TestInjectSessionState_ToolContext checks that a tool's context reads
// placeholders from the invocation's live session state, including a value the
// tool wrote through State() just before.
func TestInjectSessionState_ToolContext(t *testing.T) {
	sessionService := session.InMemoryService()
	createResp, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
		State:     map[string]any{"user_name": "Foo"},
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Session: createResp.Session})
	toolCtx := agent.NewToolContext(ic, "", nil, nil)
	if err := toolCtx.State().Set("written_by_tool", "Bar"); err != nil {
		t.Fatalf("State().Set() error = %v", err)
	}

	got, err := func() (got string, err error) {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("InjectContextState() panicked on a tool context: %v", r)
			}
		}()
		return InjectContextState(toolCtx, "Hello {user_name} and {written_by_tool}! {missing?}")
	}()
	if err != nil {
		t.Fatalf("InjectContextState() error = %v", err)
	}
	if want := "Hello Foo and Bar! "; got != want {
		t.Errorf("InjectContextState() = %q, want %q", got, want)
	}
}

func callNoPanic(t *testing.T, label string, fn func() (string, error)) (got string, err error) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("%s panicked: %v", label, r)
		}
	}()
	return fn()
}

type mockNamedContext struct {
	agent.ContextMock
	state session.ReadonlyState
	name  string
}

func (m *mockNamedContext) AgentName() string {
	return m.name
}

func (m *mockNamedContext) ReadonlyState() session.ReadonlyState {
	return m.state
}

type mockAgentOnlyContext struct {
	agent.ContextMock
	state session.ReadonlyState
	ag    agent.Agent
}

func (m *mockAgentOnlyContext) Agent() agent.Agent {
	return m.ag
}

func (m *mockAgentOnlyContext) ReadonlyState() session.ReadonlyState {
	return m.state
}

type strictNamedContext struct {
	agent.StrictContextMock
	state session.ReadonlyState
	name  string
}

func (m *strictNamedContext) AgentName() string {
	return m.name
}

func (m *strictNamedContext) ReadonlyState() session.ReadonlyState {
	return m.state
}

type strictStateOnlyContext struct {
	agent.StrictContextMock
	state session.ReadonlyState
}

func (m *strictStateOnlyContext) ReadonlyState() session.ReadonlyState {
	return m.state
}

type markedContextWrapper struct {
	agent.Context
	adkcontext.Marker
}

func (m *markedContextWrapper) Value(key any) any {
	if m == nil || m.Context == nil {
		return nil
	}
	return m.Context.Value(key)
}

func TestInjectSessionState_MissingStateKeyErrorIncludesKeyAndAgent(t *testing.T) {
	sessionService := session.InMemoryService()
	createResp, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
		State:     map[string]any{"user_name": "Ada"},
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	t.Run("named agent invocation and callback context", func(t *testing.T) {
		ag, err := agent.New(agent.Config{Name: "researcher"})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:   ag,
			Session: createResp.Session,
		})
		cbCtx := agent.NewCallbackContextWithArtifactTracking(ic, nil)
		roIC := icontext.NewReadonlyContext(ic).(*icontext.ReadonlyContext)
		roCb := icontext.NewReadonlyContext(cbCtx).(*icontext.ReadonlyContext)

		calls := []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState(ic)", fn: func() (string, error) { return InjectSessionState(ic, "Hello {missing_key}!") }},
			{name: "InjectContextState(cbCtx)", fn: func() (string, error) { return InjectContextState(cbCtx, "Hello {missing_key}!") }},
			{name: "InjectSessionState(ReadonlyContext(ic))", fn: func() (string, error) { return InjectSessionState(roIC.InvocationContext, "Hello {missing_key}!") }},
			{name: "InjectSessionState(ReadonlyContext(cbCtx))", fn: func() (string, error) { return InjectSessionState(roCb.InvocationContext, "Hello {missing_key}!") }},
		}
		const wantErr = "context variable \"missing_key\" not found in agent \"researcher\": state key does not exist"
		for _, c := range calls {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Fatalf("%s errors.Is(err, ErrStateKeyNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantErr)
			}
		}
	})

	t.Run("nil agent invocation, callback, and tool contexts", func(t *testing.T) {
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Session: createResp.Session,
		})
		cbCtx := agent.NewCallbackContextWithArtifactTracking(ic, nil)
		roCb := icontext.NewReadonlyContext(cbCtx).(*icontext.ReadonlyContext)
		toolCtx := agent.NewToolContext(ic, "", nil, nil)

		calls := []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState(ic)", fn: func() (string, error) { return InjectSessionState(ic, "Hello {missing_key}!") }},
			{name: "InjectContextState(cbCtx)", fn: func() (string, error) { return InjectContextState(cbCtx, "Hello {missing_key}!") }},
			{name: "InjectSessionState(ReadonlyContext(cbCtx))", fn: func() (string, error) { return InjectSessionState(roCb.InvocationContext, "Hello {missing_key}!") }},
			{name: "InjectContextState(toolCtx)", fn: func() (string, error) { return InjectContextState(toolCtx, "Hello {missing_key}!") }},
		}
		const wantErr = "context variable \"missing_key\" not found: state key does not exist"
		for _, c := range calls {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Fatalf("%s errors.Is(err, ErrStateKeyNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantErr)
			}
		}
	})

	t.Run("nil session contexts and readonly tool context", func(t *testing.T) {
		icNoSession := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
		cbNoSession := agent.NewCallbackContextWithArtifactTracking(icNoSession, nil)
		toolNoSession := agent.NewToolContext(icNoSession, "", nil, nil)

		nilSessionCalls := []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState(icNoSession)", fn: func() (string, error) { return InjectSessionState(icNoSession, "{name}") }},
			{name: "InjectContextState(cbNoSession)", fn: func() (string, error) { return InjectContextState(cbNoSession, "{name}") }},
			{name: "InjectSessionState(cbNoSession)", fn: func() (string, error) { return InjectSessionState(cbNoSession, "{name}") }},
			{name: "InjectContextState(toolNoSession)", fn: func() (string, error) { return InjectContextState(toolNoSession, "{name}") }},
			{name: "InjectSessionState(toolNoSession)", fn: func() (string, error) { return InjectSessionState(toolNoSession, "{name}") }},
		}
		for _, c := range nilSessionCalls {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if err == nil || !strings.Contains(err.Error(), "session state is not available") {
				t.Errorf("%s err = %v, want substring %q", c.name, err, "session state is not available")
			}
		}

		icWithSession := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Session: createResp.Session,
		})
		toolCtx := agent.NewToolContext(icWithSession, "", nil, nil)
		roTool := icontext.NewReadonlyContext(toolCtx).(*icontext.ReadonlyContext)
		got, err := callNoPanic(t, "InjectSessionState(ReadonlyContext(toolCtx))", func() (string, error) {
			return InjectSessionState(roTool.InvocationContext, "Hello {user_name}!")
		})
		if err != nil {
			t.Fatalf("InjectSessionState(ReadonlyContext(toolCtx)) error = %v", err)
		}
		if want := "Hello Ada!"; got != want {
			t.Errorf("InjectSessionState(ReadonlyContext(toolCtx)) = %q, want %q", got, want)
		}
	})

	t.Run("ContextMock overridden AgentName", func(t *testing.T) {
		mockCtx := &mockNamedContext{
			state: &errorMockState{},
			name:  "mock_agent",
		}
		const wantErr = "context variable \"missing_key\" not found in agent \"mock_agent\": state key does not exist"
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectContextState(mockCtx)", fn: func() (string, error) { return InjectContextState(mockCtx, "{missing_key}") }},
			{name: "InjectSessionState(mockCtx)", fn: func() (string, error) { return InjectSessionState(mockCtx, "{missing_key}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Fatalf("%s errors.Is(err, ErrStateKeyNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantErr)
			}
		}
	})

	t.Run("ContextMock overridden Agent with empty AgentName", func(t *testing.T) {
		ag, err := agent.New(agent.Config{Name: "mock_agent_struct"})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		mockCtx := &mockAgentOnlyContext{
			state: &errorMockState{},
			ag:    ag,
		}
		const wantErr = "context variable \"missing_key\" not found in agent \"mock_agent_struct\": state key does not exist"
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectContextState(mockCtx)", fn: func() (string, error) { return InjectContextState(mockCtx, "{missing_key}") }},
			{name: "InjectSessionState(mockCtx)", fn: func() (string, error) { return InjectSessionState(mockCtx, "{missing_key}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Fatalf("%s errors.Is(err, ErrStateKeyNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantErr)
			}
		}
	})

	t.Run("StrictContextMock with and without AgentName", func(t *testing.T) {
		strictNamed := &strictNamedContext{
			StrictContextMock: agent.NewStrictContextMock(t.Context()),
			state:             &errorMockState{},
			name:              "strict_agent",
		}
		const wantNamedErr = "context variable \"missing_key\" not found in agent \"strict_agent\": state key does not exist"
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectContextState(strictNamed)", fn: func() (string, error) { return InjectContextState(strictNamed, "{missing_key}") }},
			{name: "InjectSessionState(strictNamed)", fn: func() (string, error) { return InjectSessionState(strictNamed, "{missing_key}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Fatalf("%s errors.Is(err, ErrStateKeyNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantNamedErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantNamedErr)
			}
		}

		strictUnnamed := &strictStateOnlyContext{
			StrictContextMock: agent.NewStrictContextMock(t.Context()),
			state:             &errorMockState{},
		}
		const wantUnnamedErr = "context variable \"missing_key\" not found: state key does not exist"
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectContextState(strictUnnamed)", fn: func() (string, error) { return InjectContextState(strictUnnamed, "{missing_key}") }},
			{name: "InjectSessionState(strictUnnamed)", fn: func() (string, error) { return InjectSessionState(strictUnnamed, "{missing_key}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Fatalf("%s errors.Is(err, ErrStateKeyNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantUnnamedErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantUnnamedErr)
			}
		}
	})

	t.Run("adkcontext.Source wrapper around mock context", func(t *testing.T) {
		wrapped := &markedContextWrapper{
			Context: &mockNamedContext{
				state: &errorMockState{},
				name:  "wrapped_agent",
			},
		}
		const wantErr = "context variable \"missing_key\" not found in agent \"wrapped_agent\": state key does not exist"
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectContextState(wrapped)", fn: func() (string, error) { return InjectContextState(wrapped, "{missing_key}") }},
			{name: "InjectSessionState(wrapped)", fn: func() (string, error) { return InjectSessionState(wrapped, "{missing_key}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, session.ErrStateKeyNotExist) {
				t.Fatalf("%s errors.Is(err, ErrStateKeyNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantErr)
			}
		}
	})

	t.Run("nil InvocationContext and nil agent.Context", func(t *testing.T) {
		roNil := icontext.NewReadonlyContext(nil).(*icontext.ReadonlyContext)
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState(nil)", fn: func() (string, error) { return InjectSessionState(nil, "{name}") }},
			{name: "InjectSessionState(ReadonlyContext(nil))", fn: func() (string, error) { return InjectSessionState(roNil.InvocationContext, "{name}") }},
			{name: "InjectContextState(nil)", fn: func() (string, error) { return InjectContextState(nil, "{name}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if err == nil || err.Error() != "session state is not available" {
				t.Errorf("%s err = %v, want %q", c.name, err, "session state is not available")
			}
		}
	})
}

func TestInjectSessionState_MissingArtifactErrorIncludesArtifactAndAgent(t *testing.T) {
	sessionService := session.InMemoryService()
	createResp, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	artifacts := &artifactinternal.Artifacts{
		Service:   artifact.InMemoryService(),
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
	}

	t.Run("named agent", func(t *testing.T) {
		ag, err := agent.New(agent.Config{Name: "writer"})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:     ag,
			Artifacts: artifacts,
			Session:   createResp.Session,
		})
		cbCtx := agent.NewCallbackContextWithArtifactTracking(ic, nil)

		const wantErr = "agent \"writer\": failed to load artifact missing_file: artifact not found: file does not exist"
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState", fn: func() (string, error) { return InjectSessionState(ic, "{artifact.missing_file}") }},
			{name: "InjectContextState", fn: func() (string, error) { return InjectContextState(cbCtx, "{artifact.missing_file}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, fs.ErrNotExist) {
				t.Fatalf("%s errors.Is(err, fs.ErrNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantErr)
			}
		}
	})

	t.Run("nil agent", func(t *testing.T) {
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Artifacts: artifacts,
			Session:   createResp.Session,
		})
		cbCtx := agent.NewCallbackContextWithArtifactTracking(ic, nil)

		const wantErr = "failed to load artifact missing_file: artifact not found: file does not exist"
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState", fn: func() (string, error) { return InjectSessionState(ic, "{artifact.missing_file}") }},
			{name: "InjectContextState", fn: func() (string, error) { return InjectContextState(cbCtx, "{artifact.missing_file}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if !errors.Is(err, fs.ErrNotExist) {
				t.Fatalf("%s errors.Is(err, fs.ErrNotExist) = false, err = %v", c.name, err)
			}
			if err.Error() != wantErr {
				t.Errorf("%s err = %q, want %q", c.name, err.Error(), wantErr)
			}
		}
	})
}

func TestInjectSessionState_ArtifactPlaceholdersWithoutService(t *testing.T) {
	sessionService := session.InMemoryService()
	createResp, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	t.Run("optional empty and named artifact with nil Artifacts on InvocationContext", func(t *testing.T) {
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Session: createResp.Session,
		})
		for _, tmpl := range []string{"{artifact.?}", "{artifact.notes?}"} {
			got, err := callNoPanic(t, tmpl, func() (string, error) {
				return InjectSessionState(ic, tmpl)
			})
			if got != "" {
				t.Errorf("InjectSessionState(%q) got = %q, want %q", tmpl, got, "")
			}
			if err == nil || err.Error() != "artifact service is not initialized" {
				t.Errorf("InjectSessionState(%q) err = %v, want %q", tmpl, err, "artifact service is not initialized")
			}
		}
	})

	t.Run("optional empty and named artifact with noServiceArtifacts on agent.Context", func(t *testing.T) {
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Session: createResp.Session,
		})
		cbCtx := agent.NewCallbackContextWithArtifactTracking(ic, nil)
		for _, tmpl := range []string{"{artifact.?}", "{artifact.notes?}"} {
			got, err := callNoPanic(t, tmpl, func() (string, error) {
				return InjectContextState(cbCtx, tmpl)
			})
			if got != "" {
				t.Errorf("InjectContextState(%q) got = %q, want %q", tmpl, got, "")
			}
			if err == nil || !strings.Contains(err.Error(), "artifact service is not initialized") {
				t.Errorf("InjectContextState(%q) err = %v, want substring %q", tmpl, err, "artifact service is not initialized")
			}
		}
	})

	t.Run("nil InvocationContext and nil agent.Context", func(t *testing.T) {
		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState(nil, required)", fn: func() (string, error) { return InjectSessionState(nil, "{artifact.notes}") }},
			{name: "InjectSessionState(nil, optional)", fn: func() (string, error) { return InjectSessionState(nil, "{artifact.?}") }},
			{name: "InjectContextState(nil, required)", fn: func() (string, error) { return InjectContextState(nil, "{artifact.notes}") }},
			{name: "InjectContextState(nil, optional)", fn: func() (string, error) { return InjectContextState(nil, "{artifact.?}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if got != "" {
				t.Errorf("%s got = %q, want %q", c.name, got, "")
			}
			if err == nil || err.Error() != "artifact service is not initialized" {
				t.Errorf("%s err = %v, want %q", c.name, err, "artifact service is not initialized")
			}
		}
	})
}

type nilPartArtifactService struct{}

func (nilPartArtifactService) Save(_ context.Context, _ *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	return nil, errors.ErrUnsupported
}

func (nilPartArtifactService) Load(_ context.Context, req *artifact.LoadRequest) (*artifact.LoadResponse, error) {
	switch req.FileName {
	case "nil_part":
		return &artifact.LoadResponse{Part: nil}, nil
	case "nil_resp":
		return nil, nil
	default:
		return nil, fs.ErrNotExist
	}
}

func (nilPartArtifactService) Delete(_ context.Context, _ *artifact.DeleteRequest) error {
	return errors.ErrUnsupported
}

func (nilPartArtifactService) List(_ context.Context, _ *artifact.ListRequest) (*artifact.ListResponse, error) {
	return nil, errors.ErrUnsupported
}

func (nilPartArtifactService) Versions(_ context.Context, _ *artifact.VersionsRequest) (*artifact.VersionsResponse, error) {
	return nil, errors.ErrUnsupported
}

func (nilPartArtifactService) GetArtifactVersion(_ context.Context, _ *artifact.GetArtifactVersionRequest) (*artifact.GetArtifactVersionResponse, error) {
	return nil, errors.ErrUnsupported
}

func TestInjectSessionState_UserScopedArtifactAndNilPart(t *testing.T) {
	sessionService := session.InMemoryService()
	createResp, err := sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	t.Run("user-scoped artifact name", func(t *testing.T) {
		artifacts := &artifactinternal.Artifacts{
			Service:   artifact.InMemoryService(),
			AppName:   "testApp",
			UserID:    "testUser",
			SessionID: "testSession",
		}
		if _, err := artifacts.Save(t.Context(), "user:notes.txt", genai.NewPartFromText("user scoped note")); err != nil {
			t.Fatalf("Save() error = %v", err)
		}
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Artifacts: artifacts,
			Session:   createResp.Session,
		})
		cbCtx := agent.NewCallbackContextWithArtifactTracking(ic, nil)

		for _, c := range []struct {
			name string
			fn   func() (string, error)
		}{
			{name: "InjectSessionState", fn: func() (string, error) { return InjectSessionState(ic, "Note: {artifact.user:notes.txt}") }},
			{name: "InjectContextState", fn: func() (string, error) { return InjectContextState(cbCtx, "Note: {artifact.user:notes.txt}") }},
		} {
			got, err := callNoPanic(t, c.name, c.fn)
			if err != nil {
				t.Fatalf("%s error = %v", c.name, err)
			}
			if want := "Note: user scoped note"; got != want {
				t.Errorf("%s = %q, want %q", c.name, got, want)
			}
		}
	})

	t.Run("nil Part and nil LoadResponse", func(t *testing.T) {
		artifacts := &artifactinternal.Artifacts{
			Service:   nilPartArtifactService{},
			AppName:   "testApp",
			UserID:    "testUser",
			SessionID: "testSession",
		}
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Artifacts: artifacts,
			Session:   createResp.Session,
		})
		got, err := callNoPanic(t, "InjectSessionState", func() (string, error) {
			return InjectSessionState(ic, "A={artifact.nil_part?} B={artifact.nil_resp?}")
		})
		if err != nil {
			t.Fatalf("InjectSessionState(optional) error = %v", err)
		}
		if want := "A= B="; got != want {
			t.Errorf("InjectSessionState(optional) = %q, want %q", got, want)
		}

		for _, name := range []string{"nil_part", "nil_resp"} {
			got, err := callNoPanic(t, "InjectSessionState", func() (string, error) {
				return InjectSessionState(ic, "A={artifact."+name+"}")
			})
			if got != "" {
				t.Errorf("InjectSessionState(required %s) = %q, want empty string", name, got)
			}
			if !errors.Is(err, fs.ErrNotExist) {
				t.Fatalf("InjectSessionState(required %s) errors.Is(err, fs.ErrNotExist) = false, err = %v", name, err)
			}
			if want := "failed to load artifact " + name + ": file does not exist"; err.Error() != want {
				t.Errorf("InjectSessionState(required %s) err = %q, want %q", name, err.Error(), want)
			}
		}
	})
}
