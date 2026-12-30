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

package mcptoolset

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
)

type fixedResultMCPClient struct {
	result *mcp.CallToolResult
}

type unsupportedContent struct {
	mcp.Content
}

func (c *fixedResultMCPClient) CallTool(context.Context, *mcp.CallToolParams) (*mcp.CallToolResult, error) {
	return c.result, nil
}

func (*fixedResultMCPClient) ListTools(context.Context) ([]*mcp.Tool, error) {
	return nil, nil
}

func TestMCPToolRunContent(t *testing.T) {
	resourceSize := int64(1 << 20)
	tests := []struct {
		name    string
		result  *mcp.CallToolResult
		want    map[string]any
		wantErr string
	}{
		{
			name: "text only remains compatible",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.TextContent{Text: "first"},
				&mcp.TextContent{Text: "second"},
			}},
			want: map[string]any{"output": "firstsecond"},
		},
		{
			name: "GitHub file response includes embedded text",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.TextContent{Text: "successfully downloaded text file"},
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "repo://owner/project/main/file.go",
					MIMEType: "text/plain",
					Text:     "package example\n",
				}},
			}},
			want: map[string]any{"output": "successfully downloaded text file\n" +
				"[MCP embedded resource: uri=\"repo://owner/project/main/file.go\", mimeType=\"text/plain\"]\n" +
				"package example\n"},
		},
		{
			name: "multiline embedded body is separated from following text",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///multiline.txt",
					MIMEType: "text/plain",
					Blob:     []byte("line1\nline2"),
				}},
				&mcp.TextContent{Text: "tail"},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///multiline.txt\", " +
				"mimeType=\"text/plain\"]\nline1\nline2\ntail"},
		},
		{
			name: "embedded text reports an accompanying blob",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///response.txt",
					MIMEType: "text/plain",
					Text:     "caption",
					Blob:     []byte{1, 2, 3, 4},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///response.txt\", " +
				"mimeType=\"text/plain\", size=4 bytes]\ncaption"},
		},
		{
			name: "text MIME blob is decoded",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///response.json",
					MIMEType: "application/problem+json; charset=utf-8",
					Blob:     []byte(`{"status":"ok"}`),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///response.json\", " +
				"mimeType=\"application/problem+json; charset=utf-8\"]\n{\"status\":\"ok\"}"},
		},
		{
			name: "binary resource is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///report.pdf",
					MIMEType: "application/pdf",
					Blob:     []byte{1, 2, 3, 4},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///report.pdf\", " +
				"mimeType=\"application/pdf\", size=4 bytes]"},
		},
		{
			name: "empty blob is represented by metadata without size",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///empty.pdf",
					MIMEType: "application/pdf",
					Blob:     []byte{},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///empty.pdf\", " +
				"mimeType=\"application/pdf\"]"},
		},
		{
			name: "empty text blob has no trailing newline",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///empty.txt",
					MIMEType: "text/plain",
					Blob:     []byte{},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///empty.txt\", " +
				"mimeType=\"text/plain\"]"},
		},
		{
			name: "unsupported text charset is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///utf16.txt",
					MIMEType: "text/plain; charset=utf-16",
					Blob:     []byte("hi"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///utf16.txt\", " +
				"mimeType=\"text/plain; charset=utf-16\", size=2 bytes]"},
		},
		{
			name: "unsupported extended charset is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///utf16-star.txt",
					MIMEType: "text/plain; charset*=utf-16",
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///utf16-star.txt\", " +
				"mimeType=\"text/plain; charset*=utf-16\", size=4 bytes]"},
		},
		{
			name: "unterminated quoted parameter is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///unterminated.txt",
					MIMEType: `text/plain; name="a; charset=utf-16`,
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///unterminated.txt\", " +
				"mimeType=\"text/plain; name=\\\"a; charset=utf-16\", size=4 bytes]"},
		},
		{
			name: "mid-token quotes are represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///mid-token.txt",
					MIMEType: `text/plain; name=a"; charset=utf-16; x="b`,
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///mid-token.txt\", " +
				`mimeType="text/plain; name=a\"; charset=utf-16; x=\"b", size=4 bytes]`},
		},
		{
			name: "quoted charset name is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///quoted-name.txt",
					MIMEType: `text/plain; "charset"=utf-16`,
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///quoted-name.txt\", " +
				`mimeType="text/plain; \"charset\"=utf-16", size=4 bytes]`},
		},
		{
			name: "empty parameter name before quote is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///empty-name.txt",
					MIMEType: `text/plain; ="a; charset=utf-16"`,
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///empty-name.txt\", " +
				`mimeType="text/plain; =\"a; charset=utf-16\"", size=4 bytes]`},
		},
		{
			name: "invalid parameter name before quote is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///invalid-name.txt",
					MIMEType: `text/plain; bad name="a; charset=utf-16"`,
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///invalid-name.txt\", " +
				`mimeType="text/plain; bad name=\"a; charset=utf-16\"", size=4 bytes]`},
		},
		{
			name: "carriage return inside quoted value is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///quoted-cr.txt",
					MIMEType: "text/plain; name=\"a\r; charset=utf-16\"",
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///quoted-cr.txt\", " +
				`mimeType="text/plain; name=\"a\r; charset=utf-16\"", size=4 bytes]`},
		},
		{
			name: "line feed inside quoted value is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///quoted-lf.txt",
					MIMEType: "text/plain; name=\"a\n; charset=utf-16\"",
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///quoted-lf.txt\", " +
				`mimeType="text/plain; name=\"a\n; charset=utf-16\"", size=4 bytes]`},
		},
		{
			name: "charset text inside quoted value does not block decoding",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///quoted-value.txt",
					MIMEType: `text/plain; name="foo;charset=utf-16" invalid`,
					Blob:     []byte("hello"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///quoted-value.txt\", " +
				`mimeType="text/plain; name=\"foo;charset=utf-16\" invalid"]` + "\nhello"},
		},
		{
			name: "US-ASCII text blob is decoded",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///ascii.txt",
					MIMEType: "text/plain; charset=us-ascii",
					Blob:     []byte("hello"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///ascii.txt\", " +
				"mimeType=\"text/plain; charset=us-ascii\"]\nhello"},
		},
		{
			name: "ASCII alias text blob is decoded",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///ascii-alias.txt",
					MIMEType: "text/plain; charset=ascii",
					Blob:     []byte("hello"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///ascii-alias.txt\", " +
				"mimeType=\"text/plain; charset=ascii\"]\nhello"},
		},
		{
			name: "form URL encoded blob is decoded",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///form.txt",
					MIMEType: "application/x-www-form-urlencoded",
					Blob:     []byte("name=alice&active=true"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///form.txt\", " +
				"mimeType=\"application/x-www-form-urlencoded\"]\nname=alice&active=true"},
		},
		{
			name: "non-ASCII byte is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///non-ascii.txt",
					MIMEType: "text/plain; charset=us-ascii",
					Blob:     []byte{0x80},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///non-ascii.txt\", " +
				"mimeType=\"text/plain; charset=us-ascii\", size=1 bytes]"},
		},
		{
			name: "malformed charset is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///utf16.txt",
					MIMEType: `text/plain; charset="utf-16`,
					Blob:     []byte{0x68, 0x00, 0x69, 0x00},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///utf16.txt\", " +
				"mimeType=\"text/plain; charset=\\\"utf-16\", size=4 bytes]"},
		},
		{
			name: "text blob with malformed unrelated parameter is decoded",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///notes.txt",
					MIMEType: "text/plain; name=my file.txt",
					Blob:     []byte("hello"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///notes.txt\", " +
				"mimeType=\"text/plain; name=my file.txt\"]\nhello"},
		},
		{
			name: "JSON blob with malformed unrelated parameter is decoded",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///response.json",
					MIMEType: "application/json; profile=https://example.com/schema",
					Blob:     []byte(`{"status":"ok"}`),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///response.json\", " +
				"mimeType=\"application/json; profile=https://example.com/schema\"]\n{\"status\":\"ok\"}"},
		},
		{
			name: "charset-like parameter name does not block decoding",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///notes.txt",
					MIMEType: "text/plain; x-charset-note=",
					Blob:     []byte("hello"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///notes.txt\", " +
				"mimeType=\"text/plain; x-charset-note=\"]\nhello"},
		},
		{
			name: "malformed media type is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///invalid.txt",
					MIMEType: "text/plain extra",
					Blob:     []byte("hello"),
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///invalid.txt\", " +
				"mimeType=\"text/plain extra\", size=5 bytes]"},
		},
		{
			name: "invalid UTF-8 text blob is represented by metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "file:///invalid.txt",
					MIMEType: "text/plain",
					Blob:     []byte{0xc3, 0x28},
				}},
			}},
			want: map[string]any{"output": "[MCP embedded resource: uri=\"file:///invalid.txt\", " +
				"mimeType=\"text/plain\", size=2 bytes]"},
		},
		{
			name: "resource link includes available metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.ResourceLink{
					URI:         "https://example.com/archive.txt",
					Name:        "archive.txt",
					Title:       "Archive",
					Description: "Large text file",
					MIMEType:    "text/plain",
					Size:        &resourceSize,
				},
			}},
			want: map[string]any{"output": "[MCP resource link: uri=\"https://example.com/archive.txt\", " +
				"mimeType=\"text/plain\", name=\"archive.txt\", title=\"Archive\", " +
				"description=\"Large text file\", size=1048576 bytes]"},
		},
		{
			name: "resource link without metadata uses a plain label",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.ResourceLink{},
			}},
			want: map[string]any{"output": "[MCP resource link]"},
		},
		{
			name: "image and audio are represented in order",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.TextContent{Text: "media:"},
				&mcp.ImageContent{MIMEType: "image/png", Data: []byte{1, 2, 3}},
				&mcp.AudioContent{MIMEType: "audio/wav", Data: []byte{4, 5}},
				&mcp.TextContent{},
				&mcp.TextContent{Text: "done"},
			}},
			want: map[string]any{"output": "media:\n[MCP image: mimeType=\"image/png\", size=3 bytes]\n" +
				"[MCP audio: mimeType=\"audio/wav\", size=2 bytes]\ndone"},
		},
		{
			name: "image without MIME type omits MIME metadata",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.ImageContent{Data: []byte{1, 2}},
			}},
			want: map[string]any{"output": "[MCP image: size=2 bytes]"},
		},
		{
			name: "empty leading block does not add a separator",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.TextContent{},
				&mcp.ImageContent{MIMEType: "image/png", Data: []byte{1}},
			}},
			want: map[string]any{"output": "[MCP image: mimeType=\"image/png\", size=1 bytes]"},
		},
		{
			name: "unsupported content is represented in order",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.TextContent{Text: "before"},
				&unsupportedContent{},
				&mcp.TextContent{Text: "after"},
			}},
			want: map[string]any{"output": "before\n[MCP content: unsupported]\nafter"},
		},
		{
			name: "existing newline precedes non-text content",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.TextContent{Text: "downloaded\n"},
				&mcp.ResourceLink{URI: "https://example.com/file"},
			}},
			want: map[string]any{"output": "downloaded\n" +
				"[MCP resource link: uri=\"https://example.com/file\"]"},
		},
		{
			name: "existing newline follows non-text content",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.ImageContent{MIMEType: "image/png", Data: []byte{1}},
				&mcp.TextContent{Text: "\nnotes"},
			}},
			want: map[string]any{"output": "[MCP image: mimeType=\"image/png\", size=1 bytes]\nnotes"},
		},
		{
			name: "structured output keeps output and adds content blocks",
			result: &mcp.CallToolResult{
				StructuredContent: map[string]any{"sha": "abc123"},
				Content: []mcp.Content{
					&mcp.TextContent{Text: "downloaded"},
					&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
						URI:      "repo://owner/project/file.txt",
						MIMEType: "text/plain",
						Text:     "file contents",
					}},
				},
			},
			want: map[string]any{
				"output": map[string]any{"sha": "abc123"},
				"contentBlocks": "downloaded\n[MCP embedded resource: uri=\"repo://owner/project/file.txt\", " +
					"mimeType=\"text/plain\"]\nfile contents",
			},
		},
		{
			name: "structured output with text only remains compatible",
			result: &mcp.CallToolResult{
				StructuredContent: map[string]any{"status": "ok"},
				Content:           []mcp.Content{&mcp.TextContent{Text: `{"status":"ok"}`}},
			},
			want: map[string]any{"output": map[string]any{"status": "ok"}},
		},
		{
			name: "error response includes non-text details",
			result: &mcp.CallToolResult{
				IsError: true,
				Content: []mcp.Content{
					&mcp.TextContent{Text: "download failed"},
					&mcp.ResourceLink{URI: "https://example.com/error", MIMEType: "text/plain"},
				},
			},
			wantErr: "Tool execution failed. Details: download failed\n" +
				"[MCP resource link: uri=\"https://example.com/error\", mimeType=\"text/plain\"]",
		},
		{
			name: "error response without details omits details suffix",
			result: &mcp.CallToolResult{
				IsError: true,
				Content: []mcp.Content{
					&mcp.TextContent{},
				},
			},
			wantErr: "Tool execution failed.",
		},
		{
			name:   "nil content returns empty output",
			result: &mcp.CallToolResult{},
			want:   map[string]any{"output": ""},
		},
		{
			name: "empty content returns empty output",
			result: &mcp.CallToolResult{
				Content: []mcp.Content{},
			},
			want: map[string]any{"output": ""},
		},
		{
			name: "all-empty text content returns empty output",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.TextContent{},
				&mcp.TextContent{},
			}},
			want: map[string]any{"output": ""},
		},
		{
			name: "untyped nil content is unavailable",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				nil,
			}},
			want: map[string]any{"output": "[MCP content: unavailable]"},
		},
		{
			name: "untyped nil content is separated from following text",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				nil,
				&mcp.TextContent{Text: "after"},
			}},
			want: map[string]any{"output": "[MCP content: unavailable]\nafter"},
		},
		{
			name: "typed nil text content is separated from following text",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				(*mcp.TextContent)(nil),
				&mcp.TextContent{Text: "after"},
			}},
			want: map[string]any{"output": "[MCP text content: unavailable]\nafter"},
		},
		{
			name: "typed nil content does not panic",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				(*mcp.TextContent)(nil),
				(*mcp.EmbeddedResource)(nil),
				(*mcp.ResourceLink)(nil),
				(*mcp.ImageContent)(nil),
				(*mcp.AudioContent)(nil),
			}},
			want: map[string]any{"output": "[MCP text content: unavailable]\n" +
				"[MCP embedded resource: unavailable]\n" +
				"[MCP resource link: unavailable]\n" +
				"[MCP image: unavailable]\n" +
				"[MCP audio: unavailable]"},
		},
		{
			name: "nil resource does not panic",
			result: &mcp.CallToolResult{Content: []mcp.Content{
				&mcp.EmbeddedResource{},
			}},
			want: map[string]any{"output": "[MCP embedded resource: unavailable]"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			tool := &mcpTool{
				name:         "test_tool",
				originalName: "test_tool",
				mcpClient:    &fixedResultMCPClient{result: test.result},
			}
			got, err := tool.Run(&agent.ContextMock{}, map[string]any{})
			if test.wantErr != "" {
				if err == nil || err.Error() != test.wantErr {
					t.Fatalf("Run() error = %v, want %q", err, test.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
			if diff := cmp.Diff(test.want, got); diff != "" {
				t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestHasMIMECharsetParameter(t *testing.T) {
	tests := []struct {
		name     string
		mimeType string
		want     bool
	}{
		{
			name:     "extended charset parameter",
			mimeType: `text/plain; charset*=UTF-16''x; name="a`,
			want:     true,
		},
		{
			name:     "charset after malformed parameter",
			mimeType: "text/plain; name=my file.txt; charset=utf-16",
			want:     true,
		},
		{
			name:     "uppercase charset parameter",
			mimeType: "text/plain; CHARSET=utf-16; name=a",
			want:     true,
		},
		{
			name:     "uppercase extended charset after quoted parameter",
			mimeType: `text/plain; name="a"; CHARSET*=UTF-16`,
			want:     true,
		},
		{
			name:     "backslash outside quoted parameter",
			mimeType: `text/plain; \; charset=utf-16`,
			want:     true,
		},
		{
			name:     "unterminated quoted parameter is ambiguous",
			mimeType: `text/plain; name="a`,
			want:     true,
		},
		{
			name:     "mid-token quotes are ambiguous",
			mimeType: `text/plain; name=a"; charset=utf-16; x="b`,
			want:     true,
		},
		{
			name:     "quoted charset name is ambiguous",
			mimeType: `text/plain; "charset"=utf-16`,
			want:     true,
		},
		{
			name:     "empty parameter name before quote is ambiguous",
			mimeType: `text/plain; ="a; charset=utf-16"`,
			want:     true,
		},
		{
			name:     "invalid parameter name before quote is ambiguous",
			mimeType: `text/plain; bad name="a; charset=utf-16"`,
			want:     true,
		},
		{
			name:     "carriage return inside quoted value is ambiguous",
			mimeType: "text/plain; name=\"a\r; charset=utf-16\"",
			want:     true,
		},
		{
			name:     "line feed inside quoted value is ambiguous",
			mimeType: "text/plain; name=\"a\n; charset=utf-16\"",
			want:     true,
		},
		{
			name:     "backslash before carriage return inside quoted value is ambiguous",
			mimeType: "text/plain; name=\"a\\\r; charset=utf-16\"",
			want:     true,
		},
		{
			name:     "backslash before line feed inside quoted value is ambiguous",
			mimeType: "text/plain; name=\"a\\\n; charset=utf-16\"",
			want:     true,
		},
		{
			name:     "charset text inside quoted value",
			mimeType: `text/plain; name="foo;charset=utf-16" invalid`,
			want:     false,
		},
		{
			name:     "whitespace before quoted value",
			mimeType: "text/plain; name= \t\"foo;charset=utf-16\" invalid",
			want:     false,
		},
		{
			name:     "quoted value after unrelated parameter",
			mimeType: `text/plain; name=a; note="foo;charset=utf-16" invalid`,
			want:     false,
		},
		{
			name:     "equals inside quoted value",
			mimeType: `text/plain; name="a=b;charset=utf-16" invalid`,
			want:     false,
		},
		{
			name:     "escaped quote inside quoted value",
			mimeType: `text/plain; name="a\";charset=utf-16" invalid`,
			want:     false,
		},
		{
			name:     "extra equals before quote is ambiguous",
			mimeType: `text/plain; name=a="; charset=utf-16; x="b`,
			want:     true,
		},
		{
			name:     "quote after closed value is ambiguous",
			mimeType: `text/plain; name="a""; charset=utf-16; x="b`,
			want:     true,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := hasMIMECharsetParameter(test.mimeType); got != test.want {
				t.Errorf("hasMIMECharsetParameter(%q) = %v, want %v", test.mimeType, got, test.want)
			}
		})
	}
}

func TestMCPToolGenAIToolType(t *testing.T) {
	tl, err := convertTool(&mcp.Tool{Name: "search"}, &fixedResultMCPClient{}, false, nil, nil)
	if err != nil {
		t.Fatalf("convertTool() error = %v", err)
	}
	if got := tooltype.Resolve(tl); got != tooltype.Extension {
		t.Errorf("tooltype.Resolve(mcpTool) = %q, want %q", got, tooltype.Extension)
	}
}

func TestMCPToolRunStructuredContentKeepsContentBlocks(t *testing.T) {
	size := int64(2048)
	tests := []struct {
		name      string
		block     mcp.Content
		wantAfter string
	}{
		{
			name: "embedded resource",
			block: &mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
				URI: "repo://owner/project/main/file.go", MIMEType: "text/plain", Text: "package example\n",
			}},
			wantAfter: "[MCP embedded resource: uri=\"repo://owner/project/main/file.go\", mimeType=\"text/plain\"]\npackage example\n",
		},
		{
			name:      "resource link",
			block:     &mcp.ResourceLink{URI: "https://example.com/patch.diff", Name: "patch.diff", Size: &size},
			wantAfter: "[MCP resource link: uri=\"https://example.com/patch.diff\", name=\"patch.diff\", size=2048 bytes]",
		},
		{
			name:      "image",
			block:     &mcp.ImageContent{MIMEType: "image/png", Data: []byte("abc")},
			wantAfter: "[MCP image: mimeType=\"image/png\", size=3 bytes]",
		},
		{
			name:      "audio",
			block:     &mcp.AudioContent{MIMEType: "audio/wav", Data: []byte("abc")},
			wantAfter: "[MCP audio: mimeType=\"audio/wav\", size=3 bytes]",
		},
	}
	for _, test := range tests {
		for _, blockFirst := range []bool{true, false} {
			text := &mcp.TextContent{Text: "status"}
			contents := []mcp.Content{text, test.block}
			want := "status\n" + test.wantAfter
			if blockFirst {
				contents = []mcp.Content{test.block, text}
				want = test.wantAfter + "\nstatus"
				if strings.HasSuffix(test.wantAfter, "\n") {
					want = test.wantAfter + "status"
				}
			}
			tool := &mcpTool{
				name: "test_tool",
				mcpClient: &fixedResultMCPClient{result: &mcp.CallToolResult{
					StructuredContent: map[string]any{"status": "ok"},
					Content:           contents,
				}},
			}
			got, err := tool.Run(&agent.ContextMock{}, map[string]any{})
			if err != nil {
				t.Fatalf("%s (blockFirst=%v): Run() error = %v", test.name, blockFirst, err)
			}
			wantResult := map[string]any{
				"output":        map[string]any{"status": "ok"},
				"contentBlocks": want,
			}
			if diff := cmp.Diff(wantResult, got); diff != "" {
				t.Errorf("%s (blockFirst=%v): Run() mismatch (-want +got):\n%s", test.name, blockFirst, diff)
			}
		}
	}
}

func TestMCPToolResultReachesAnthropicRequest(t *testing.T) {
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5-20250929","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":5,"output_tokens":1}}`)
	}))
	defer srv.Close()

	m, err := anthropicmodel.NewModel(t.Context(), "claude-sonnet-4-5-20250929", anthropicmodel.ClientConfig{
		APIKey:  "test-key",
		BaseURL: srv.URL,
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}

	tool := &mcpTool{
		name: "test_tool",
		mcpClient: &fixedResultMCPClient{result: &mcp.CallToolResult{
			StructuredContent: map[string]any{"status": "ok"},
			Content: []mcp.Content{
				&mcp.TextContent{Text: "status"},
				&mcp.ImageContent{MIMEType: "image/png", Data: []byte("abc")},
			},
		}},
	}
	resp, err := tool.Run(&agent.ContextMock{}, map[string]any{})
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	req := &model.LLMRequest{Contents: []*genai.Content{
		genai.NewContentFromText("go", genai.RoleUser),
		{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call_1", Name: "test_tool", Args: map[string]any{}}}}},
		{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "call_1", Name: "test_tool", Response: resp}}}},
	}}
	for _, err := range m.GenerateContent(t.Context(), req, false) {
		if err != nil {
			t.Fatalf("GenerateContent() error = %v", err)
		}
	}

	var sent struct {
		Messages []struct {
			Content []struct {
				Type    string `json:"type"`
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &sent); err != nil {
		t.Fatalf("unmarshal request: %v", err)
	}
	var results []string
	for _, msg := range sent.Messages {
		for _, block := range msg.Content {
			if block.Type != "tool_result" {
				continue
			}
			for _, c := range block.Content {
				results = append(results, c.Text)
			}
		}
	}
	if len(results) != 1 {
		t.Fatalf("got %d tool_result text blocks, want 1", len(results))
	}
	var gotResult map[string]any
	if err := json.Unmarshal([]byte(results[0]), &gotResult); err != nil {
		t.Fatalf("tool_result text is not JSON: %v", err)
	}
	want := map[string]any{
		"output":        map[string]any{"status": "ok"},
		"contentBlocks": "status\n[MCP image: mimeType=\"image/png\", size=3 bytes]",
	}
	if diff := cmp.Diff(want, gotResult); diff != "" {
		t.Errorf("tool_result mismatch (-want +got):\n%s", diff)
	}
}
