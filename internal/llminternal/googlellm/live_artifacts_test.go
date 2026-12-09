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

package googlellm

import (
	"testing"

	"google.golang.org/genai"
)

// TestIsInternalLiveArtifactPart pins both halves of the predicate: the
// artifact:// scheme, and _adk_live as a whole path segment rather than a
// substring of a name.
func TestIsInternalLiveArtifactPart(t *testing.T) {
	t.Parallel()
	testCases := []struct {
		name string
		part *genai.Part
		want bool
	}{
		{
			name: "LiveAudioRef",
			part: &genai.Part{FileData: &genai.FileData{
				FileURI:  "artifact://app/user/session/_adk_live/adk_live_audio_storage_input_audio_1700000000000.pcm#0",
				MIMEType: "audio/pcm",
			}},
			want: true,
		},
		{
			// Only ADK's own artifact store uses this namespace, so the same
			// segment under another scheme is someone else's file.
			name: "OtherSchemeWithLiveSegment",
			part: &genai.Part{FileData: &genai.FileData{
				FileURI:  "gs://bucket/_adk_live/clip.wav",
				MIMEType: "audio/wav",
			}},
			want: false,
		},
		{
			// _adk_live has to match a whole path segment: a user's file may
			// well have the string in its name.
			name: "LiveSegmentInsideFilename",
			part: &genai.Part{FileData: &genai.FileData{
				FileURI:  "artifact://app/user/session/my_adk_live_notes.txt",
				MIMEType: "text/plain",
			}},
			want: false,
		},
		{
			name: "UserVisibleArtifactRef",
			part: &genai.Part{FileData: &genai.FileData{
				FileURI:  "artifact://app/user/session/report.pdf#1",
				MIMEType: "application/pdf",
			}},
			want: false,
		},
		{
			name: "TextPart",
			part: &genai.Part{Text: "artifact://app/user/session/_adk_live/audio.pcm#0"},
			want: false,
		},
		{
			name: "InlineAudio",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0x01}}},
			want: false,
		},
		{
			name: "NilPart",
			part: nil,
			want: false,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := IsInternalLiveArtifactPart(tc.part); got != tc.want {
				t.Errorf("IsInternalLiveArtifactPart() = %t, want %t", got, tc.want)
			}
		})
	}
}

func TestFilterOutMediaHistory_DropsAudioAndInternalArtifacts(t *testing.T) {
	t.Parallel()

	t.Run("IsAudioPart", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name string
			part *genai.Part
			want bool
		}{
			{name: "NilPart", part: nil, want: false},
			{name: "TextPart", part: &genai.Part{Text: "hello"}, want: false},
			{name: "InlineAudioPCM", part: &genai.Part{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{1}}}, want: true},
			{name: "InlineAudioMPEG", part: &genai.Part{InlineData: &genai.Blob{MIMEType: "audio/mpeg", Data: []byte{1}}}, want: true},
			{name: "InlineImagePNG", part: &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}}, want: false},
			{name: "InlineVideoMP4", part: &genai.Part{InlineData: &genai.Blob{MIMEType: "video/mp4", Data: []byte{1}}}, want: false},
			{name: "FileAudioWAV", part: &genai.Part{FileData: &genai.FileData{FileURI: "files/clip", MIMEType: "audio/wav"}}, want: true},
			{name: "FileAudioPCM", part: &genai.Part{FileData: &genai.FileData{FileURI: "files/clip", MIMEType: "audio/pcm"}}, want: true},
			{name: "FilePDF", part: &genai.Part{FileData: &genai.FileData{FileURI: "artifact://a/u/s/report.pdf#1", MIMEType: "application/pdf"}}, want: false},
			{name: "FileZipInternal", part: &genai.Part{FileData: &genai.FileData{FileURI: "artifact://a/u/s/_adk_live/frames.zip#0", MIMEType: "application/zip"}}, want: false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				if got := IsAudioPart(tc.part); got != tc.want {
					t.Errorf("IsAudioPart() = %t, want %t", got, tc.want)
				}
			})
		}
	})

	t.Run("FilterOutMediaHistory_MixedAndNonMutating", func(t *testing.T) {
		t.Parallel()
		inlineImg := &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte("png")}}
		inlineVid := &genai.Part{InlineData: &genai.Blob{MIMEType: "video/mp4", Data: []byte("mp4")}}
		userPDF := &genai.Part{FileData: &genai.FileData{FileURI: "artifact://a/u/s/report.pdf#1", MIMEType: "application/pdf"}}
		gcsNonArtifact := &genai.Part{FileData: &genai.FileData{FileURI: "gs://bucket/_adk_live/doc.pdf", MIMEType: "application/pdf"}}
		fnCall := &genai.Part{FunctionCall: &genai.FunctionCall{Name: "lookup"}}
		fnResp := &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "lookup", Response: map[string]any{"ok": true}}}

		userTurn := &genai.Content{
			Role: genai.RoleUser,
			Parts: []*genai.Part{
				nil,
				{Text: "hi"},
				{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte("a")}},
				{FileData: &genai.FileData{FileURI: "files/clip.wav", MIMEType: "audio/wav"}},
				{FileData: &genai.FileData{FileURI: "artifact://a/u/s/_adk_live/frames.zip#0", MIMEType: "application/zip"}},
				inlineImg,
				inlineVid,
				userPDF,
				gcsNonArtifact,
			},
		}
		history := []*genai.Content{
			nil,
			userTurn,
			{Role: genai.RoleUser, Parts: []*genai.Part{
				{FileData: &genai.FileData{FileURI: "files/clip", MIMEType: "audio/pcm"}},
			}},
			{Role: genai.RoleModel, Parts: []*genai.Part{
				{Text: "ok"},
				{InlineData: &genai.Blob{MIMEType: "audio/mpeg", Data: []byte("m")}},
			}},
			{Role: genai.RoleModel, Parts: []*genai.Part{fnCall}},
			{Role: genai.RoleUser, Parts: []*genai.Part{fnResp}},
		}

		got := FilterOutMediaHistory(history)
		if len(got) != 4 {
			t.Fatalf("len(FilterOutMediaHistory) = %d, want 4", len(got))
		}
		if len(userTurn.Parts) != 9 {
			t.Errorf("caller userTurn.Parts mutated: len = %d, want 9", len(userTurn.Parts))
		}
		if got[0] == userTurn {
			t.Errorf("FilterOutMediaParts returned caller Content pointer instead of a new wrapper")
		}
		if got[0].Role != genai.RoleUser || len(got[0].Parts) != 5 {
			t.Fatalf("got[0] = (role=%q, len=%d), want (role=%q, len=5)", got[0].Role, len(got[0].Parts), genai.RoleUser)
		}
		if got[0].Parts[0].Text != "hi" || got[0].Parts[1] != inlineImg || got[0].Parts[2] != inlineVid || got[0].Parts[3] != userPDF || got[0].Parts[4] != gcsNonArtifact {
			t.Errorf("got[0].Parts = %+v, want [text:hi, image/png, video/mp4, report.pdf, gs doc.pdf]", got[0].Parts)
		}
		if got[1].Role != genai.RoleModel || len(got[1].Parts) != 1 || got[1].Parts[0].Text != "ok" {
			t.Errorf("got[1] = %+v, want model[text:ok]", got[1])
		}
		if got[2].Role != genai.RoleModel || len(got[2].Parts) != 1 || got[2].Parts[0] != fnCall {
			t.Errorf("got[2] = %+v, want model[functionCall:lookup]", got[2])
		}
		if got[3].Role != genai.RoleUser || len(got[3].Parts) != 1 || got[3].Parts[0] != fnResp {
			t.Errorf("got[3] = %+v, want user[functionResponse:lookup]", got[3])
		}
	})

	t.Run("AllFilteredAndEmptyInputs", func(t *testing.T) {
		t.Parallel()
		if got := FilterOutMediaParts(nil); got != nil {
			t.Errorf("FilterOutMediaParts(nil) = %+v, want nil", got)
		}
		if got := FilterOutMediaParts(&genai.Content{Role: genai.RoleUser}); got != nil {
			t.Errorf("FilterOutMediaParts(empty) = %+v, want nil", got)
		}
		allDropped := FilterOutMediaHistory([]*genai.Content{
			nil,
			{Role: genai.RoleUser, Parts: []*genai.Part{
				nil,
				{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte("a")}},
				{FileData: &genai.FileData{FileURI: "artifact://a/u/s/_adk_live/frames.zip#0", MIMEType: "application/zip"}},
			}},
		})
		if len(allDropped) != 0 {
			t.Errorf("len(allDropped) = %d, want 0", len(allDropped))
		}
		if got := FilterOutMediaHistory(nil); len(got) != 0 {
			t.Errorf("len(FilterOutMediaHistory(nil)) = %d, want 0", len(got))
		}
	})
}
