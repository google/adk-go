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

package shared

import (
	"encoding/base64"
	"errors"
	"reflect"
	"strings"
	"testing"

	"google.golang.org/genai"
)

func TestClassifyMedia(t *testing.T) {
	tests := []struct {
		name string
		part *genai.Part
		want []Media
	}{
		{
			name: "nil part",
			part: nil,
		},
		{
			name: "part without media",
			part: &genai.Part{Text: "just words"},
		},
		{
			name: "inline image",
			part: &genai.Part{InlineData: &genai.Blob{
				MIMEType: "image/png",
				Data:     []byte{0x89, 'P', 'N', 'G'},
			}},
			want: []Media{{
				Kind:     MediaKindImage,
				Source:   MediaSourceData,
				MIMEType: "image/png",
				Filename: "inline_data",
				Data:     []byte{0x89, 'P', 'N', 'G'},
			}},
		},
		{
			name: "inline pdf keeps its display name",
			part: &genai.Part{InlineData: &genai.Blob{
				MIMEType:    "application/pdf",
				DisplayName: "invoice.pdf",
				Data:        []byte("%PDF-1.7"),
			}},
			want: []Media{{
				Kind:     MediaKindFile,
				Source:   MediaSourceData,
				MIMEType: "application/pdf",
				Filename: "invoice.pdf",
				Data:     []byte("%PDF-1.7"),
			}},
		},
		{
			name: "inline audio is labeled, not rejected here",
			part: &genai.Part{InlineData: &genai.Blob{
				MIMEType: "audio/mpeg",
				Data:     []byte("ID3"),
			}},
			want: []Media{{
				Kind:     MediaKindAudio,
				Source:   MediaSourceData,
				MIMEType: "audio/mpeg",
				Filename: "inline_data",
				Data:     []byte("ID3"),
			}},
		},
		{
			name: "inline video is labeled, not rejected here",
			part: &genai.Part{InlineData: &genai.Blob{
				MIMEType: "video/mp4",
				Data:     []byte("ftyp"),
			}},
			want: []Media{{
				Kind:     MediaKindVideo,
				Source:   MediaSourceData,
				MIMEType: "video/mp4",
				Filename: "inline_data",
				Data:     []byte("ftyp"),
			}},
		},
		{
			// The point of splitting kind from source: an uploaded image is an
			// image whose bytes are a file id, and the field an endpoint
			// reaches for follows the source, not the kind.
			name: "image by file id is a file id, not a url",
			part: &genai.Part{FileData: &genai.FileData{
				MIMEType: "image/jpeg",
				FileURI:  "file-abc123",
			}},
			want: []Media{{
				Kind:     MediaKindImage,
				Source:   MediaSourceFileID,
				MIMEType: "image/jpeg",
				FileID:   "file-abc123",
			}},
		},
		{
			name: "image by url",
			part: &genai.Part{FileData: &genai.FileData{
				MIMEType: "image/webp",
				FileURI:  "https://example.test/cat.webp",
			}},
			want: []Media{{
				Kind:     MediaKindImage,
				Source:   MediaSourceURL,
				MIMEType: "image/webp",
				URL:      "https://example.test/cat.webp",
			}},
		},
		{
			name: "pdf by url",
			part: &genai.Part{FileData: &genai.FileData{
				MIMEType:    "application/pdf",
				FileURI:     "https://example.test/spec.pdf",
				DisplayName: "spec.pdf",
			}},
			want: []Media{{
				Kind:     MediaKindFile,
				Source:   MediaSourceURL,
				MIMEType: "application/pdf",
				Filename: "spec.pdf",
				URL:      "https://example.test/spec.pdf",
			}},
		},
		{
			// Case, surrounding whitespace and trailing parameters are all
			// things a sender may vary without changing what the media is.
			name: "case, padding and parameters do not change the kind",
			part: &genai.Part{InlineData: &genai.Blob{
				MIMEType: "  IMAGE/PNG; charset=binary ",
				Data:     []byte{0x89},
			}},
			want: []Media{{
				Kind:   MediaKindImage,
				Source: MediaSourceData,
				// The declared type is kept verbatim: it is what goes on the
				// wire, and rewriting it would change the request.
				MIMEType: "  IMAGE/PNG; charset=binary ",
				Filename: "inline_data",
				Data:     []byte{0x89},
			}},
		},
		{
			// A part can hold both, and the order has to be the one the
			// request will carry.
			name: "inline data comes before file data",
			part: &genai.Part{
				InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{0x89}},
				FileData:   &genai.FileData{MIMEType: "application/pdf", FileURI: "file-xyz"},
			},
			want: []Media{
				{Kind: MediaKindImage, Source: MediaSourceData, MIMEType: "image/png", Filename: "inline_data", Data: []byte{0x89}},
				{Kind: MediaKindFile, Source: MediaSourceFileID, MIMEType: "application/pdf", FileID: "file-xyz"},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ClassifyMedia(tt.part)
			if err != nil {
				t.Fatalf("ClassifyMedia() err = %v, want nil", err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("ClassifyMedia() = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestClassifyMedia_Errors(t *testing.T) {
	tests := []struct {
		name    string
		part    *genai.Part
		wantErr error
		// wantNamed is a substring the message must carry, so a rejection says
		// which media it is about rather than only that one was rejected.
		wantNamed string
		// wantAbsent is text the error must not contain.
		wantAbsent string
	}{
		{
			name:      "inline data without a mime type",
			part:      &genai.Part{InlineData: &genai.Blob{Data: []byte{0x89}}},
			wantErr:   ErrMediaMIMETypeRequired,
			wantNamed: "inline data",
		},
		{
			name: "file data without a mime type does not echo the uri",
			part: &genai.Part{FileData: &genai.FileData{
				FileURI: "https://example.test/mystery?X-Signature=secret",
			}},
			wantErr:    ErrMediaMIMETypeRequired,
			wantNamed:  "file data",
			wantAbsent: "example.test",
		},
		{
			name: "inline data with no bytes names the type",
			part: &genai.Part{InlineData: &genai.Blob{
				MIMEType: "image/png",
			}},
			wantErr:   ErrMediaDataRequired,
			wantNamed: "image/png",
		},
		{
			name:      "file data without a uri",
			part:      &genai.Part{FileData: &genai.FileData{MIMEType: "image/png"}},
			wantErr:   ErrMediaURIRequired,
			wantNamed: "file data",
		},
		{
			// The first field in request order decides the error, so a bad
			// blob is not masked by a good file reference behind it.
			name: "a bad blob is reported even with sound file data behind it",
			part: &genai.Part{
				InlineData: &genai.Blob{Data: []byte{0x89}},
				FileData:   &genai.FileData{MIMEType: "image/png", FileURI: "file-ok"},
			},
			wantErr:   ErrMediaMIMETypeRequired,
			wantNamed: "inline data",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ClassifyMedia(tt.part)
			if !errors.Is(err, tt.wantErr) {
				t.Fatalf("ClassifyMedia() err = %v, want %v", err, tt.wantErr)
			}
			if !strings.Contains(err.Error(), tt.wantNamed) {
				t.Errorf("ClassifyMedia() err = %q, want it to name %q", err, tt.wantNamed)
			}
			if tt.wantAbsent != "" && strings.Contains(err.Error(), tt.wantAbsent) {
				t.Errorf("ClassifyMedia() err = %q, want it free of %q", err, tt.wantAbsent)
			}
			if got != nil {
				t.Errorf("ClassifyMedia() = %+v on error, want nil: a partial list would be sent", got)
			}
		})
	}
}

func TestMediaDataURL(t *testing.T) {
	inline := Media{
		Source:   MediaSourceData,
		MIMEType: "image/png",
		Data:     []byte{0x89, 'P', 'N', 'G'},
	}
	if got, want := inline.DataURL(), "data:image/png;base64,iVBORw=="; got != want {
		t.Errorf("DataURL() = %q, want %q", got, want)
	}

	// Media held elsewhere has no bytes to render, and must not be handed a
	// data URL of the empty string, which a server would read as empty media.
	for _, m := range []Media{
		{Source: MediaSourceFileID, MIMEType: "image/png", FileID: "file-abc"},
		{Source: MediaSourceURL, MIMEType: "image/png", URL: "https://example.test/a.png"},
	} {
		if got := m.DataURL(); got != "" {
			t.Errorf("DataURL() = %q for source %s, want \"\"", got, m.Source)
		}
	}
}

// TestDataURLTrimsTheDeclaredMIMEType is the asymmetry between reading a MIME
// type and writing one: mediaKindOf tolerates whitespace so that " image/png"
// is still classified as an image, and a data URL does not, because the space
// lands inside the URL and stops it being one.
func TestDataURLTrimsTheDeclaredMIMEType(t *testing.T) {
	tests := []struct {
		name string
		mime string
		want string
	}{
		{"leading space", " image/png", "data:image/png;base64,AQ=="},
		{"trailing space", "image/png ", "data:image/png;base64,AQ=="},
		{"surrounding whitespace", "\timage/png\n", "data:image/png;base64,AQ=="},
		// Case and parameters are the part's to declare: media types are
		// case-insensitive, and a parameter is meaningful on the wire.
		{"case is left alone", "IMAGE/PNG", "data:IMAGE/PNG;base64,AQ=="},
		{"parameters are kept", "image/png;charset=utf-8", "data:image/png;charset=utf-8;base64,AQ=="},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			media, err := ClassifyMedia(&genai.Part{InlineData: &genai.Blob{MIMEType: tt.mime, Data: []byte{1}}})
			if err != nil {
				t.Fatalf("ClassifyMedia() err = %v", err)
			}
			if got := media[0].DataURL(); got != tt.want {
				t.Errorf("DataURL() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestMediaDataURL_EdgeCases(t *testing.T) {
	tests := []struct {
		name string
		m    Media
		want string
	}{
		{
			// Holding bytes does not make media inline. Only the source says
			// so, and the zero source is not MediaSourceData.
			name: "bytes without a source are not inline",
			m:    Media{MIMEType: "image/png", Data: []byte{1}},
			want: "",
		},
		{
			name: "no bytes leaves the payload empty",
			m:    Media{Source: MediaSourceData, MIMEType: "image/png"},
			want: "data:image/png;base64,",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.m.DataURL(); got != tt.want {
				t.Errorf("DataURL() differs from expected output: got %d bytes, want %d", len(got), len(tt.want))
			}
		})
	}
}

// TestMediaDataURL_ChunkBoundariesAndBinary holds DataURL to the encoding of
// the same bytes in one piece. DataURL encodes 768 bytes at a time, so the
// lengths sit on either side of one chunk and of two: padding belongs at the
// end of the payload and nowhere inside it, whatever is left over for the last
// chunk.
func TestMediaDataURL_ChunkBoundariesAndBinary(t *testing.T) {
	const prefix = "data:application/octet-stream;base64,"
	for _, n := range []int{767, 768, 769, 770, 1536, 1537} {
		data := make([]byte, n)
		for i := range data {
			// Every byte value appears, and the sequence shifts by one every
			// 256 bytes so that no two chunks are alike. Plain byte(i) repeats
			// every 256 bytes, which divides 768: each chunk would then hold
			// the same bytes, and encoding the first one twice would pass.
			data[i] = byte(i + i/256)
		}
		m := Media{Source: MediaSourceData, MIMEType: "application/octet-stream", Data: data}
		got, want := m.DataURL(), prefix+base64.StdEncoding.EncodeToString(data)
		if got == want {
			continue
		}
		// The lengths agree for most ways of getting this wrong, so the
		// failure names where the two part ways.
		at := 0
		for at < len(got) && at < len(want) && got[at] == want[at] {
			at++
		}
		t.Errorf("DataURL() of %d bytes departs from the reference encoding at offset %d: got %d bytes, want %d", n, at, len(got), len(want))
	}
}

// dataURLSink keeps a result reachable, so that the compiler cannot drop the
// allocation being counted.
var dataURLSink string

// TestMediaDataURL_Allocations pins what DataURL costs. A data URL is a third
// larger than the media it carries and media runs to megabytes, so building
// one must allocate the URL itself and no intermediate copy of it.
func TestMediaDataURL_Allocations(t *testing.T) {
	tests := []struct {
		name string
		m    Media
		want float64
	}{
		{
			// 3054 bytes encode to 4072, which the 28 bytes of
			// "data:application/pdf;base64," bring to 4100, four past the 4096
			// the allocator rounds a smaller request up to. Dropping any of
			// the four terms passed to Grow leaves the request at or below
			// 4096 bytes and forces growth.
			name: "inline data is one allocation",
			m:    Media{Source: MediaSourceData, MIMEType: "application/pdf", Data: make([]byte, 3054)},
			want: 1,
		},
		{
			name: "media held elsewhere allocates nothing",
			m:    Media{Source: MediaSourceFileID, MIMEType: "application/pdf", FileID: "file-abc"},
			want: 0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := testing.AllocsPerRun(100, func() { dataURLSink = tt.m.DataURL() })
			if got != tt.want {
				t.Errorf("DataURL() allocated %v times per call, want %v", got, tt.want)
			}
		})
	}
}

func BenchmarkMediaDataURL(b *testing.B) {
	for _, bm := range []struct {
		name string
		size int
	}{
		{"64B", 64},
		{"4KiB", 4 << 10},
		{"64KiB", 64 << 10},
		{"1MiB", 1 << 20},
		{"10MiB", 10 << 20},
	} {
		b.Run(bm.name, func(b *testing.B) {
			m := Media{Source: MediaSourceData, MIMEType: "application/pdf", Data: make([]byte, bm.size)}
			b.ReportAllocs()
			b.SetBytes(int64(bm.size))
			for b.Loop() {
				dataURLSink = m.DataURL()
			}
		})
	}
}
