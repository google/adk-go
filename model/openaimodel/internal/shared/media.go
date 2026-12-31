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
	"fmt"
	"slices"
	"strings"

	"google.golang.org/genai"
)

// MediaKind names what a part's media is, as its MIME type reports it. It
// answers "what is this", never "which field carries it": the endpoints differ
// on the second question and agree on the first.
type MediaKind string

const (
	// MediaKindImage is a MIME type in the image/ tree.
	MediaKindImage MediaKind = "image"
	// MediaKindAudio is a MIME type in the audio/ tree.
	MediaKindAudio MediaKind = "audio"
	// MediaKindVideo is a MIME type in the video/ tree.
	MediaKindVideo MediaKind = "video"
	// MediaKindFile is any other MIME type. Responses sends every file kind
	// as an input_file.
	MediaKindFile MediaKind = "file"
)

// MediaSource names where the bytes are. It varies independently of
// [MediaKind]: an image can arrive inline, as an uploaded file id or as a URL,
// and which of those it is decides the wire field an endpoint reaches for even
// when the kind does not change.
type MediaSource string

const (
	// MediaSourceData is raw bytes carried in the request itself.
	MediaSourceData MediaSource = "data"
	// MediaSourceFileID is a file already uploaded to the provider, named by
	// the id it was given.
	MediaSourceFileID MediaSource = "file_id"
	// MediaSourceURL is a location the provider is expected to fetch.
	MediaSourceURL MediaSource = "url"
)

// fileIDPrefix is the shape of an OpenAI file id. A genai.FileData URI with
// this prefix names an upload rather than a location to fetch, and both
// endpoints have a dedicated field for it.
const fileIDPrefix = "file-"

// Media is a part's InlineData or FileData reduced to plain values: what it
// is, where it is, and the two labels a request needs to carry it. It holds no
// openai-go types, because the two endpoints disagree on those and agree on
// this.
type Media struct {
	// Kind is what the MIME type says the media is.
	Kind MediaKind
	// Source is where the bytes are.
	Source MediaSource
	// MIMEType is the type as the part declared it, parameters and all, for an
	// endpoint to send or to name in a rejection.
	MIMEType string
	// Filename is the part's display name, with "inline_data" as the fallback
	// for unnamed inline data. It may be empty for file IDs and URLs.
	Filename string

	// Data is the raw bytes, set only when Source is [MediaSourceData].
	Data []byte
	// FileID is the provider's id for an earlier upload, set only when Source
	// is [MediaSourceFileID].
	FileID string
	// URL is the location to fetch, set only when Source is [MediaSourceURL].
	URL string
}

// DataURL renders inline bytes as the data URL both endpoints accept in place
// of a location. It is built here rather than in each endpoint so that the
// encoding has one definition and one test.
//
// The MIME type is trimmed, because surrounding whitespace is tolerated when
// reading the kind off a type but not when writing one into a URL: " image/png"
// classifies as an image and then renders "data: image/png;base64,…", which is
// not a data URL at all. Case and any parameters are left as the part declared
// them — media types are case-insensitive, and a parameter belongs on the wire.
//
// It returns "" for media that is not inline, there being no bytes to render.
func (m Media) DataURL() string {
	if m.Source != MediaSourceData {
		return ""
	}
	const prefix, sep = "data:", ";base64,"
	mime := strings.TrimSpace(m.MIMEType)
	var b strings.Builder
	b.Grow(len(prefix) + len(mime) + len(sep) + base64.StdEncoding.EncodedLen(len(m.Data)))
	b.WriteString(prefix)
	b.WriteString(mime)
	b.WriteString(sep)
	// Encode through a stack buffer so the builder's buffer is the only
	// allocation; the chunk size is a multiple of 3 so only the last chunk is
	// padded.
	var buf [1024]byte
	for chunk := range slices.Chunk(m.Data, len(buf)/4*3) {
		b.Write(base64.StdEncoding.AppendEncode(buf[:0], chunk))
	}
	return b.String()
}

// ClassifyMedia reduces a part's media fields to [Media] values, in the order
// a request must carry them: InlineData before FileData, since a part holding
// both presents them in that order and the content list has to keep it.
//
// It returns nil for a part carrying no media. It rejects media it cannot
// label rather than guessing one. Defaulting a missing MIME type to
// application/octet-stream, as adk-python does, would tell the server the
// bytes are opaque when in fact nobody has looked.
//
// Deciding whether a labeled kind is sendable is left to the caller, because
// that is the half the two endpoints answer differently.
func ClassifyMedia(part *genai.Part) ([]Media, error) {
	if part == nil {
		return nil, nil
	}
	var out []Media
	if blob := part.InlineData; blob != nil {
		m, err := classifyInlineData(blob)
		if err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	if fd := part.FileData; fd != nil {
		m, err := classifyFileData(fd)
		if err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, nil
}

// classifyInlineData labels a blob of raw bytes.
func classifyInlineData(blob *genai.Blob) (Media, error) {
	if blob.MIMEType == "" {
		return Media{}, fmt.Errorf("%w: inline data", ErrMediaMIMETypeRequired)
	}
	if len(blob.Data) == 0 {
		return Media{}, fmt.Errorf("%w: inline data of type %s", ErrMediaDataRequired, blob.MIMEType)
	}
	return Media{
		Kind:     mediaKindOf(blob.MIMEType),
		Source:   MediaSourceData,
		MIMEType: blob.MIMEType,
		Filename: inlineFilename(blob.DisplayName),
		Data:     blob.Data,
	}, nil
}

// defaultInlineFilename names inline bytes that arrive without a display name.
// A file sent as data needs a filename on the Responses API, and adk-python
// fills the same gap with the same value.
const defaultInlineFilename = "inline_data"

func inlineFilename(displayName string) string {
	if displayName == "" {
		return defaultInlineFilename
	}
	return displayName
}

// classifyFileData labels media held somewhere else, splitting an uploaded
// file id from a location to fetch. Errors name the kind of source and never
// the URI, which can be a presigned URL whose query string carries a secret. The split is made on the URI alone: an
// image uploaded to the provider is still a file id, and sending it as a
// location would ask the server to fetch a string that is not one.
func classifyFileData(fd *genai.FileData) (Media, error) {
	if fd.FileURI == "" {
		return Media{}, fmt.Errorf("%w: file data", ErrMediaURIRequired)
	}
	if fd.MIMEType == "" {
		return Media{}, fmt.Errorf("%w: file data", ErrMediaMIMETypeRequired)
	}
	m := Media{
		Kind:     mediaKindOf(fd.MIMEType),
		MIMEType: fd.MIMEType,
		Filename: fd.DisplayName,
	}
	if strings.HasPrefix(fd.FileURI, fileIDPrefix) {
		m.Source = MediaSourceFileID
		m.FileID = fd.FileURI
		return m, nil
	}
	m.Source = MediaSourceURL
	m.URL = fd.FileURI
	return m, nil
}

// mediaKindOf reads the kind off a MIME type's top-level type, normalising the
// case and the surrounding whitespace a sender may vary without changing what
// the media is.
//
// Parameters after the subtype need no stripping: they can only follow the
// subtype, so the prefix test below never reaches them.
func mediaKindOf(mimeType string) MediaKind {
	essence := strings.ToLower(strings.TrimSpace(mimeType))
	switch {
	case strings.HasPrefix(essence, "image/"):
		return MediaKindImage
	case strings.HasPrefix(essence, "audio/"):
		return MediaKindAudio
	case strings.HasPrefix(essence, "video/"):
		return MediaKindVideo
	default:
		return MediaKindFile
	}
}
