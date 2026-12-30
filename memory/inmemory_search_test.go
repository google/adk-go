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

package memory_test

import (
	"strconv"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"golang.org/x/text/unicode/norm"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func Test_inMemoryService_SearchMemory_Ranking(t *testing.T) {
	for _, tt := range []struct {
		name  string
		texts []string
		query string
		want  []string
	}{
		{
			name:  "most query words first",
			texts: []string{"deploy ready", "ready", "deploy status ready", "unrelated"},
			query: "deploy status ready",
			want:  []string{"2", "0", "1"},
		},
		{
			name:  "repeated words count once",
			texts: []string{"ready ready ready", "deploy status", "ready deploy"},
			query: "READY ready ready deploy status",
			want:  []string{"1", "2", "0"},
		},
		{
			name:  "token and substring matches count once",
			texts: []string{"caf\u00e9", "deploy ready", "CAF\u00c9 deploy"},
			query: "caf\u00e9 deploy ready",
			want:  []string{"1", "2", "0"},
		},
		{
			name:  "combine token and non ASCII substring scores",
			texts: []string{"deploy", "\u6211\u559c\u6b22\u673a\u5668\u5b66\u4e60 deploy", "\u6211\u559c\u6b22\u673a\u5668\u5b66\u4e60"},
			query: "deploy \u673a\u5668\u5b66\u4e60",
			want:  []string{"1", "0", "2"},
		},
		{
			// The query word python入門 counts once whole and once per run,
			// python and 入門, so the second event scores 3 and the first 2.
			name:  "runs of a mixed-script query word count separately",
			texts: []string{"Python tutorial", "Python\u5165\u9580 guide", "unrelated"},
			query: "Python\u5165\u9580 tutorial",
			want:  []string{"1", "0"},
		},
		{
			name:  "empty query",
			texts: []string{"ready"},
		},
		{
			name:  "no matching words",
			texts: []string{"ready"},
			query: "missing",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := memory.InMemoryService()
			var events []*session.Event
			for i, text := range tt.texts {
				events = append(events, memoryTextEvent(strconv.Itoa(i), text))
			}
			if err := s.AddSessionToMemory(t.Context(), makeSession(t, "app", "user", "session", events)); err != nil {
				t.Fatal(err)
			}
			got, err := s.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: tt.query})
			if err != nil {
				t.Fatal(err)
			}
			var ids []string
			for _, entry := range got.Memories {
				ids = append(ids, entry.ID)
			}
			if diff := cmp.Diff(tt.want, ids); diff != "" {
				t.Errorf("SearchMemory() order mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func Test_inMemoryService_SearchMemory_LimitAndSessionOrder(t *testing.T) {
	s := memory.InMemoryService()
	// Timestamps are equal, and session IDs run backwards so they cannot define tie order.
	for i := range 12 {
		var events []*session.Event
		for j := range 2 {
			e := memoryTextEvent(strconv.Itoa(2*i+j), "note about work")
			e.Timestamp = time.Unix(100, 0)
			events = append(events, e)
		}
		if err := s.AddSessionToMemory(t.Context(), makeSession(t, "app", "user", strconv.Itoa(12-i), events)); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.AddSessionToMemory(t.Context(), makeSession(t, "app", "user", "best", []*session.Event{
		memoryTextEvent("best", "backlog note about work"),
	})); err != nil {
		t.Fatal(err)
	}

	want := []string{"best", "0", "1", "2", "3", "4", "5", "6", "7", "8"}
	for i := range 20 {
		got, err := s.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "work backlog note"})
		if err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, entry := range got.Memories {
			ids = append(ids, entry.ID)
		}
		if diff := cmp.Diff(want, ids); diff != "" {
			t.Fatalf("SearchMemory() iteration %d mismatch (-want +got):\n%s", i, diff)
		}
	}
}

func Test_inMemoryService_SearchMemory_TiesNewestFirst(t *testing.T) {
	s := memory.InMemoryService()
	// Events are stored out of time order, so insertion order cannot pass.
	for _, day := range []int{3, 12, 1, 7, 10, 5, 2, 11, 9, 4, 8, 6} {
		e := memoryTextEvent(strconv.Itoa(day), "my address")
		e.Timestamp = time.Date(2026, 1, day, 0, 0, 0, 0, time.UTC)
		if err := s.AddSessionToMemory(t.Context(), makeSession(t, "app", "user", strconv.Itoa(day), []*session.Event{e})); err != nil {
			t.Fatal(err)
		}
	}
	best := memoryTextEvent("best", "my home address")
	best.Timestamp = time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	if err := s.AddSessionToMemory(t.Context(), makeSession(t, "app", "user", "best", []*session.Event{best})); err != nil {
		t.Fatal(err)
	}

	got, err := s.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "home address"})
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, entry := range got.Memories {
		ids = append(ids, entry.ID)
	}
	want := []string{"best", "12", "11", "10", "9", "8", "7", "6", "5", "4"}
	if diff := cmp.Diff(want, ids); diff != "" {
		t.Errorf("SearchMemory() order mismatch (-want +got):\n%s", diff)
	}
}

func Test_inMemoryService_SearchMemory_ReplacedSessionOrder(t *testing.T) {
	s := memory.InMemoryService()
	for _, sess := range []session.Session{
		makeSession(t, "app", "user", "z", []*session.Event{memoryTextEvent("old", "note")}),
		makeSession(t, "app", "user", "empty", nil),
		makeSession(t, "app", "user", "a", []*session.Event{memoryTextEvent("last", "note")}),
		makeSession(t, "app", "user", "z", []*session.Event{memoryTextEvent("replacement", "note")}),
		makeSession(t, "app", "user", "empty", []*session.Event{memoryTextEvent("middle", "note")}),
	} {
		if err := s.AddSessionToMemory(t.Context(), sess); err != nil {
			t.Fatal(err)
		}
	}
	for i := range 20 {
		got, err := s.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "note"})
		if err != nil {
			t.Fatal(err)
		}
		var ids []string
		for _, entry := range got.Memories {
			ids = append(ids, entry.ID)
		}
		if diff := cmp.Diff([]string{"replacement", "middle", "last"}, ids); diff != "" {
			t.Fatalf("SearchMemory() iteration %d mismatch (-want +got):\n%s", i, diff)
		}
	}
}

func Test_inMemoryService_SearchMemory_NonASCII(t *testing.T) {
	for _, tt := range []struct {
		name  string
		parts []string
		query string
		want  int
	}{
		{name: "Chinese substring", parts: []string{"\u6211\u559c\u6b22\u673a\u5668\u5b66\u4e60"}, query: "\u673a\u5668\u5b66\u4e60", want: 1},
		{name: "Chinese no match", parts: []string{"\u6211\u559c\u6b22\u673a\u5668\u5b66\u4e60"}, query: "\u5929\u6c14\u9884\u62a5"},
		{name: "Japanese substring", parts: []string{"\u79c1\u306e\u540d\u524d\u306f\u592a\u90ce\u3067\u3059"}, query: "\u592a\u90ce", want: 1},
		{name: "non ASCII case folding", parts: []string{"CAF\u00c9TERIA"}, query: "caf\u00e9", want: 1},
		{name: "substring in later part", parts: []string{"hello", "\u6211\u559c\u6b22\u673a\u5668\u5b66\u4e60"}, query: "\u673a\u5668\u5b66\u4e60", want: 1},
		{name: "do not join words across parts", parts: []string{"\u673a\u5668", "\u5b66\u4e60"}, query: "\u673a\u5668\u5b66\u4e60"},
		{name: "ASCII partial word does not match", parts: []string{"Python"}, query: "thon"},
		{name: "ASCII token matches", parts: []string{"Python"}, query: "python", want: 1},
		{name: "empty text", parts: []string{""}, query: "\u673a\u5668"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := memory.InMemoryService()
			e := memoryTextEvent("event", tt.parts...)
			if err := s.AddSessionToMemory(t.Context(), makeSession(t, "app", "user", "session", []*session.Event{e})); err != nil {
				t.Fatal(err)
			}
			got, err := s.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: tt.query})
			if err != nil {
				t.Fatal(err)
			}
			if len(got.Memories) != tt.want {
				t.Fatalf("SearchMemory() returned %d entries, want %d", len(got.Memories), tt.want)
			}
		})
	}
}

func Test_inMemoryService_SearchMemory_SkipsThoughtParts(t *testing.T) {
	thought := &genai.Part{Text: "secret plan", Thought: true}
	visible := genai.NewPartFromText("deploy ready")
	s := memory.InMemoryService()
	if err := s.AddSessionToMemory(t.Context(), makeSession(t, "app", "user", "session", []*session.Event{
		{ID: "thought-only", LLMResponse: model.LLMResponse{Content: genai.NewContentFromParts([]*genai.Part{thought}, genai.RoleModel)}},
		{ID: "mixed", LLMResponse: model.LLMResponse{Content: genai.NewContentFromParts([]*genai.Part{thought, visible}, genai.RoleModel)}},
	})); err != nil {
		t.Fatal(err)
	}

	got, err := s.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "secret plan"})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Memories) != 0 {
		t.Errorf("SearchMemory(%q) matched thought text, got %d entries", "secret plan", len(got.Memories))
	}

	got, err = s.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "deploy"})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Memories) != 1 {
		t.Fatalf("SearchMemory(%q) returned %d entries, want 1", "deploy", len(got.Memories))
	}
	want := genai.NewContentFromParts([]*genai.Part{visible}, genai.RoleModel)
	if diff := cmp.Diff(want, got.Memories[0].Content); diff != "" {
		t.Errorf("SearchMemory() content mismatch (-want +got):\n%s", diff)
	}
}

func memoryTextEvent(id string, texts ...string) *session.Event {
	var parts []*genai.Part
	for _, text := range texts {
		parts = append(parts, genai.NewPartFromText(text))
	}
	return &session.Event{
		ID: id,
		LLMResponse: model.LLMResponse{
			Content: genai.NewContentFromParts(parts, genai.RoleUser),
		},
	}
}

func Test_inMemoryService_SearchMemory_PreservesBlobPartsAndSkipsThoughtsInAddedEvents(t *testing.T) {
	svc := memory.InMemoryService()
	addEvents(t, svc, "s1", &session.Event{
		ID: "mixed",
		LLMResponse: model.LLMResponse{Content: genai.NewContentFromParts([]*genai.Part{
			genai.NewPartFromBytes([]byte("abc"), "text/plain"),
			{Text: "secretplan", Thought: true},
			genai.NewPartFromText("hello world"),
		}, genai.RoleModel)},
	})

	if got := search(t, svc, "secretplan"); len(got.Memories) != 0 {
		t.Errorf("SearchMemory(%q) matched thought text, got %d entries", "secretplan", len(got.Memories))
	}

	got := search(t, svc, "hello")
	if len(got.Memories) != 1 {
		t.Fatalf("SearchMemory(%q) returned %d entries, want 1", "hello", len(got.Memories))
	}
	want := []*genai.Part{
		genai.NewPartFromBytes([]byte("abc"), "text/plain"),
		genai.NewPartFromText("hello world"),
	}
	if diff := cmp.Diff(want, got.Memories[0].Content.Parts); diff != "" {
		t.Errorf("SearchMemory() parts mismatch (-want +got):\n%s", diff)
	}
}

func Test_inMemoryService_SearchMemory_TokenizationNFCAndScriptSplitting(t *testing.T) {
	for _, tt := range []struct {
		name  string
		text  string
		query string
		want  int
	}{
		{name: "embedded Latin word", text: "私はPythonでADKを使っています", query: "Python", want: 1},
		{name: "embedded Latin word lowercase query", text: "私はPythonでADKを使っています", query: "adk", want: 1},
		{name: "embedded underscore word", text: "私はmy_var_nameとcafé_1を使う", query: "my_var_name", want: 1},
		{name: "embedded accented word", text: "私はmy_var_nameとcafé_1を使う", query: "café_1", want: 1},
		{name: "query is split", text: "Python", query: "私はPython", want: 1},
		{name: "ordinal indicators are not Latin", text: "私はªPythonºを使う", query: "Python", want: 1},
		{name: "NFD event NFC query", text: "私はCafe\u0301でADKを使っています", query: "Café", want: 1},
		{name: "NFD event NFC lowercase query", text: "私はCafe\u0301でADKを使っています", query: "café", want: 1},
		{name: "NFD event other word", text: "私はCafe\u0301でADKを使っています", query: "Ruby", want: 0},
		{name: "NFC event NFD query", text: "Meet at the Café", query: "Cafe\u0301", want: 1},
		{name: "NFD Japanese event", text: norm.NFD.String("プログラミングを学ぶ"), query: "プログラミング", want: 1},
		{
			name:  "NFD Korean event",
			text:  "\u110c\u1166 \u110b\u1175\u1105\u1173\u11b7\u110b\u1173\u11ab \u1106\u1175\u11ab\u1109\u116e\u110b\u1175\u11b8\u1102\u1175\u1103\u1161",
			query: "민수입니다",
			want:  1,
		},
		{name: "Devanagari prefix", text: "\u0939\u093f\u0928\u094d\u0926\u0940", query: "\u0939", want: 1},
		{name: "uncomposed combining mark stays in the word", text: "q\u0301", query: "q", want: 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			svc := memory.InMemoryService()
			addEvents(t, svc, "s1", memoryTextEvent("event", tt.text))

			if got := search(t, svc, tt.query); len(got.Memories) != tt.want {
				t.Errorf("SearchMemory() returned %d entries, want %d", len(got.Memories), tt.want)
			}
		})
	}
}

func Test_inMemoryService_SearchMemory_MixedScriptQuery(t *testing.T) {
	for _, tt := range []struct {
		name  string
		text  string
		query string
		want  int
	}{
		// From test_search_memory_non_latin in adk-python's
		// tests/unittests/memory/test_in_memory_memory_service.py.
		{name: "Latin word in Japanese query", text: "I write my backend in Python.", query: "Pythonについて教えて", want: 1},
		{name: "Latin word in Chinese query", text: "I write my backend in Python.", query: "我用Python写代码", want: 1},
		{name: "dotted capital I word in query", text: "I visited İstanbul last year.", query: "İstanbul旅行", want: 1},
		{name: "other Latin word in query", text: "I write my backend in Python.", query: "Javaについて教えて", want: 0},
		{name: "partial Latin word in query", text: "I write my backend in Python.", query: "thonについて教えて", want: 0},
		{name: "run split from query word matches whole words only", text: "私と犬", query: "Pythonと", want: 0},
		{name: "dotted capital I leaves no i in query", text: "I like cats.", query: "İstanbul旅行", want: 0},
		// Stored text with İ.
		{name: "dotted capital I leaves no partial word in event", text: "We flew to İstanbul.", query: "stanbul", want: 0},
		{name: "dotted capital I leaves no i in event", text: "We flew to İstanbul.", query: "i", want: 0},
		// From adk-python 50d22fcc5: combining marks are part of a word.
		{name: "Thai vowel and tone marks", text: "ข้าวผัดอร่อยมาก", query: "ข้าว", want: 1},
		{name: "Thai word sharing only bare letters", text: "ข่าว", query: "ข้าว", want: 0},
		{name: "other Thai text", text: "ขอบคุณครับ", query: "ข้าว", want: 0},
		{name: "Devanagari vowel signs", text: "मुझे हिंदी पसंद है", query: "हिंदी", want: 1},
		{name: "other Devanagari text", text: "मैं हैदराबाद में रहता हूँ", query: "हिंदी", want: 0},
		{name: "variation selector is not a word", text: "I love cats \u2764\uFE0F", query: "Dogs \u2764\uFE0F", want: 0},
		{name: "leading variation selector before a word", text: "\u26A0\uFE0FWarning: disk full", query: "\u2764\uFE0Fcats", want: 0},
		{name: "Bengali vowel signs", text: "আমি ভাত খাই", query: "ভাত", want: 1},
		{name: "other Bengali text", text: "ভালো আছি", query: "ভাত", want: 0},
		{name: "Tamil vowel signs and virama", text: "தமிழ் எனக்கு பிடிக்கும்", query: "தமிழ்", want: 1},
		{name: "other Tamil text", text: "நான் சாதம் சாப்பிடுகிறேன்", query: "தமிழ்", want: 0},
		{name: "Latin word in Thai text", text: "ฉันใช้Pythonเขียนโปรแกรม", query: "Python", want: 1},
		{name: "Thai word after a Latin word", text: "ฉันใช้Pythonเขียนโปรแกรม", query: "เขียน", want: 1},
		{name: "other Thai word with a Latin word", text: "ฉันใช้Pythonเขียนโปรแกรม", query: "ข้าว", want: 0},
		{name: "keycap emoji", text: "Room 1\uFE0F\u20E3 is free", query: "1\uFE0F\u20E3", want: 1},
		{name: "digit is not a keycap emoji", text: "Room 1 is free", query: "1\uFE0F\u20E3", want: 0},
		{name: "other digit is not a keycap emoji", text: "Room 2 is busy", query: "1\uFE0F\u20E3", want: 0},
		{name: "enclosing mark stays in the word", text: "Room 1\u20E3", query: "1", want: 0},
		{name: "Latin word with uncomposed marks", text: "ọ̀rọ̀ Yorùbá", query: "ọ̀rọ̀", want: 1},
		{name: "other Latin word with marks", text: "ọmọ Yorùbá", query: "ọ̀rọ̀", want: 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			svc := memory.InMemoryService()
			addEvents(t, svc, "s1", memoryTextEvent("event", tt.text))

			if got := search(t, svc, tt.query); len(got.Memories) != tt.want {
				t.Errorf("SearchMemory() returned %d entries, want %d", len(got.Memories), tt.want)
			}
		})
	}
}

func Test_inMemoryService_SearchMemory_FullUnicodeLowercasing(t *testing.T) {
	for _, tt := range []struct {
		name  string
		text  string
		query string
		want  int
	}{
		{name: "final sigma", text: "οδος", query: "ΟΔΟΣ", want: 1},
		{name: "final sigma in event text matched as substring", text: "私はΟΔΟΣ", query: "οδος", want: 1},
		{name: "dotted capital I", text: "İstanbul", query: "istanbul", want: 0},
		{name: "dotted capital I stays in its run in CJK text", text: "私はİstanbulに", query: "İstanbul", want: 1},
		{name: "dotted capital I leaves no partial word in CJK text", text: "私はİstanbulに", query: "stanbul", want: 0},
		{name: "Kelvin sign lowercases to ASCII", text: "kiwi", query: "\u212a", want: 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			svc := memory.InMemoryService()
			addEvents(t, svc, "s1", memoryTextEvent("event", tt.text))

			if got := search(t, svc, tt.query); len(got.Memories) != tt.want {
				t.Errorf("SearchMemory() returned %d entries, want %d", len(got.Memories), tt.want)
			}
		})
	}
}
