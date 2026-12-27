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

package googlellm

import "testing"

func TestIsGemini25OrLower(t *testing.T) {
	testCases := []struct {
		model string
		want  bool
	}{
		{"gemini-1.5-pro", true},
		{"gemini-2.0-flash", true},
		{"gemini-2.5-flash-lite", true},
		{"gemini-2.0-flash-exp", true},
		{"gemini-1.0-pro", true},
		{"projects/p/locations/l/models/gemini-2.0-flash", true},
		{"models/gemini-1.5-pro", true},
		{"not-a-gemini-model", false},
		{"gemini-2", true},
		{"gemini-3.0", false},
		{"gemini-3-pro", false},
	}

	for _, tc := range testCases {
		got := IsGemini25OrLower(tc.model)
		if got != tc.want {
			t.Errorf("IsGemini25OrLower(%q) = %v, want %v", tc.model, got, tc.want)
		}
	}
}

func TestIsGemini1(t *testing.T) {
	testCases := []struct {
		model string
		want  bool
	}{
		{"gemini-1", true},
		{"gemini-1.5", true},
		{"gemini-1.5-flash", true},
		{"gemini-1.5-pro", true},
		{"gemini-10", false},
		{"gemini-10-flash", false},
		{"gemini-2.0-flash", false},
		{"gemini-2.5-flash-lite", false},
		{"gemini-2.0-flash-exp", false},
		{"gemini-1.0-pro", true},
		{"projects/p/locations/l/models/gemini-2.0-flash", false},
		{"projects/p/locations/l/models/gemini-1.0-flash", true},
		{"projects/p/locations/l/models/gemini-10-flash", false},
		{"models/gemini-1.5-pro", true},
		{"not-a-gemini-model", false},
		{"gemini-2", false},
		{"gemini-3.0", false},
		{"gemini-3-pro", false},
	}

	for _, tc := range testCases {
		got := IsGemini1Model(tc.model)
		if got != tc.want {
			t.Errorf("IsGemini1Model(%q) = %v, want %v", tc.model, got, tc.want)
		}
	}
}

func TestIsGeminiModel(t *testing.T) {
	testCases := []struct {
		model string
		want  bool
	}{
		{"gemini-1.5-pro", true},
		{"models/gemini-2.0-flash", true},
		{"claud-3.5-sonnet", false},
	}

	for _, tc := range testCases {
		got := IsGeminiModel(tc.model)
		if got != tc.want {
			t.Errorf("IsGeminiModel(%q) = %v, want %v", tc.model, got, tc.want)
		}
	}
}

// TestGeminiVersionChecks checks that a Gemini name with no version number
// counts as newer than every numbered version, except for the names that
// predate Gemini 3.
func TestGeminiVersionChecks(t *testing.T) {
	testCases := []struct {
		model           string
		gemini2Plus     bool // IsGemini2OrAbove
		gemini25Lower   bool // IsGemini25OrLower
		gemini3PlusLive bool // IsGemini3OrNewerLive
		liveTranslate   bool // isGeminiLiveTranslate
		gemini4PlusLive bool // IsGemini4OrNewerLive
	}{
		// Numbered.
		{"gemini-1.5-pro", false, true, false, false, false},
		{"gemini-2.0-flash", true, true, false, false, false},
		{"gemini-2.5-flash-native-audio-latest", true, true, false, false, false},
		{"gemini-3-pro-preview", true, false, false, false, false},
		{"gemini-3.1-flash-live-preview", true, false, true, false, false},
		{"gemini-3.5-live-translate-preview", true, false, false, true, false},
		{"gemini-3-live", true, false, true, false, false},
		{"gemini-4-live", true, false, true, false, true},
		{"models/gemini-4.5-flash-live-preview", true, false, true, false, true},
		{"gemini-10-live", true, false, true, false, true},
		{"gemini-4-live-translate-preview", true, false, false, true, false},
		{"gemini-4-pro", true, false, false, false, false},
		// No version number.
		{"gemini-flash-latest", true, false, false, false, false},
		{"gemini-pro-latest", true, false, false, false, false},
		{"gemini-flash-lite-latest", true, false, false, false, false},
		{"gemini-early-exp", true, false, false, false, false},
		{"gemini-flash-early-exp", true, false, false, false, false},
		{"gemini-exp-latest", true, false, false, false, false},
		{"gemini-flash-live-latest", true, false, true, false, true},
		{"gemini-live-translate-latest", true, false, false, true, false},
		{"gemini-flash-live-translate-latest", true, false, false, true, false},
		// No version number, behind a path or provider prefix.
		{"models/gemini-flash-latest", true, false, false, false, false},
		{"projects/p/locations/global/publishers/google/models/gemini-pro-latest", true, false, false, false, false},
		{"gemini/gemini-flash-latest", true, false, false, false, false},
		{"models/gemini-flash-live-latest", true, false, true, false, true},
		{"models/gemini-live-translate-latest", true, false, false, true, false},
		// No version number, but older than Gemini 3.
		{"gemini-pro", false, true, false, false, false},
		{"gemini-pro-vision", false, true, false, false, false},
		{"gemini-ultra", false, true, false, false, false},
		{"gemini-ultra-vision", false, true, false, false, false},
		{"gemini-exp-1206", false, true, false, false, false},
		{"gemini-live-2.5-flash-native-audio", false, true, false, false, false},
		{"gemini-robotics-er-1.5-preview", false, true, false, false, false},
		{"models/gemini-pro", false, true, false, false, false},
		{"projects/p/locations/us-central1/publishers/google/models/gemini-live-2.5-flash-native-audio", false, true, false, false, false},
		// Not a Gemini name.
		{"gemini-", false, false, false, false, false},
		{"my-gemini-flash-latest", false, false, false, false, false},
		{"my-gemini-pro", false, false, false, false, false},
		{"my-gemini-live-translate-latest", false, false, false, false, false},
		{"gemma-3-27b-it", false, false, false, false, false},
		{"claude-sonnet-4-5", false, false, false, false, false},
		{"", false, false, false, false, false},
	}

	for _, tc := range testCases {
		if got := IsGemini2OrAbove(tc.model); got != tc.gemini2Plus {
			t.Errorf("IsGemini2OrAbove(%q) = %v, want %v", tc.model, got, tc.gemini2Plus)
		}
		if got := IsGemini25OrLower(tc.model); got != tc.gemini25Lower {
			t.Errorf("IsGemini25OrLower(%q) = %v, want %v", tc.model, got, tc.gemini25Lower)
		}
		if got := IsGemini3OrNewerLive(tc.model); got != tc.gemini3PlusLive {
			t.Errorf("IsGemini3OrNewerLive(%q) = %v, want %v", tc.model, got, tc.gemini3PlusLive)
		}
		if got := isGeminiLiveTranslate(tc.model); got != tc.liveTranslate {
			t.Errorf("isGeminiLiveTranslate(%q) = %v, want %v", tc.model, got, tc.liveTranslate)
		}
		if got := IsGemini4OrNewerLive(tc.model); got != tc.gemini4PlusLive {
			t.Errorf("IsGemini4OrNewerLive(%q) = %v, want %v", tc.model, got, tc.gemini4PlusLive)
		}
	}
}

func TestIsGemini3OrNewerLive(t *testing.T) {
	testCases := []struct {
		model string
		want  bool
	}{
		{"gemini-3.1-flash-live-preview", true},
		{"gemini-3.8-live", true},
		{"models/gemini-3.8-live", true},
		{"projects/p/locations/l/models/gemini-3.1-flash-live-preview", true},
		{"gemini-3.5-flash-live-preview", true},
		{"models/gemini-3.5-live-translate-preview", false},
		{"gemini-3.5-live-translate", false},
		{"gemini-3.1-pro-preview", false},
		{"gemini-2.0-flash-live-001", false},
	}

	for _, tc := range testCases {
		got := IsGemini3OrNewerLive(tc.model)
		if got != tc.want {
			t.Errorf("IsGemini3OrNewerLive(%q) = %v, want %v", tc.model, got, tc.want)
		}
	}
}
