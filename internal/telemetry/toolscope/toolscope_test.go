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

package toolscope

import (
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestMaybeHallucinated(t *testing.T) {
	u := Unconfirmed("ghost")
	if u.Raw() != "ghost" || u.Bounded() != HallucinatedPlaceholder || u.Confirmed() {
		t.Errorf("Unconfirmed(ghost) = (raw=%q, bounded=%q, confirmed=%t)", u.Raw(), u.Bounded(), u.Confirmed())
	}
	c := Confirmed("weather-report")
	if c.Raw() != "weather-report" || c.Bounded() != "weather-report" || !c.Confirmed() {
		t.Errorf("Confirmed(weather-report) = (raw=%q, bounded=%q, confirmed=%t)", c.Raw(), c.Bounded(), c.Confirmed())
	}
}

func TestNilScope(t *testing.T) {
	var s *Scope
	s.TrackSkillLoad("weather-report")
	s.ConfirmSkillLoad("weather-report", "desc")
	s.TrackSkillResourceLoad("weather-report", "references/units.md")
	s.ConfirmSkillResourceLoad()

	if diff := cmp.Diff(Skill{}, s.Skill(), cmp.AllowUnexported(MaybeHallucinated{})); diff != "" {
		t.Errorf("Skill() mismatch (-want +got):\n%s", diff)
	}
}

func TestContextRoundTripAndShadowing(t *testing.T) {
	if got := FromContext(t.Context()); got != nil {
		t.Fatalf("FromContext(plain) = %v, want nil", got)
	}
	s := New()
	ctx := NewContext(t.Context(), s)
	if got := FromContext(ctx); got != s {
		t.Fatalf("FromContext(ctx) = %p, want %p", got, s)
	}
	cleared := NewContext(ctx, nil)
	if got := FromContext(cleared); got != nil {
		t.Fatalf("FromContext(cleared) = %v, want nil", got)
	}
}

func TestSkillLoadTracking(t *testing.T) {
	opts := cmp.AllowUnexported(MaybeHallucinated{})
	s := New()
	if got := s.Skill(); got.Kind != SkillKindNone {
		t.Fatalf("initial Skill().Kind = %v, want SkillKindNone", got.Kind)
	}

	// ConfirmSkillLoad before TrackSkillLoad is a no-op.
	s.ConfirmSkillLoad("ignored", "ignored")
	if diff := cmp.Diff(Skill{}, s.Skill(), opts); diff != "" {
		t.Errorf("untracked ConfirmSkillLoad mutated scope (-want +got):\n%s", diff)
	}

	s.TrackSkillLoad("alias")
	if diff := cmp.Diff(Skill{Kind: SkillKindLoad, Name: Unconfirmed("alias")}, s.Skill(), opts); diff != "" {
		t.Errorf("after TrackSkillLoad mismatch (-want +got):\n%s", diff)
	}

	// Empty canonical name keeps the initially tracked name and marks confirmed.
	s.ConfirmSkillLoad("", "Formats weather.")
	want := Skill{
		Kind:        SkillKindLoad,
		Name:        Confirmed("alias"),
		Description: "Formats weather.",
	}
	if diff := cmp.Diff(want, s.Skill(), opts); diff != "" {
		t.Errorf("after ConfirmSkillLoad(empty name) mismatch (-want +got):\n%s", diff)
	}

	// Non-empty canonical name updates Name.
	s.ConfirmSkillLoad("canonical", "Updated.")
	want = Skill{
		Kind:        SkillKindLoad,
		Name:        Confirmed("canonical"),
		Description: "Updated.",
	}
	if diff := cmp.Diff(want, s.Skill(), opts); diff != "" {
		t.Errorf("after ConfirmSkillLoad(canonical) mismatch (-want +got):\n%s", diff)
	}
}

func TestSkillResourceLoadTracking(t *testing.T) {
	opts := cmp.AllowUnexported(MaybeHallucinated{})
	s := New()

	// ConfirmSkillResourceLoad before TrackSkillResourceLoad is a no-op.
	s.ConfirmSkillResourceLoad()
	if diff := cmp.Diff(Skill{}, s.Skill(), opts); diff != "" {
		t.Errorf("untracked ConfirmSkillResourceLoad mutated scope (-want +got):\n%s", diff)
	}

	s.TrackSkillResourceLoad("weather-report", "references/units.md")
	// ConfirmSkillLoad does not mutate a SkillKindResourceLoad.
	s.ConfirmSkillLoad("wrong", "wrong")
	want := Skill{
		Kind:         SkillKindResourceLoad,
		Name:         Unconfirmed("weather-report"),
		ResourcePath: Unconfirmed("references/units.md"),
	}
	if diff := cmp.Diff(want, s.Skill(), opts); diff != "" {
		t.Errorf("after TrackSkillResourceLoad mismatch (-want +got):\n%s", diff)
	}

	s.ConfirmSkillResourceLoad()
	want.Name = Confirmed("weather-report")
	want.ResourcePath = Confirmed("references/units.md")
	if diff := cmp.Diff(want, s.Skill(), opts); diff != "" {
		t.Errorf("after ConfirmSkillResourceLoad mismatch (-want +got):\n%s", diff)
	}

	// ConfirmSkillResourceLoad does not mutate a SkillKindLoad.
	s.TrackSkillLoad("alias")
	s.ConfirmSkillResourceLoad()
	if s.Skill().Name.Confirmed() {
		t.Errorf("ConfirmSkillResourceLoad confirmed a SkillKindLoad")
	}
}

func TestConcurrentAccess(t *testing.T) {
	s := New()
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			s.TrackSkillLoad("weather-report")
			s.ConfirmSkillLoad("weather-report", "desc")
			_ = s.Skill()
		})
	}
	wg.Wait()
	if got := s.Skill(); got.Kind != SkillKindLoad || got.Name.Raw() != "weather-report" {
		t.Errorf("unexpected final skill state: %+v", got)
	}
}
