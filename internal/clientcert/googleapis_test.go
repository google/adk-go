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

package clientcert

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"google.golang.org/adk/v2/internal/clientcert/clientcerttest"
)

func TestGoogleAPIsURLPredicatesAndRewriting(t *testing.T) {
	isGoogleCases := []struct {
		raw  string
		want bool
	}{
		{"https://BigQuery.GoogleAPIs.com/v1", true},
		{"HTTPS://aiplatform.googleapis.com/v1", true},
		{`https://bigquery.googleapis.com/v1?q=a\b`, true},
		{"https://aiplatform.mtls.googleapis.com/v1", true},
		{"https://aiplatform.us-central1.rep.googleapis.com/v1", true},
		{"https://aiplatform.us.rep.googleapis.com/v1", true},
		{"https://aiplatform.eu.rep.googleapis.com/v1", true},
		{"https://googleapis.com/v1", false},
		{"https://user@bigquery.googleapis.com/v1", false},
		{"https://googleapis.com@evil.com/v1", false},
		{`https://evil.com\.googleapis.com/v1`, false},
		{`https://evil.com\@bigquery.googleapis.com/v1`, false},
		{"https://aiplatform.googleapis.com./v1", false},
		{"http://aiplatform.googleapis.com/v1", false},
		{"https://notgoogleapis.com/v1", false},
		{"https://googleapis.com.evil.com/v1", false},
		{"", false},
	}
	for _, tc := range isGoogleCases {
		if got := IsGoogleAPIsURL(tc.raw); got != tc.want {
			t.Errorf("IsGoogleAPIsURL(%q) = %v, want %v", tc.raw, got, tc.want)
		}
	}

	nonMTLSCases := []struct {
		raw  string
		want bool
	}{
		{"https://aiplatform.googleapis.com/v1", true},
		{"https://aiplatform.us-central1.rep.googleapis.com/v1", true},
		{"https://aiplatform.mtls.googleapis.com/v1", false},
		{"https://aiplatform.us.rep.googleapis.com/v1", false},
		{"https://aiplatform.eu.rep.googleapis.com/v1", false},
	}
	for _, tc := range nonMTLSCases {
		if got := IsNonMTLSGoogleAPIsEndpoint(tc.raw); got != tc.want {
			t.Errorf("IsNonMTLSGoogleAPIsEndpoint(%q) = %v, want %v", tc.raw, got, tc.want)
		}
	}

	allCases := []struct {
		name string
		urls []string
		want bool
	}{
		{"nil", nil, false},
		{"empty", []string{}, false},
		{"all_google", []string{"https://a.googleapis.com/v1", "https://b.mtls.googleapis.com/v2"}, true},
		{"mixed", []string{"https://a.googleapis.com/v1", "https://example.com/v2"}, false},
	}
	for _, tc := range allCases {
		if got := AllGoogleAPIsURLs(tc.urls); got != tc.want {
			t.Errorf("AllGoogleAPIsURLs(%s) = %v, want %v", tc.name, got, tc.want)
		}
	}

	modeCases := []struct {
		val  string
		want EndpointMode
	}{
		{clientcerttest.Unset, EndpointAuto},
		{"AUTO", EndpointAuto},
		{"Always", EndpointAlways},
		{"NEVER", EndpointNever},
		{"invalid_value", EndpointAuto},
	}
	for _, tc := range modeCases {
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", tc.val)
		if got := EffectiveEndpointMode(); got != tc.want {
			t.Errorf("EffectiveEndpointMode(env=%q) = %q, want %q", tc.val, got, tc.want)
		}
	}

	const sampleURL = "https://BigQuery.GoogleAPIs.com:8443/v1/items?x=1#top"
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "invalid_value")
	if got, want := EffectiveGoogleAPIsEndpoint(sampleURL), "https://bigquery.mtls.googleapis.com:8443/v1/items?x=1#top"; got != want {
		t.Errorf("EffectiveGoogleAPIsEndpoint(invalid_value) = %q, want %q", got, want)
	}
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "NEVER")
	if got := EffectiveGoogleAPIsEndpoint(sampleURL); got != sampleURL {
		t.Errorf("EffectiveGoogleAPIsEndpoint(NEVER) = %q, want %q", got, sampleURL)
	}
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
	if got, want := EffectiveGoogleAPIsEndpoint("https://aiplatform.googleapis.com:443/v1"), "https://aiplatform.mtls.googleapis.com:443/v1"; got != want {
		t.Errorf("EffectiveGoogleAPIsEndpoint(:443) = %q, want %q", got, want)
	}
	for _, unchanged := range []string{
		"https://aiplatform.mtls.googleapis.com/v1",
		"https://aiplatform.us.rep.googleapis.com/v1",
		"https://aiplatform.eu.rep.googleapis.com/v1",
	} {
		if got := EffectiveGoogleAPIsEndpoint(unchanged); got != unchanged {
			t.Errorf("EffectiveGoogleAPIsEndpoint(%q) = %q, want unchanged", unchanged, got)
		}
	}

	plainCases := []struct {
		raw  string
		want string
	}{
		{"https://iam.mtls.googleapis.com:443/v1/token?foo=bar#sec", "https://iam.googleapis.com:443/v1/token?foo=bar#sec"},
		{"https://aiplatform.us-central1.rep.mtls.googleapis.com/v1", "https://aiplatform.us-central1.rep.googleapis.com/v1"},
		{"https://bigquery.googleapis.com/mcp", "https://bigquery.googleapis.com/mcp"},
		{"https://example.com/mcp", "https://example.com/mcp"},
	}
	for _, tc := range plainCases {
		if got := PlainGoogleAPIsURL(tc.raw); got != tc.want {
			t.Errorf("PlainGoogleAPIsURL(%q) = %q, want %q", tc.raw, got, tc.want)
		}
	}
}

func TestGetAPIEndpointAndActivationRules(t *testing.T) {
	fake := newFakeAuthLibrary(t)
	fake.gateOff = true

	emptyHome := t.TempDir()
	defaultPath := setHome(t, emptyHome)

	clearEnv := func() {
		clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", clientcerttest.Unset)
		clientcerttest.Setenv(t, "CLOUDSDK_CONTEXT_AWARE_USE_CLIENT_CERTIFICATE", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", clientcerttest.Unset)
		clientcerttest.Setenv(t, "GOOGLE_CLOUD_UNIVERSE_DOMAIN", clientcerttest.Unset)
	}

	workloadCfg, _ := clientcerttest.Workload(t)
	emptyCfg := filepath.Join(t.TempDir(), "empty.json")
	clientcerttest.WriteFile(t, emptyCfg, []byte(`{}`))
	malformedCfg := filepath.Join(t.TempDir(), "malformed.json")
	clientcerttest.WriteFile(t, malformedCfg, []byte(`{`))
	missingPathsCfg := clientcerttest.BrokenWorkload(t)

	// UseClientCertEffective cases.
	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "tRuE")
	if !UseClientCertEffective() {
		t.Errorf("UseClientCertEffective(tRuE) = false, want true")
	}

	clearEnv()
	clientcerttest.Setenv(t, "CLOUDSDK_CONTEXT_AWARE_USE_CLIENT_CERTIFICATE", "TRUE")
	if !UseClientCertEffective() {
		t.Errorf("UseClientCertEffective(gcloud TRUE) = false, want true")
	}

	clearEnv()
	if err := os.MkdirAll(filepath.Dir(defaultPath), 0o700); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(workloadCfg)
	if err != nil {
		t.Fatal(err)
	}
	clientcerttest.WriteFile(t, defaultPath, data)
	if !UseClientCertEffective() {
		t.Errorf("UseClientCertEffective(gcloud default workload) = false, want true")
	}

	clientcerttest.Setenv(t, "GOOGLE_CLOUD_UNIVERSE_DOMAIN", "example.com")
	if UseClientCertEffective() {
		t.Errorf("UseClientCertEffective(non-googleapis universe) = true, want false")
	}
	if err := os.Remove(defaultPath); err != nil {
		t.Fatal(err)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", emptyCfg)
	if UseClientCertEffective() {
		t.Errorf("UseClientCertEffective(empty config) = true, want false")
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", malformedCfg)
	if UseClientCertEffective() {
		t.Errorf("UseClientCertEffective(malformed JSON) = true, want false")
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", missingPathsCfg)
	if UseClientCertEffective() {
		t.Errorf("UseClientCertEffective(empty workload section) = true, want false")
	}

	// HasDefaultClientCertSource cases.
	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", workloadCfg)
	if !HasDefaultClientCertSource() {
		t.Errorf("HasDefaultClientCertSource(disabled + valid workload) = false, want true")
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", emptyCfg)
	if HasDefaultClientCertSource() {
		t.Errorf("HasDefaultClientCertSource(true + empty config) = true, want false")
	}

	clearEnv()
	if HasDefaultClientCertSource() {
		t.Errorf("HasDefaultClientCertSource(no config, no auth library source) = true, want false")
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", malformedCfg)
	if HasDefaultClientCertSource() {
		t.Errorf("HasDefaultClientCertSource(malformed JSON) = true, want false")
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", missingPathsCfg)
	if HasDefaultClientCertSource() {
		t.Errorf("HasDefaultClientCertSource(empty workload) = true, want false")
	}

	// GetAPIEndpoint cases.
	const (
		defaultTmpl = "service.{location}.rep.googleapis.com"
		mtlsTmpl    = "service.{location}.rep.mtls.googleapis.com"
		defaultURL  = "https://service.{location}.rep.googleapis.com/v1"
		mtlsURL     = "https://service.{location}.rep.mtls.googleapis.com/v1"
	)

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "always")
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.mtls.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(always, no cert) = %q, want %q", got, want)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "never")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", workloadCfg)
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(never, valid cert) = %q, want %q", got, want)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "auto")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", workloadCfg)
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.mtls.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(auto, valid cert) = %q, want %q", got, want)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "auto")
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", emptyCfg)
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(auto, true, no cert) = %q, want %q", got, want)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "auto")
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", malformedCfg)
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(auto, true, malformed JSON) = %q, want %q", got, want)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "auto")
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", missingPathsCfg)
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(auto, true, empty workload) = %q, want %q", got, want)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "invalid_value")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", workloadCfg)
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.mtls.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(invalid_value, valid cert) = %q, want %q", got, want)
	}

	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "always")
	for _, tc := range []struct {
		loc, defT, mtlsT, want string
	}{
		{"us", defaultTmpl, mtlsTmpl, "service.us.rep.googleapis.com"},
		{"eu", defaultTmpl, mtlsTmpl, "service.eu.rep.googleapis.com"},
		{"us", defaultURL, mtlsURL, "https://service.us.rep.googleapis.com/v1"},
		{"eu", defaultURL, mtlsURL, "https://service.eu.rep.googleapis.com/v1"},
	} {
		if got := GetAPIEndpoint(tc.loc, tc.defT, tc.mtlsT); got != tc.want {
			t.Errorf("GetAPIEndpoint(%q, %q) under always = %q, want %q", tc.loc, tc.defT, got, tc.want)
		}
	}

	// An auth library lookup error does not count as a usable client-cert source.
	clearEnv()
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "auto")
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	prevAuthLib := authLibrary
	authLibrary = func(source) (source, error) {
		return nil, errors.New("auth library failed")
	}
	if HasDefaultClientCertSource() {
		t.Errorf("HasDefaultClientCertSource(auth library error) = true, want false")
	}
	if got, want := GetAPIEndpoint("us-central1", defaultTmpl, mtlsTmpl), "service.us-central1.rep.googleapis.com"; got != want {
		t.Errorf("GetAPIEndpoint(auto, true, auth library error) = %q, want %q", got, want)
	}
	authLibrary = prevAuthLib
}

func TestGoogleAPIsURLGuardsRejectEmptyPrefixBareMTLSAndHTTP(t *testing.T) {
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)

	for _, u := range []string{
		"https://.googleapis.com/v1",
		"https://foo..googleapis.com/v1",
		"https://mtls.googleapis.com/v1",
	} {
		if IsGoogleAPIsURL(u) {
			t.Errorf("IsGoogleAPIsURL(%q) = true, want false", u)
		}
	}

	for _, u := range []string{
		"http://aiplatform.googleapis.com/v1",
		"https://.googleapis.com/v1",
		"https://foo..googleapis.com/v1",
		"https://mtls.googleapis.com/v1",
	} {
		if IsNonMTLSGoogleAPIsEndpoint(u) {
			t.Errorf("IsNonMTLSGoogleAPIsEndpoint(%q) = true, want false", u)
		}
	}

	for _, u := range []string{
		"http://aiplatform.googleapis.com/v1",
		"https://mtls.googleapis.com/v1",
		"https://.googleapis.com/v1",
	} {
		if got := EffectiveGoogleAPIsEndpoint(u); got != u {
			t.Errorf("EffectiveGoogleAPIsEndpoint(%q) = %q, want unchanged", u, got)
		}
	}

	for _, u := range []string{
		"http://aiplatform.mtls.googleapis.com/v1",
		"https://.mtls.googleapis.com/v1",
		"https://mtls.googleapis.com/v1",
	} {
		if got := PlainGoogleAPIsURL(u); got != u {
			t.Errorf("PlainGoogleAPIsURL(%q) = %q, want unchanged", u, got)
		}
	}
}
