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

package openapitoolset

import (
	"fmt"
	"strings"
)

// cookiePair is one cookie of a call. fromCredential marks the tool's own credential cookie,
// whose value is sent as given.
type cookiePair struct {
	name, value    string
	fromCredential bool
}

// isCredentialCookie reports whether p is the parameter credentialToParam builds for an
// apiKey credential sent in a cookie.
func isCredentialCookie(p apiParam) bool {
	return p.location == "cookie" && strings.HasPrefix(p.pyName, authPrefix)
}

// cookieHeader returns the Cookie header value for pairs, "name=value" joined with "; ", ""
// when there are none. A value that is not fromCredential and holds ';', a space, a control
// character (tab included) or a byte above 0x7e returns an *inputValidationError whose message
// is "Cookie parameter '<name>' must not contain ';', spaces, non-ASCII characters or control
// characters." and holds no value. Values are not otherwise quoted or escaped. Deterministic
// and safe for concurrent use.
//
// The refused bytes are those that would start another cookie, end the header line or cannot
// be sent in a header at all, so a value the model supplies cannot add a cookie or shadow the
// credential cookie. Space and tab are among them because a lenient cookie parser reads
// "pref=x admin=1" as two cookies.
func cookieHeader(pairs []cookiePair) (string, error) {
	parts := make([]string, 0, len(pairs))
	for _, p := range pairs {
		if !p.fromCredential && !validCookieValue(p.value) {
			return "", &inputValidationError{msg: fmt.Sprintf("Cookie parameter '%s' must not contain ';', spaces, non-ASCII characters or control characters.", p.name)}
		}
		parts = append(parts, p.name+"="+p.value)
	}
	return strings.Join(parts, "; "), nil
}

// validCookieValue reports whether v holds only the bytes 0x21 to 0x7e other than ';'.
func validCookieValue(v string) bool {
	for i := range len(v) {
		c := v[i]
		if c == ';' || c > 0x7e || c <= ' ' {
			return false
		}
	}
	return true
}
