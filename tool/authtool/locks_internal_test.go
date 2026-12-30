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

package authtool

import (
	"context"
	"testing"
)

// A call whose context ends while it waits for a held lock gives up its
// place, so once the holder unlocks no entry stays behind for that key.
func TestLockCredential_CancelledWaitLeavesNoEntry(t *testing.T) {
	k := credentialLockKey{appName: "app-1", userID: "user-1", credentialKey: "k1"}
	unlock, err := lockCredential(t.Context(), k)
	if err != nil {
		t.Fatalf("lockCredential() error = %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := lockCredential(ctx, k); err == nil {
		t.Fatal("lockCredential() with a canceled context and a held lock succeeded, want an error")
	}
	unlock()

	credentialLocksMu.Lock()
	_, left := credentialLocks[k]
	credentialLocksMu.Unlock()
	if left {
		t.Errorf("credentialLocks holds an entry for %v after the canceled wait and the unlock", k)
	}
}
