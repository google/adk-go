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

// Package store implements the on-disk versioning protocol (.pending staging,
// .deleted removal, metadata.json, concurrent-delete retries, and pruning) for
// artifact/fileartifact.
package store

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"google.golang.org/adk/v2/artifact/fileartifact/internal/layout"
)

// Store persists versioned artifacts under a resolved filesystem tree.
//
// Store uses atomic filesystem operations (os.Root, .pending Mkdir+Rename,
// .deleted Rename, and retry loops) instead of an in-process mutex so multiple
// Store instances and separate OS processes can safely share the same root
// directory.
type Store struct {
	fs fsTree
}

// New resolves rootDir, creates it if missing, and returns a Store rooted there.
func New(rootDir string) (*Store, error) {
	tree, err := newTree(rootDir)
	if err != nil {
		return nil, err
	}
	return &Store{fs: tree}, nil
}

// Save claims the next version number, writes and syncs data and metadata into
// a staging directory, and atomically publishes it.
func (s *Store) Save(ctx context.Context, location layout.Location, data []byte, metadata Metadata) (int64, error) {
	// Check ctx first so an already-canceled Save does not touch or prune dirs.
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	var err error
	metadata.CustomMetadata, err = normalizeCustomMetadata(metadata.CustomMetadata)
	if err != nil {
		return 0, err
	}
	var res *reservation
	err = retryDenied(ctx, func() error {
		var err error
		res, err = s.claimVersion(ctx, location.VersionsPath())
		return err
	})
	if err != nil {
		// Cleanup must run even if ctx was canceled mid-Save so no empty dirs leak.
		s.fs.pruneEmpty(context.WithoutCancel(ctx), location.ScopePath, location.ScopeRelativeSegments())
		return 0, saveError(err)
	}
	metadata.Version = res.version
	metadata.CanonicalURI = s.fs.fileURI(location.PayloadPath(res.version))
	if err := res.publish(ctx, location.PayloadName(), data, metadata); err != nil {
		if abortErr := res.abort(); abortErr != nil {
			err = errors.Join(err, abortErr)
		}
		// Cleanup must run even if ctx was canceled mid-Save so no empty dirs leak.
		s.fs.pruneEmpty(context.WithoutCancel(ctx), location.ScopePath, location.ScopeRelativeSegments())
		return 0, saveError(err)
	}
	closeRoot(res.versionsDir)
	return res.version, nil
}

// Load reads the raw payload bytes and metadata of version (or latest when
// version is nil).
func (s *Store) Load(ctx context.Context, location layout.Location, version *int64) ([]byte, Metadata, error) {
	var (
		data     []byte
		metadata Metadata
	)
	err := s.readVersion(ctx, location, version, func(dir *os.Root, _ int64) error {
		var err error
		metadata, _, _, err = readMetadata(dir)
		if err != nil {
			return err
		}
		data, err = dir.ReadFile(location.PayloadName())
		if err != nil {
			return wrapError("read artifact payload", err)
		}
		return nil
	})
	if err != nil {
		return nil, Metadata{}, err
	}
	return data, metadata, nil
}

// VersionInfo reads metadata (falling back to the payload file's ModTime when
// createTime is missing, out of range, or metadata.json is corrupt) for
// version, or latest when version is nil. Unlike adk-python, which falls back
// to the current time when createTime is missing, ModTime stays stable across
// repeated calls and lets readLatestVersion detect a concurrent delete.
func (s *Store) VersionInfo(ctx context.Context, location layout.Location, version *int64) (StoredVersion, error) {
	var result StoredVersion
	err := s.readVersion(ctx, location, version, func(dir *os.Root, v int64) error {
		metadata, custom, corruptMetadata, err := readMetadata(dir)
		if err != nil {
			return err
		}
		createTime, ok := metadata.createTime()
		if !ok {
			// Returning fs.ErrNotExist when the payload is absent lets
			// readLatestVersion detect a concurrent delete and relist instead
			// of reporting a zero timestamp.
			info, err := dir.Stat(location.PayloadName())
			if err != nil {
				return wrapError("inspect artifact payload", err)
			}
			createTime = info.ModTime()
		}
		result = StoredVersion{
			Version: v,
			// Derived from the on-disk location, never from metadata.json.
			CanonicalURI:    s.fs.fileURI(location.PayloadPath(v)),
			Metadata:        metadata,
			CustomMetadata:  custom,
			CorruptMetadata: corruptMetadata,
			CreateTime:      createTime,
		}
		return nil
	})
	if err != nil {
		return StoredVersion{}, err
	}
	return result, nil
}

// Versions returns all published version numbers at location in ascending
// order, or an error wrapping [fs.ErrNotExist] when none exist.
func (s *Store) Versions(ctx context.Context, location layout.Location) ([]int64, error) {
	dir, err := s.fs.openDir(ctx, location.VersionsPath())
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, errNotFound
		}
		return nil, err
	}
	defer closeRoot(dir)
	versions, err := listVersions(dir)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, errNotFound
		}
		return nil, err
	}
	if len(versions) == 0 {
		return nil, errNotFound
	}
	return versions, nil
}

// Delete removes one published version (or all of them when version is nil)
// and prunes empty directories below the artifact's scope.
func (s *Store) Delete(ctx context.Context, location layout.Location, version *int64) error {
	dir, err := s.fs.openDir(ctx, location.VersionsPath())
	if err == nil {
		err = removeVersions(ctx, dir, version)
		closeRoot(dir)
	}
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	// Post-delete pruning is best-effort cleanup that runs even if ctx just expired.
	s.fs.pruneEmpty(context.WithoutCancel(ctx), location.ScopePath, location.ScopeRelativeSegments())
	return nil
}

// ListScope returns the external filenames of all artifacts with at least one
// published version under scope. A missing scope directory returns nil, nil.
// Unlike adk-python, which reads fileName from metadata.json (listing user
// artifacts saved without a session without the "user:" prefix), ADK Go
// derives names from the directory layout so user-scoped artifacts always
// carry "user:" and ListScope avoids reading untrusted metadata.json files.
func (s *Store) ListScope(ctx context.Context, scope layout.Scope) ([]string, error) {
	dir, err := s.fs.openDir(ctx, scope.Path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer closeRoot(dir)
	return walkScopeArtifacts(ctx, dir, scope)
}

// Metadata is the metadata.json schema shared with adk-python's
// FileArtifactVersion. FileName, Version, and CanonicalURI are write-only in
// ADK Go (required by adk-python when reading metadata.json; Go always derives
// them from the directory layout instead of trusting the file).
//
// CustomMetadata holds raw JSON object bytes so Save writes caller-validated
// JSON without a float64 round-trip; an empty CustomMetadata is written as
// "{}".
type Metadata struct {
	FileName       string          `json:"fileName"`
	MIMEType       string          `json:"mimeType,omitempty"` // Absent for text parts.
	DisplayName    string          `json:"displayName,omitempty"`
	Version        int64           `json:"version"`
	CanonicalURI   string          `json:"canonicalUri"`
	CustomMetadata json.RawMessage `json:"customMetadata"`
	CreateTime     *float64        `json:"createTime,omitempty"` // Unix seconds.
}

// StoredVersion carries the on-disk details read for GetArtifactVersion.
// CustomMetadata is decoded with [json.Decoder.UseNumber], so JSON numbers
// decode as [json.Number] without float64 precision loss.
type StoredVersion struct {
	Version         int64
	CanonicalURI    string
	Metadata        Metadata
	CustomMetadata  map[string]any
	CorruptMetadata bool
	CreateTime      time.Time
}

const (
	// Bounds retries when concurrent Delete/prune removes an empty parent dir
	// between mkdirAll and reserveVersion; in practice retry 1-2 succeeds.
	maxClaimAttempts = 100
	// Bounds concurrent-delete relists in readLatestVersion so sustained churn
	// or a synthetic-inode filesystem where sameDir misbehaves cannot spin.
	maxReadAttempts = 100
	pendingSuffix   = ".pending"
	deletedSuffix   = ".deleted"
	// Staging directories older than this are swept on Delete as leftovers from
	// crashed saves; 24 hours is well above any live local-filesystem Save.
	stalePendingTTL = 24 * time.Hour
)

func (m Metadata) createTime() (time.Time, bool) {
	if m.CreateTime == nil {
		return time.Time{}, false
	}
	us := math.Round(*m.CreateTime * 1e6)
	if math.IsNaN(us) || math.IsInf(us, 0) || us < float64(math.MinInt64) || us >= float64(math.MaxInt64) {
		return time.Time{}, false
	}
	return time.UnixMicro(int64(us)), true
}

type reservation struct {
	versionsDir *os.Root
	version     int64
	pendingDir  string
}

func normalizeCustomMetadata(raw json.RawMessage) (json.RawMessage, error) {
	if len(raw) == 0 {
		return json.RawMessage("{}"), nil
	}
	trimmed := bytes.TrimSpace(raw)
	if !utf8.Valid(raw) || len(trimmed) == 0 || trimmed[0] != '{' || !json.Valid(raw) {
		return nil, fmt.Errorf("%w: custom metadata must be a valid UTF-8 JSON object", fs.ErrInvalid)
	}
	return raw, nil
}

// publish writes and syncs data and metadata in pendingDir before renaming it
// to the published version number. versionsDir itself is intentionally not
// fsynced after Rename: we guarantee crash atomicity (no partial version is
// ever visible), trading post-return power-loss durability for latency.
func (r *reservation) publish(ctx context.Context, payloadName string, data []byte, metadata Metadata) error {
	rawMetadata, err := json.Marshal(metadata)
	if err != nil {
		return fmt.Errorf("encode artifact metadata: %w", err)
	}
	if err := r.stage(payloadName, data, rawMetadata); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := r.versionsDir.Rename(r.pendingDir, strconv.FormatInt(r.version, 10)); err != nil {
		return wrapError("publish artifact version", err)
	}
	return nil
}

func (r *reservation) stage(payloadName string, data, metadata []byte) error {
	staging, err := r.versionsDir.OpenRoot(r.pendingDir)
	if err != nil {
		return wrapError("open artifact staging directory", err)
	}
	// Closed before Rename (Windows may refuse to rename an open directory).
	defer closeRoot(staging)
	// writeFile uses O_EXCL, so writing metadata.json after the payload cannot
	// silently overwrite the payload (or a stray file) on case-insensitive
	// filesystems.
	if err := writeFile(staging, payloadName, data); err != nil {
		return fmt.Errorf("write artifact payload: %w", err)
	}
	if err := writeFile(staging, layout.MetadataFile, metadata); err != nil {
		return fmt.Errorf("write artifact metadata: %w", err)
	}
	if err := syncDir(staging); err != nil {
		return fmt.Errorf("sync artifact staging directory: %w", err)
	}
	return nil
}

func (r *reservation) abort() error {
	var err error
	if removeErr := r.versionsDir.RemoveAll(r.pendingDir); removeErr != nil {
		err = wrapError("remove artifact staging directory", removeErr)
	}
	closeRoot(r.versionsDir)
	return err
}

// claimVersion creates/opens the versions directory and reserves the next
// version, retrying if a concurrent Delete prunes the empty path before the
// staging directory exists.
func (s *Store) claimVersion(ctx context.Context, rel string) (*reservation, error) {
	var err error
	for range maxClaimAttempts {
		var dir *os.Root
		if dir, err = s.fs.mkdirAll(ctx, rel); err == nil {
			var (
				version int64
				pending string
			)
			if version, pending, err = reserveVersion(ctx, dir); err == nil {
				return &reservation{versionsDir: dir, version: version, pendingDir: pending}, nil
			}
			closeRoot(dir)
		}
		if !errors.Is(err, fs.ErrNotExist) {
			break
		}
	}
	return nil, err
}

func reserveVersion(ctx context.Context, dir *os.Root) (int64, string, error) {
	versions, err := listVersions(dir)
	if err != nil {
		return 0, "", err
	}
	var version int64
	if len(versions) > 0 {
		version = slices.Max(versions) + 1
	}
	// Signed int64 wraps negative past math.MaxInt64, ending the loop cleanly.
	for ; version >= 0; version++ {
		if err := ctx.Err(); err != nil {
			return 0, "", err
		}
		name := strconv.FormatInt(version, 10)
		pending := "." + name + pendingSuffix
		if err := dir.Mkdir(pending, dirMode); errors.Is(err, fs.ErrExist) {
			continue // Reserved by another save, or left by one that died.
		} else if err != nil {
			return 0, "", wrapError("reserve artifact version", err)
		}
		// Another save may have published this number since listVersions.
		_, err := dir.Lstat(name)
		if errors.Is(err, fs.ErrNotExist) {
			return version, pending, nil
		}
		if removeErr := dir.Remove(pending); removeErr != nil {
			return 0, "", wrapError("release artifact reservation", removeErr)
		}
		if err != nil {
			return 0, "", wrapError("check artifact version", err)
		}
	}
	return 0, "", errors.New("artifact version limit reached")
}

// readVersion calls read with the directory of version, or of the latest
// version when version is nil. It may call read more than once.
func (s *Store) readVersion(ctx context.Context, location layout.Location, version *int64, read func(dir *os.Root, version int64) error) error {
	if version != nil && *version < 0 {
		return errNotFound
	}
	return retryDenied(ctx, func() error {
		return s.tryReadVersion(ctx, location, version, read)
	})
}

func (s *Store) tryReadVersion(ctx context.Context, location layout.Location, version *int64, read func(dir *os.Root, version int64) error) error {
	versions, err := s.fs.openDir(ctx, location.VersionsPath())
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return errNotFound
		}
		return err
	}
	defer closeRoot(versions)

	if version != nil {
		dir, err := openSubdir(versions, strconv.FormatInt(*version, 10))
		if errors.Is(err, fs.ErrNotExist) {
			return errNotFound
		}
		if err != nil {
			return fmt.Errorf("open artifact version: %w", err)
		}
		defer closeRoot(dir)
		return read(dir, *version)
	}
	return readLatestVersion(ctx, versions, read)
}

// readLatestVersion reads the highest published version, relisting after a
// concurrent delete and stepping back past versions whose metadata.json is
// absent (e.g. external modification or interrupted deletion; Versions and List
// inspect directory names only, so they still see such a directory). Unlike
// adk-python, which falls back to reading a version without metadata.json as
// text, ADK Go steps back to avoid misinterpreting incomplete or binary data.
func readLatestVersion(ctx context.Context, versions *os.Root, read func(dir *os.Root, version int64) error) error {
	for range maxReadAttempts {
		if err := ctx.Err(); err != nil {
			return err
		}
		published, err := listVersions(versions)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return errNotFound
			}
			return err
		}
		if len(published) == 0 {
			return errNotFound
		}
		relist := false
		for _, v := range slices.Backward(published) {
			if err := ctx.Err(); err != nil {
				return err
			}
			name := strconv.FormatInt(v, 10)
			dir, err := openSubdir(versions, name)
			if errors.Is(err, fs.ErrNotExist) {
				relist = true
				break
			}
			if err != nil {
				return fmt.Errorf("open artifact version: %w", err)
			}
			err = read(dir, v)
			// An open *os.Root fd survives a concurrent Delete's Rename+RemoveAll,
			// causing read() to fail with fs.ErrNotExist, or with
			// fs.ErrPermission on Windows. !sameDir separates that
			// concurrent delete (relist) from a live directory missing
			// metadata.json (step back) or missing its payload (return error).
			gone := errors.Is(err, fs.ErrNotExist) || (runtime.GOOS == "windows" && errors.Is(err, fs.ErrPermission))
			deleted := gone && !sameDir(versions, name, dir)
			closeRoot(dir)
			if deleted {
				relist = true
				break
			}
			if errors.Is(err, errMissingMetadata) {
				continue
			}
			return err
		}
		if !relist {
			return errNotFound
		}
	}
	return errors.New("read latest artifact version: exceeded retry limit")
}

// readMetadata parses metadata.json and decodes customMetadata into a map. A
// missing file returns errMissingMetadata; invalid UTF-8 or malformed JSON
// returns corrupt == true with nil error so callers fall back to payload
// defaults.
func readMetadata(dir *os.Root) (metadata Metadata, custom map[string]any, corrupt bool, err error) {
	data, err := dir.ReadFile(layout.MetadataFile)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return Metadata{}, nil, false, errMissingMetadata
		}
		return Metadata{}, nil, false, wrapError("read artifact metadata", err)
	}
	// encoding/json replaces invalid UTF-8 and accepts "null" into a struct.
	trimmed := bytes.TrimSpace(data)
	if !utf8.Valid(data) || len(trimmed) == 0 || trimmed[0] != '{' || json.Unmarshal(data, &metadata) != nil {
		return Metadata{}, nil, true, nil
	}
	if len(metadata.CustomMetadata) > 0 {
		dec := json.NewDecoder(bytes.NewReader(metadata.CustomMetadata))
		dec.UseNumber()
		if dec.Decode(&custom) != nil {
			return Metadata{}, nil, true, nil
		}
	}
	// FileName, Version, and CanonicalURI are write-only in ADK Go; zero them so
	// callers cannot accidentally trust values read from metadata.json.
	metadata.FileName = ""
	metadata.Version = 0
	metadata.CanonicalURI = ""
	return metadata, custom, false, nil
}

// listVersions returns sorted published version numbers under dir. Unlike
// adk-python's int() parsing (which accepts "01", "+2", or " 3"), ADK Go
// accepts only canonical non-negative base-10 integers via layout.ParseVersion.
func listVersions(dir *os.Root) ([]int64, error) {
	entries, err := fs.ReadDir(dir.FS(), ".")
	if err != nil {
		return nil, wrapError("list artifact versions", err)
	}
	var versions []int64
	for _, entry := range entries {
		if version, ok := layout.ParseVersion(entry.Name()); ok && entry.IsDir() {
			versions = append(versions, version)
		}
	}
	slices.Sort(versions)
	return versions, nil
}

// removeVersions removes requested version(s) first (renamed to .deleted so
// readers stop seeing them atomically), then best-effort sweeps leftover
// .deleted dirs from earlier interrupted deletes and stale .pending dirs older
// than stalePendingTTL from crashed saves. Fresh .pending dirs are untouched
// because another Save may still be writing into them.
func removeVersions(ctx context.Context, dir *os.Root, version *int64) error {
	entries, err := fs.ReadDir(dir.FS(), ".")
	if err != nil {
		return wrapError("list artifact versions", err)
	}
	var strays []string
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
		name := entry.Name()
		if !entry.IsDir() {
			continue
		}
		if v, ok := layout.ParseVersion(name); ok && (version == nil || v == *version) {
			deleted := "." + name + "." + rand.Text() + deletedSuffix
			err := retryDeniedEntry(ctx, dir, name, func() error { return dir.Rename(name, deleted) })
			if errors.Is(err, fs.ErrNotExist) {
				continue // Another Delete got there first.
			} else if err != nil {
				return wrapError("delete artifact version", err)
			}
			// Another Delete may be sweeping the same directory.
			err = retryDeniedEntry(ctx, dir, deleted, func() error { return dir.RemoveAll(deleted) })
			if err != nil && !errors.Is(err, fs.ErrNotExist) {
				return wrapError("delete artifact version", err)
			}
		} else if strings.HasPrefix(name, ".") && strings.HasSuffix(name, deletedSuffix) {
			strays = append(strays, name)
		} else if strings.HasPrefix(name, ".") && strings.HasSuffix(name, pendingSuffix) {
			// ModTime comes from the OS wall clock, so compare against time.Since
			// rather than a context clock.
			if info, err := entry.Info(); err == nil && time.Since(info.ModTime()) >= stalePendingTTL {
				strays = append(strays, name)
			}
		}
	}
	for _, stray := range strays {
		if ctx.Err() != nil {
			break
		}
		// Best-effort sweep of leftover .deleted and stale .pending dirs;
		// RemoveAll ignores already-removed entries and must not fail the
		// caller's Delete.
		_ = dir.RemoveAll(stray)
	}
	return nil
}

// walkScopeArtifacts walks scopeDir with an explicit BFS queue so open
// directory handles stay O(1) at any nesting depth.
func walkScopeArtifacts(ctx context.Context, scopeDir *os.Root, scope layout.Scope) ([]string, error) {
	var names []string
	queue := []string{""}
	for len(queue) > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		rel := queue[0]
		queue = queue[1:]

		var (
			found    bool
			children []string
		)
		err := retryDenied(ctx, func() error {
			var err error
			found, children, err = visitScopeDir(ctx, scopeDir, rel, scope)
			return err
		})
		if err != nil {
			return nil, err
		}
		if found {
			names = append(names, scope.FileName(rel))
		}
		queue = append(queue, children...)
	}
	return names, nil
}

func visitScopeDir(ctx context.Context, scopeDir *os.Root, rel string, scope layout.Scope) (hasArtifact bool, children []string, err error) {
	cur, err := openSubdir(scopeDir, rel)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return false, nil, nil
		}
		return false, nil, fmt.Errorf("open artifact directory: %w", err)
	}
	defer closeRoot(cur)

	entries, err := fs.ReadDir(cur.FS(), ".")
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return false, nil, nil
		}
		return false, nil, wrapError("list artifacts", err)
	}

	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return false, nil, err
		}
		if !entry.IsDir() {
			continue
		}
		entryName := entry.Name()
		if entryName == layout.VersionsDir {
			// ValidName applies leaf-only rules (e.g. rejecting "metadata.json"
			// or outer whitespace) that ValidSubdir allows on intermediate
			// directories like "metadata.json/report.txt".
			if !layout.ValidName(rel) {
				continue
			}
			ok, err := hasPublishedVersion(cur)
			if err != nil {
				return false, nil, err
			}
			if ok {
				hasArtifact = true
			}
			continue
		}

		child := entryName
		if rel != "" {
			child = rel + "/" + entryName
		}
		if scope.ValidSubdir(child) {
			children = append(children, child)
		}
	}
	return hasArtifact, children, nil
}

func hasPublishedVersion(dir *os.Root) (bool, error) {
	vdir, err := openSubdir(dir, layout.VersionsDir)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return false, nil
		}
		return false, fmt.Errorf("open artifact directory: %w", err)
	}
	versions, err := listVersions(vdir)
	closeRoot(vdir)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return false, err
	}
	return len(versions) > 0, nil
}

var (
	errNotFound        = fmt.Errorf("%w: artifact not found", fs.ErrNotExist)
	errMissingMetadata = fmt.Errorf("%w: artifact metadata is missing", fs.ErrNotExist)
)

// saveError strips fs.ErrNotExist on Save so a directory vanishing mid-save is
// not mistaken by callers for a missing artifact.
func saveError(err error) error {
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("artifact storage changed during save: %v", err)
	}
	return err
}
