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

package skill

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"path"
	"strings"
)

// NewFileSystemSource creates a Source implementation backed by an fs.FS.
//
// The provided filesystem is expected to have skills organized as immediate
// subdirectories. A valid skill directory MUST contain a "SKILL.md" file
// with valid YAML frontmatter, and the directory name must exactly match
// the name defined in that frontmatter. A skill directory may be a link to a
// directory elsewhere; the name of the link is then the directory name.
//
// The returned Source's LoadInstructions method returns the SKILL.md body with
// leading and trailing whitespace removed, while ParseBytes returns it
// unchanged.
//
// Expected layout example:
//
//	skill-1/
//		 SKILL.md
//		 assets/
//	skill-2/
//		 SKILL.md
//		 references/
//		 scripts/
func NewFileSystemSource(filesystem fs.FS) Source {
	return &fileSystemSource{filesystem: filesystem}
}

// FileSystemSourceConfig is the configuration for
// [NewFileSystemSourceWithConfig].
type FileSystemSourceConfig struct {
	// FileSystem holds the skills, laid out as [NewFileSystemSource]
	// describes. Required.
	FileSystem fs.FS

	// OnListInvalidSkill, when non-nil, is called by ListFrontmatters for each
	// skill directory that is invalid: its SKILL.md does not parse or
	// validate, or its name is not the directory's. It receives the name of
	// the directory and the error. Returning nil skips that skill and
	// continues listing; returning a non-nil error aborts ListFrontmatters
	// with that error. When nil, the first invalid skill fails
	// ListFrontmatters.
	//
	// It is called on every listing, and may be called from several
	// goroutines when ListFrontmatters is.
	//
	// A directory without a SKILL.md file is not a skill and is ignored
	// without a call. A SKILL.md that cannot be opened, for example because
	// access is denied, says nothing about the skill, so it always aborts
	// ListFrontmatters and is not offered here.
	OnListInvalidSkill func(name string, err error) error
}

// NewFileSystemSourceWithConfig creates a Source backed by config.FileSystem.
// It is [NewFileSystemSource] with the options of config.
func NewFileSystemSourceWithConfig(config FileSystemSourceConfig) (Source, error) {
	if config.FileSystem == nil {
		return nil, errors.New("FileSystemSourceConfig.FileSystem is required")
	}
	return &fileSystemSource{
		filesystem:         config.FileSystem,
		onListInvalidSkill: config.OnListInvalidSkill,
	}, nil
}

type fileSystemSource struct {
	filesystem         fs.FS
	onListInvalidSkill func(name string, err error) error
}

// ListFrontmatters scans the immediate subdirectories of the root filesystem.
// It does not traverse recursively. A link to a directory counts as one.
// Directories without a SKILL.md file are ignored; an invalid skill fails the
// listing unless FileSystemSourceConfig.OnListInvalidSkill returns nil.
func (f *fileSystemSource) ListFrontmatters(ctx context.Context) ([]*Frontmatter, error) {
	var frontmatters []*Frontmatter

	entries, err := fs.ReadDir(f.filesystem, ".")
	if err != nil {
		return nil, fmt.Errorf("read root directory: %w", err)
	}

	for _, entry := range entries {
		isDir, err := f.isDir(entry)
		if err != nil {
			return nil, err
		}
		if !isDir {
			continue // Skills must be directories
		}
		frontmatter, _, closer, err := f.readSkill(entry.Name())
		if err != nil {
			switch {
			case errors.Is(err, ErrSkillNotFound):
				// Directory doesn't contain SKILL.md - not a skill.
			case errors.Is(err, ErrInvalidFrontmatter), errors.Is(err, ErrInvalidSkillName):
				if f.onListInvalidSkill == nil {
					return nil, err
				}
				if err := f.onListInvalidSkill(entry.Name(), err); err != nil {
					return nil, err
				}
			default:
				// Fail closed: only a skill that was read and found invalid
				// may be skipped.
				return nil, err
			}
			continue
		}
		// Avoid holding files open in the loop by closing without defer.
		_ = closer.Close() // Ignore error as read success is what matters.
		frontmatters = append(frontmatters, frontmatter)
	}
	return frontmatters, nil
}

// isDir reports whether entry, found in the root directory, is a directory or
// a link to one. fs.ReadDir does not follow links, but the Load methods do.
func (f *fileSystemSource) isDir(entry fs.DirEntry) (bool, error) {
	// On Windows, a directory junction is fs.ModeIrregular.
	if entry.Type()&(fs.ModeSymlink|fs.ModeIrregular) == 0 {
		return entry.IsDir(), nil
	}
	info, err := fs.Stat(f.filesystem, entry.Name())
	if errors.Is(err, fs.ErrPermission) {
		return false, fmt.Errorf("stat %q: %w", entry.Name(), err)
	}
	// Any other error is ignored on purpose: the target may be gone, and a
	// link loop or a link out of an os.Root has no error in io/fs to test for.
	return err == nil && info.IsDir(), nil
}

// LoadFrontmatter opens and parses the SKILL.md file located at the root
// of the specified skill directory.
func (f *fileSystemSource) LoadFrontmatter(ctx context.Context, name string) (*Frontmatter, error) {
	frontmatter, _, closer, err := f.readSkill(name)
	if err != nil {
		return nil, err
	}
	_ = closer.Close() // Ignore error as read success is what matters.
	return frontmatter, nil
}

// LoadInstructions parses the SKILL.md file and returns the markdown content
// following the frontmatter delimiter, with leading and trailing whitespace
// removed.
func (f *fileSystemSource) LoadInstructions(ctx context.Context, name string) (string, error) {
	_, reader, closer, err := f.readSkill(name)
	if err != nil {
		return "", err
	}
	defer func() {
		_ = closer.Close() // Ignore error as read success is what matters.
	}()

	instructions, err := io.ReadAll(reader)
	if err != nil {
		return "", fmt.Errorf("read instructions: %w", err)
	}
	return strings.TrimSpace(string(instructions)), nil
}

// resolveWithinSkill follows every symlink encountered while walking p (a
// path within the source's filesystem, e.g. "evilskill/assets/link") and
// returns the fully resolved, symlink-free path, or an error if resolution
// fails or the result lands outside the skill directory named by name.
//
// The walk is rooted at the skill's own directory, not at the root of the
// source's filesystem: name itself is never examined as a path component.
// That keeps a skill whose own directory is a symlink (for example
// skills/foo -> ../shared/foo) usable, since only the symlinks found inside
// the skill matter for containment. Every ".." is applied to the path
// resolved so far inside the skill, and one that would climb above the
// skill's directory is rejected.
//
// Unlike a check that refuses any symlink component outright, this allows a
// skill to ship a symlink that stays inside its own directory -- for
// example assets/shared.md -> ../references/shared.md, so a skill can share
// one file between its resource directories -- while still refusing one
// that points at a sibling skill or anywhere else on disk, such as
// assets/link -> /home/user/.ssh or assets/link -> ../../other-skill.
// A symlink whose target is itself an absolute path (a leading "/", or on
// Windows a drive letter or UNC prefix) is always rejected outright, since
// such a target cannot be reinterpreted as a path inside this filesystem.
//
// Errors are told apart on purpose, so callers can react to each kind:
// ErrInvalidResourcePath means the path is refused (it leaves the skill,
// loops, has an absolute target, or continues past a file through a
// symlink); ErrResourceNotFound means something along the path does not
// exist, or the path continues past an ordinary file; any other error (a
// permission failure, for example) is returned as it came from the
// filesystem.
//
// This requires the underlying filesystem to implement fs.ReadLinkFS with
// an Lstat that reports a symlink without following it. A filesystem whose
// Lstat falls back to the ordinary, link-following Stat -- which includes
// one that wraps a ReadLinkFS-capable filesystem behind a plain fs.FS and
// so hides the interface, not only one that predates it -- has no way to
// report a symlink, so its symlinks are followed without being checked.
//
// Two gaps are not closed here. On Windows, a directory junction is
// reported by Go's os package as fs.ModeIrregular rather than
// fs.ModeSymlink and so passes through this check unexamined; closing that
// needs Windows-specific reparse-point handling this change does not add.
// And this check and the Open that follows it are two separate filesystem
// operations, so a process that can write into the skill's own directory
// while it is being served could, in principle, swap a checked path for a
// symlink in the gap between them; closing that would need the two to
// happen as one atomic operation, which a generic fs.FS does not offer.
func (f *fileSystemSource) resolveWithinSkill(name, p string) (string, error) {
	rlfs, ok := f.filesystem.(fs.ReadLinkFS)
	if !ok {
		return path.Clean(p), nil
	}

	cleaned := path.Clean(p)
	if cleaned != name && !strings.HasPrefix(cleaned, name+"/") {
		return "", fmt.Errorf("%w: %q is not inside skill %q's own directory", ErrInvalidResourcePath, p, name)
	}
	// The part of the path below the skill's directory; the walk below
	// works on this part only.
	inSkill := strings.TrimPrefix(strings.TrimPrefix(cleaned, name), "/")

	const maxLinks = 40 // matches the ELOOP convention most OSes use.
	links := 0

	pending := strings.Split(inSkill, "/")
	var resolved []string // Components below the skill's directory.

	for len(pending) > 0 {
		seg := pending[0]
		pending = pending[1:]

		switch seg {
		case "", ".":
			continue
		case "..":
			if len(resolved) == 0 {
				return "", fmt.Errorf("%w: %q resolves outside skill %q's own directory", ErrInvalidResourcePath, p, name)
			}
			resolved = resolved[:len(resolved)-1]
			continue
		}

		resolved = append(resolved, seg)
		cur := strings.Join(resolved, "/")
		full := path.Join(name, cur)

		info, err := rlfs.Lstat(full)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				return "", fmt.Errorf("%w: %q", ErrResourceNotFound, strings.TrimPrefix(p, name+"/"))
			}
			return "", fmt.Errorf("lstat %q: %w", full, err)
		}
		if info.Mode()&fs.ModeSymlink == 0 {
			// A regular file (or anything else that isn't a directory) can
			// only be the final component resolved. A path that goes on
			// past it is wrong, and what kind of wrong depends on whether
			// a symlink was involved:
			//
			//   - No symlink has been followed (links == 0): the caller
			//     simply asked for something below a plain file, for
			//     example "references/a.md/x". That is "not found", the
			//     same answer a filesystem without symlink support (and the
			//     GCS-backed source) gives for it.
			//   - A symlink has been followed (links > 0): the path was
			//     rebuilt from a link target, for example "sub/../doc.txt"
			//     where sub is a link to a file. The OS itself refuses
			//     that (ENOTDIR), so it is refused here too rather than
			//     being folded into a sibling file the OS would never
			//     have reached.
			if !info.IsDir() && len(pending) > 0 {
				if links == 0 {
					return "", fmt.Errorf("%w: %q", ErrResourceNotFound, strings.TrimPrefix(p, name+"/"))
				}
				return "", fmt.Errorf("%w: %q: %q is not a directory", ErrInvalidResourcePath, p, cur)
			}
			continue // Ordinary file or directory component; keep walking.
		}

		links++
		if links > maxLinks {
			return "", fmt.Errorf("%w: %q: too many levels of symbolic links", ErrInvalidResourcePath, p)
		}

		target, err := rlfs.ReadLink(full)
		if err != nil {
			return "", fmt.Errorf("readlink %q: %w", full, err)
		}
		// A target read back from the filesystem may use OS-native
		// separators -- a Windows symlink created via filepath.Join, for
		// instance, stores a target like "..\references\shared.md". fs.FS
		// paths are always slash-separated (io/fs's own convention), so
		// normalize before treating the target as one; this also turns a
		// UNC target such as "\\host\share\x" into "//host/share/x",
		// which path.IsAbs below already recognizes as absolute.
		target = strings.ReplaceAll(target, `\`, "/")
		if path.IsAbs(target) || isWindowsDriveAbsolutePath(target) {
			return "", fmt.Errorf("%w: %q: %q is an absolute symlink target", ErrInvalidResourcePath, p, cur)
		}

		// Drop the symlink itself, splice its target's components in
		// (resolved relative to the symlink's own directory, which is
		// what every POSIX symlink target is relative to) ahead of
		// whatever of the original path still remains to process. The
		// target is split as-is, not cleaned first: a target such as
		// "sub/../secret.md" must have "sub" walked -- and resolved, if
		// it is itself a symlink -- before ".." is applied to wherever
		// that lands, the same order the OS follows. path.Clean would
		// instead fold "sub/.." away up front, before "sub" is ever
		// looked at, which can land on the wrong file or fail outright.
		// The loop's own handling of "", ".", and ".." segments above
		// already does this folding one component at a time, in the
		// right order, so nothing further is needed here.
		resolved = resolved[:len(resolved)-1]
		pending = append(strings.Split(target, "/"), pending...)
	}

	// Every component of resolved was walked from the skill's own directory
	// and none of them is a symlink, so the result cannot be outside it.
	return path.Join(name, strings.Join(resolved, "/")), nil
}

// isWindowsDriveAbsolutePath reports whether target -- already normalized
// to forward slashes -- starts with a Windows drive letter, such as
// "C:/Users", which path.IsAbs does not recognize since it only knows the
// slash-separated paths fs.FS uses.
func isWindowsDriveAbsolutePath(target string) bool {
	if len(target) < 2 || target[1] != ':' {
		return false
	}
	c := target[0]
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

// LoadResource reads a specific file from the skill's directory.
//
// For security, the resourcePath is sanitized using path.Clean, access is
// strictly limited to files within the 'references/', 'assets/', or
// 'scripts/' subdirectories, and -- on a filesystem that supports symlinks
// -- every symlink the resolved path passes through is followed and
// checked rather than trusted, so a resource may still be reached through
// a symlink that stays inside the skill's own directory, but not through
// one that resolves anywhere else. See resolveWithinSkill's own doc for
// what this does and does not protect against.
func (f *fileSystemSource) LoadResource(ctx context.Context, name, resourcePath string) (io.ReadCloser, error) {
	if err := f.validateSkill(name); err != nil {
		return nil, err
	}

	cleanPath := path.Clean(resourcePath)
	if !strings.HasPrefix(cleanPath, "references/") && !strings.HasPrefix(cleanPath, "assets/") && !strings.HasPrefix(cleanPath, "scripts/") {
		return nil, fmt.Errorf("%w: %q must be within 'references/', 'assets/', or 'scripts/' (relative to skill directory)", ErrInvalidResourcePath, resourcePath)
	}

	fullPath := path.Join(name, cleanPath)
	resolvedPath, err := f.resolveWithinSkill(name, fullPath)
	if err != nil {
		return nil, err
	}

	file, err := f.filesystem.Open(resolvedPath)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("%w: %q", ErrResourceNotFound, cleanPath)
		}
		return nil, fmt.Errorf("open resource file %q: %w", fullPath, err)
	}
	return file, nil
}

// ListResources walks the specified resource directory within the skill.
//
// If resourceDirectoryPath is empty or ".", it walks the 'references/',
// 'assets/', and 'scripts/' directories. It restricts traversal to these
// approved directories and returns sanitized paths relative to the skill root.
//
// Every returned path is checked with resolveWithinSkill first, the same
// check LoadResource applies. On a filesystem that implements
// fs.ReadLinkFS with an Lstat that reports a symlink without following
// it, this means the method never returns a path that resolves outside
// the skill's own directory: such a path (and a symlink whose target does
// not exist) is left out of the result rather than returned and then
// refused by LoadResource. Any other failure of that check -- a permission
// error while looking at a path, for example -- is returned as an error
// instead of being hidden, so a caller such as WithCompletePreloadSource
// does not quietly end up with fewer resources than the skill has.
// On a filesystem that does not satisfy the condition above -- including
// one that wraps a ReadLinkFS-capable filesystem behind a plain fs.FS and
// so hides the interface -- resolveWithinSkill has no way to see a
// symlink, so a path escaping through one is listed the same as any
// ordinary path, and LoadResource will later follow it unchecked. This
// also covers resourceDirectoryPath (or, when it is empty, assets/,
// references/, or scripts/ itself) being a symlink: fs.WalkDir and the
// fs.Stat this method runs before it both follow such a link and walk
// whatever it points at, but every name found that way is still checked,
// subject to the same condition, before being included.
//
// This does not guarantee a returned path can be read successfully: it
// may name a directory rather than a file (a symlink that resolves to
// one), or otherwise be unreadable, independently of this check.
// LoadResource -- or reading what it returns -- can still fail for a
// path this method returned.
func (f *fileSystemSource) ListResources(ctx context.Context, name, resourceDirectoryPath string) ([]string, error) {
	if err := f.validateSkill(name); err != nil {
		return nil, err
	}

	cleanPath := path.Clean(resourceDirectoryPath)
	isRoot := cleanPath == "." || cleanPath == ""

	if !isRoot {
		switch strings.SplitN(cleanPath, "/", 2)[0] {
		case "references", "assets", "scripts": // Valid top level directories.
		default:
			return nil, fmt.Errorf("%w: %q must be empty, root (.), or within 'references/', 'assets/', or 'scripts/'", ErrInvalidResourcePath, resourceDirectoryPath)
		}
	}

	skillFS, err := fs.Sub(f.filesystem, name)
	if err != nil {
		return nil, fmt.Errorf("create sub-filesystem for %q: %w", name, err)
	}

	if _, err := fs.Stat(skillFS, cleanPath); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, fmt.Errorf("%w: %q", ErrResourceNotFound, cleanPath)
		}
		return nil, fmt.Errorf("stat %q: %w", cleanPath, err)
	}

	targets := []string{cleanPath}
	if isRoot { // Limit the walk to these top-level directories.
		targets = []string{"references", "assets", "scripts"}
	}

	var resources []string
	for _, target := range targets {
		err := fs.WalkDir(skillFS, target, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				if errors.Is(err, fs.ErrNotExist) {
					return nil
				}
				return err
			}
			if d.IsDir() {
				return nil
			}
			// Confirm this path resolves inside the skill the same way
			// LoadResource would check it. A path that is refused for
			// leaving the skill (or for looping, and so on), or whose
			// symlink target does not exist, is left out of the list
			// rather than returned only to be refused later. Any other
			// error -- permission denied, for example -- is a real
			// failure and is returned, not hidden. This does not
			// guarantee the path is otherwise readable; see this
			// method's doc comment.
			if _, err := f.resolveWithinSkill(name, path.Join(name, p)); err != nil {
				if errors.Is(err, ErrInvalidResourcePath) || errors.Is(err, ErrResourceNotFound) {
					return nil
				}
				return err
			}
			resources = append(resources, p)
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("walk target %q: %w", target, err)
		}
	}

	return resources, nil
}

func (f *fileSystemSource) validateSkill(name string) error {
	_, _, closer, err := f.readSkill(name)
	if err != nil {
		return err
	}
	_ = closer.Close() // Ignore error as read success is what matters.
	return nil
}

// readSkill reads and validates the frontmatter from the SKILL.md file and
// returns the frontmatter, a buffered reader for the rest of the file, and a
// closer for the file.
func (f *fileSystemSource) readSkill(name string) (*Frontmatter, *bufio.Reader, io.Closer, error) {
	skillFilePath := path.Join(name, "SKILL.md")
	file, err := f.filesystem.Open(skillFilePath)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil, nil, nil, fmt.Errorf("%w: %q", ErrSkillNotFound, name)
		}
		return nil, nil, nil, fmt.Errorf("open %q: %w", skillFilePath, err)
	}
	reader := bufio.NewReader(file)
	frontmatter, err := Parse(reader)
	if err != nil {
		_ = file.Close()
		return nil, nil, nil, fmt.Errorf("%w: parse frontmatter: %w", ErrInvalidFrontmatter, err)
	}
	if frontmatter.Name != name {
		_ = file.Close()
		return nil, nil, nil, fmt.Errorf("%w: name in SKILL.md (%q) does not match directory name (%q)", ErrInvalidSkillName, frontmatter.Name, name)
	}
	return frontmatter, reader, file, nil
}
