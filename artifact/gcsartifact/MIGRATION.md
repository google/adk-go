# Upgrading GCS artifact storage when you cannot update every instance at once

This guide covers the Cloud Storage object-name fix in `google.golang.org/adk` v1.12.0
(and `google.golang.org/adk/v2` v2.11.0), published as advisory
[GHSA-v8g9-9ph5-xcxr](https://github.com/google/adk-go/security/advisories/GHSA-v8g9-9ph5-xcxr).
It is for deployments that store ADK artifacts with `gcsartifact` and roll
out new versions gradually, so old and new instances share a bucket for a
while, or that share the bucket with another ADK. A single instance that
upgrades at once still follows steps 1 and 2, which decide whether it can skip
stage 1.

The package documentation (`go doc google.golang.org/adk/artifact/gcsartifact`) is the full
reference, and this guide follows it step by step.

## What changed

Each artifact version is stored as one object named
`<app>/<user>/<session>/<filename>/<version>`. Earlier releases joined those
fields without escaping them, so a `/` inside an app name, user ID, session ID
or filename could make two artifacts share an object. Each field is now
escaped before it is joined: `~` becomes `~0`, then `/` becomes `~1`. A
filename starting with `user:` is stored under the literal session segment
`user`, as before.

A field with no `/` and no `~` gets the same name as before. Escaping adds one
byte per `~` or `/`, so names already near Cloud Storage's 1024-byte limit can
start failing.

| Constructor | Reads | Writes | When to use it |
| --- | --- | --- | --- |
| `New` | escaped names only | escaped names | New, unaffected and fully migrated buckets |
| `NewService` (deprecated) | escaped names, then old names | escaped names | What existing callers get on upgrade, with no code change |
| `NewWithLegacyReadWrite` (deprecated) | escaped names, then old names | old names | A short first stage, when other readers cannot read escaped names yet |

`NewService` does not read every old object. It skips old five-segment
objects whose fields literally contain `~0` or `~1`, and both dual-read
constructors skip old objects whose fields contain a `.` or `..` path segment
next to a `/`, such as `../x`. Stage 1 moves both kinds. Upgrading also rejects
these values before any storage call: a field that is exactly `.` or `..`,
invalid UTF-8, and a filename that is only `user:`. `NewWithLegacyReadWrite`
also refuses to save a field with a `.` or `..` path segment.

## Step 1: check whether your bucket is affected

Scan the bucket once for object names that have any of these:

- six or more `/`-separated segments
- a `~` in any segment
- `.` or `..` as any of the first four segments
- `user:` as the fourth segment

No match means the bucket is unaffected. Upgrade, then replace `NewService`
with `New`. No data moves, and the object names and number of storage calls
stay the same.

Any match means the bucket is affected. Buckets whose app names are Agent
Engine resource names, or whose user IDs hold `/`, are affected. Continue with
step 2.

## Step 2: pick your starting stage

Upgrading switches `NewService` callers to escaped writes at once. Older
replicas and other ADKs that only read old names cannot see those new objects.

Start at stage 1 with `NewWithLegacyReadWrite` in the upgrade build if any of
these is true:

- another ADK (Python, Java, Kotlin, TypeScript) or another service reads the
  same bucket and does not read escaped names yet
- a rolling deploy runs long enough that old instances still serve traffic
- the bucket may hold old five-segment objects whose fields literally contain
  `~0` or `~1`
- the bucket may hold old objects whose fields contain a `.` or `..` path
  segment next to a `/`, such as `../x`

Otherwise, a fast single-instance deploy can upgrade straight to stage 2.

## Step 3: migrate online

1. **Stage 1: read both, write old.** Deploy `NewWithLegacyReadWrite` on every
   instance. Wait until every reader of the bucket understands escaped names and
   no instance of an older release is serving. Pause writes for any ID whose
   fields literally contain `~0` or `~1`, deletes included. Then move, in one
   pass that follows "Moving old objects" below, each five-segment object whose
   fields literally contain `~0` or `~1` (`sales~1john` becomes `sales~01john`,
   `~0` becomes `~00`) and each object whose fields contain a `.` or `..` path
   segment next to a `/` (`../x` becomes `..~1x`). Stage 1 already refuses
   writes for dot-segment IDs. Keep the pause until stage 2 runs on every
   instance: a stage 1 write after the listing leaves an old object that
   `NewService` hides.
2. **Stage 2: read both, write escaped.** Deploy `NewService` on every instance.
   New versions go to escaped names. Old objects stay readable, except fields
   that are exactly `.` or `..` and filenames that are only `user:`, which step
   3 renames. If you reached stage 2 without stage 1 and the bucket holds
   dot-segment objects such as `../x`, do not copy them into the artifact's
   names: once `NewService` writes for that ID, its new versions restart at 1,
   so a copy would serve an old version as the latest. Archive them all in
   another bucket and leave them out of step 3. They were not readable correctly
   before the upgrade either.
3. **Copy what is left.** Once stage 2 runs on every instance, scan for the
   remaining old objects, using the patterns from step 1 (checking whether your
   bucket is affected). Leave alone five-segment objects where every `~` is
   followed by `0` or `1`, unless they match the `.`, `..` or `user:` patterns.
   Those are stage 2 writes. Recover each object's four fields and copy it to
   its escaped name, following "Moving old objects", and keep the original until
   step 5. When the does-not-exist precondition fails here, an escaped version
   was written during the handoff between stages: keep it, since reads already
   return it, and archive the old object. Go rejects `/` in filenames, so a
   filename with `/` written by an older release or by another ADK also needs a
   new name, or Go cannot read it.
4. **Verify and switch to `New`.** Scan again to confirm every old object has
   an escaped copy, and that no old five-segment object whose fields literally
   contain `~0` or `~1` is left: `New` reads those as escaped names. Then
   deploy `New` on every instance. `New` no longer reads or deletes old names.
5. **Clean up.** Delete the old objects once you no longer need them for
   rollback.

To recover the fields when IDs hold no `/`, take the first three segments as
the app, user and session, the last as the version, and join the segments
between them with `/` as the filename. When IDs may hold `/`, split off known
shapes first, such as
`projects/<project>/locations/<location>/reasoningEngines/<id>`, or use your
own session and user records.

## Moving old objects

The stage 1 move and the step 3 copy follow the same rules, so that no object
is overwritten, lost or escaped twice.

1. List the objects to move once and save the list, with each object's name,
   its target name and its generation. Do not list the bucket again for the
   same pass: moved copies have escaped names that match the scan again.
2. Build each target in two steps. First rename every field that is exactly
   `.` or `..`, and a filename that is only `user:`, to a value no live ID uses
   in that field, whatever the other fields hold, and record the mapping for
   your application. Then escape every field. Leave out an object whose target
   is its own name.
3. Run one mover at a time. Process the list from the longest object name to
   the shortest, so an object whose name is another entry's target moves
   before anything lands on it: user `a~00-` moves to `a~000-` before user
   `a~0-` moves to `a~00-`.
4. Copy server-side with a does-not-exist precondition (`ifGenerationMatch=0`),
   keeping the content type and metadata, and record the copy's generation. In
   the stage 1 move, then delete the original pinned to its recorded
   generation. The step 3 copy keeps the originals until step 5, because
   instances still read them.
5. Record each finished entry. A rerun reads the saved list and skips finished
   entries. If the target exists with the recorded copy generation, the copy
   already happened: continue with the delete. If the original is gone after a
   recorded copy, the entry is finished. Any other failed precondition or
   pinned delete stops the run for that entry to be resolved by hand, keeping
   both objects. Never delete an original because its target looks the same.

## Running many instances

- Roll out each stage to every instance before starting the next one. Only
  adjacent stages can run side by side: stage 1 with stage 2, or stage 2 with
  `New` once the copy is verified.
- Keep a backup or object versioning on until step 5 is done.
- Rolling back from stage 2 to stage 1 keeps escaped objects readable, but
  stage 1 writes old names again, including for `~0` and `~1` fields. Put the
  write pause back for fields that literally contain `~0` or `~1` while rolled
  back.
  Do not repeat the bucket-wide `~0`/`~1` scan from stage 1: once stage 2 has
  run, escaped objects match it too, and moving them would corrupt them.
- Rolling back from `New` to `NewService` brings back old copies of artifacts
  deleted under `New`, because `New` does not delete old names.
- A release before this change cannot read escaped names of fields that hold
  `/` or `~`. Rolling back to one loses access to those artifacts.
- During the handoff from stage 1 to stage 2, two instances that save the same
  artifact at the same moment can each claim the same version number, one under
  each name. Reads prefer the escaped copy.

## Buckets shared with other ADKs

If another ADK reads the same bucket, keep every Go writer on
`NewWithLegacyReadWrite` until that ADK can read escaped names. Filenames with
`/` written by another ADK need a new name when copied (step 3).

## What stays exposed until you finish

- Old objects whose fields hold `/` can still be read, listed or deleted by
  another owner whose fields join to the same name, and have versions added
  under `NewWithLegacyReadWrite`, until they are copied and every instance
  runs `New`.
- `NewWithLegacyReadWrite` skips the `~0`/`~1` check that `NewService` makes,
  so it can read the old names it writes. A chosen `~0` or `~1` ID can then
  read, add versions to, and delete another owner's escaped artifacts in the
  bucket. Use it only for as long as stage 1 needs.
- Old objects whose fields contain a `.` or `..` path segment next to a `/`,
  such as `../x`, cannot be read in any mode until stage 1 moves them (to
  `..~1x` in that example). Old objects with a field that is exactly `.` or
  `..`, or a filename that is only `user:`, stay unreadable until step 3
  renames them.
- Old five-segment objects whose fields literally hold `~0` or `~1` have the
  escaped name of another value: `sales~1john` is the escaped name of
  `sales/john`. That owner can read them, save new versions on top of them and
  delete them, in every mode including `New`, until they are moved. In a
  bucket that runs only stage 1, a save by `sales~1john` after one by
  `sales/john` becomes what `sales/john` loads.
- During stage 1 after the move, user `a~00-` still reads the old name
  `a~00-`, which now holds the moved copy of user `a~0-`'s files, and a delete
  by `a~00-` would remove it. That is why the pause covers deletes. It ends
  once stage 2 runs on every instance.
