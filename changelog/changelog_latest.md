# Unreleased Changes

## Features & Additions

- **session:** Adds `session.UserStateReader`, `session.GetUserState`, `session.GetUserStateRequest`, and `session.GetUserStateResponse` to read user-scoped state without an active session. The `session/database` service implements `session.UserStateReader`, returning unprefixed user keys or an empty map when no row exists.
