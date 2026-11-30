# Unreleased Changes

## Breaking & Behavior Changes

- **database:** `NewSessionService` in `session/database` now discards GORM log output by default when no logger is configured in `*gorm.Config`, while `NewSessionServiceFromDB` is unchanged. Previously, GORM printed failed SQL statements to standard output.
