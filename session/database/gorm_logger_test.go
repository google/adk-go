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

package database

import (
	"bytes"
	"errors"
	"log"
	"path/filepath"
	"strings"
	"testing"

	"github.com/glebarez/sqlite"
	"gorm.io/gorm"
	"gorm.io/gorm/logger"

	"google.golang.org/adk/v2/session"
)

// bufferLogger returns a GORM logger that writes everything it logs to buf.
func bufferLogger(buf *bytes.Buffer) logger.Interface {
	return logger.New(log.New(buf, "", 0), logger.Config{LogLevel: logger.Info})
}

// getMissing calls Get for a session that does not exist, which GORM logs as
// "record not found" through the logger it was opened with.
func getMissing(t *testing.T, svc session.Service) {
	t.Helper()
	_, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "missing"})
	if !errors.Is(err, session.ErrNotFound) {
		t.Fatalf("Get(missing) error = %v, want an error wrapping session.ErrNotFound", err)
	}
}

// noopOption is a gorm.Option that changes nothing.
type noopOption struct{}

func (noopOption) Apply(*gorm.Config) error       { return nil }
func (noopOption) AfterInitialize(*gorm.DB) error { return nil }

// openMigrated builds a service with NewSessionService on a new SQLite file
// and creates its tables.
func openMigrated(t *testing.T, opts ...gorm.Option) session.Service {
	t.Helper()
	svc, err := NewSessionService(sqlite.Open(filepath.Join(t.TempDir(), "sessions.db")), opts...)
	if err != nil {
		t.Fatalf("NewSessionService() error = %v", err)
	}
	t.Cleanup(func() {
		if sqlDB, err := svc.(*databaseService).db.DB(); err == nil {
			_ = sqlDB.Close()
		}
	})
	if err := AutoMigrate(svc); err != nil {
		t.Fatalf("AutoMigrate() error = %v", err)
	}
	return svc
}

// NewSessionService does not write GORM's log output to the process's
// standard output, which GORM's default logger writes to. It replaces
// logger.Default, so it does not run in parallel.
func TestNewSessionService_DiscardsGORMLogsByDefault(t *testing.T) {
	var stdout bytes.Buffer
	defaultLogger := logger.Default
	logger.Default = bufferLogger(&stdout)
	t.Cleanup(func() { logger.Default = defaultLogger })
	for _, opts := range [][]gorm.Option{nil, {&gorm.Config{}}} {
		stdout.Reset()
		svc := openMigrated(t, opts...)

		getMissing(t, svc)

		if stdout.Len() != 0 {
			t.Errorf("NewSessionService(%d options): GORM's default logger wrote %q, want nothing", len(opts), stdout.String())
		}
	}
}

// A logger the caller passes in a *gorm.Config receives GORM's log output.
func TestNewSessionService_KeepsCallerLogger(t *testing.T) {
	var logs bytes.Buffer
	svc := openMigrated(t, &gorm.Config{Logger: bufferLogger(&logs)})

	getMissing(t, svc)

	if !strings.Contains(logs.String(), "record not found") {
		t.Errorf("caller's logger got %q, want a line containing %q", logs.String(), "record not found")
	}
}

// NewSessionService leaves the caller's options slice as it was, its spare
// capacity included, so a caller can share it between calls.
func TestNewSessionService_LeavesCallerOptionsUnchanged(t *testing.T) {
	cfg := &gorm.Config{Logger: logger.Discard}
	opts := make([]gorm.Option, 2, 3)
	opts[0], opts[1] = noopOption{}, cfg

	openMigrated(t, opts...)

	full := opts[:3]
	if full[0] != (noopOption{}) || full[1] != cfg || full[2] != nil {
		t.Errorf("caller's options after the call = %v, want [noopOption, the *gorm.Config, nil]", full)
	}
}
