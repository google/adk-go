// Copyright 2025 Google LLC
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

// Package database provides a session.Service backed by a relational
// database (for example PostgreSQL, Spanner, or SQLite) using GORM.
//
// The service never creates or alters its tables. Call [AutoMigrate] after
// constructing it, on every startup: a release of this package may add
// columns, and writes to that table fail until they exist. Applications that
// manage the schema themselves instead of calling AutoMigrate must add those
// columns before deploying the release that introduces them.
//
// A release may also add indexes. AutoMigrate creates a missing index without
// CONCURRENTLY, so on PostgreSQL writes to the table block until the index is
// built. Operators of a large existing events table should build the index
// before rolling out the new release and while no replica is running
// AutoMigrate (on PostgreSQL, AutoMigrate alters the timestamp column type
// under an ACCESS EXCLUSIVE lock, which deadlocks with a concurrent build):
//
//	CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_events_app_user_session_ts_id
//	    ON events (app_name, user_id, session_id, timestamp DESC, id DESC);
//
// AutoMigrate then finds an index of that name and skips it. If a concurrent
// build is interrupted, PostgreSQL leaves an invalid index that AutoMigrate
// still skips and IF NOT EXISTS ignores. Check that it is valid:
//
//	SELECT indisvalid FROM pg_index
//	    WHERE indexrelid = 'idx_events_app_user_session_ts_id'::regclass;
//
// If indisvalid is false, run DROP INDEX CONCURRENTLY
// idx_events_app_user_session_ts_id and build it again.
//
// On MySQL (InnoDB), idx_events_app_user_session_ts_id adds timestamp(6)
// (8 bytes) to the four string columns of the primary key. The GORM MySQL
// driver's default DefaultStringSize of 191 on utf8mb4 fits within InnoDB's
// 3072-byte key limit (3064 bytes), but configurations where the primary key
// leaves fewer than 8 bytes to spare fail AutoMigrate with Error 1071
// ("Specified key was too long"): DefaultStringSize 192 on utf8mb4, 256 on
// utf8mb3, or 767 on latin1. For those configurations, either lower
// DefaultStringSize on a fresh database so four key columns plus 8 bytes fit
// within 3072 bytes (at most 191 on utf8mb4, 255 on utf8mb3, or 766 on
// latin1), or pre-create the index without id so AutoMigrate skips it by name:
//
//	CREATE INDEX idx_events_app_user_session_ts_id
//	    ON events (app_name, user_id, session_id, timestamp DESC);
package database

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"gorm.io/gorm"
	"gorm.io/gorm/clause"

	"google.golang.org/adk/v2/internal/sessionutils"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// databaseService is an database implementation of sessionService.Service.
type databaseService struct {
	db *gorm.DB
}

// NewSessionService creates a new [session.Service] implementation that uses a
// relational database (e.g., PostgreSQL, Spanner, SQLite) via the GORM library.
//
// It requires a [gorm.Dialector] to specify the database connection and
// accepts optional [gorm.Option] values for further GORM configuration.
//
// It returns the new [session.Service] or an error if the database connection
// [gorm.Open] fails. The service does not create its tables. See [AutoMigrate].
func NewSessionService(dialector gorm.Dialector, opts ...gorm.Option) (session.Service, error) {
	db, err := gorm.Open(dialector, opts...)
	if err != nil {
		return nil, fmt.Errorf("error creating database session service: %w", err)
	}
	return &databaseService{db: db}, nil
}

// NewSessionServiceFromDB creates a new [session.Service] implementation using
// an existing [*gorm.DB] connection. This is useful when the application
// already manages a database connection and wants to share it across multiple
// services.
//
// It returns an error if db is nil. The service does not create its tables.
// See [AutoMigrate].
func NewSessionServiceFromDB(db *gorm.DB) (session.Service, error) {
	if db == nil {
		return nil, fmt.Errorf("db must not be nil")
	}
	return &databaseService{db: db}, nil
}

// AutoMigrate runs the GORM auto-migration tool to ensure the database schema
// matches the internal storage models (e.g., storageSession, storageEvent).
// It creates missing tables, columns and indexes, alters existing columns whose
// type, size or nullability differs from the models, and never drops a column.
// It can be called repeatedly and is meant to run on every startup. See the
// package documentation for PostgreSQL and MySQL index caveats.
// If another instance creates a missing schema object during migration, it
// retries with fresh metadata. Errors persist when no missing object appears.
//
// NOTE: This function relies on a type assertion to the concrete *databaseService
// implementation. It will return an error if the provided session.Service is
// a different implementation.
func AutoMigrate(service session.Service) error {
	dbservice, ok := service.(*databaseService)
	if !ok {
		return fmt.Errorf("invalid session service type")
	}
	err := autoMigrate(dbservice.db, &storageSession{}, &storageEvent{}, &storageAppState{}, &storageUserState{})
	if err != nil {
		return fmt.Errorf("auto migrate failed: %w", err)
	}
	return nil
}

// Create generates a session and inserts it to the db, implements session.Service
func (s *databaseService) Create(ctx context.Context, req *session.CreateRequest) (*session.CreateResponse, error) {
	if req.AppName == "" || req.UserID == "" {
		return nil, fmt.Errorf("app_name and user_id are required")
	}

	sessionID := req.SessionID
	if sessionID == "" {
		sessionID = platform.NewUUID(ctx)
	}

	stateMap := req.State
	if stateMap == nil {
		stateMap = make(map[string]any)
	}
	val := &localSession{
		appName:   req.AppName,
		userID:    req.UserID,
		sessionID: sessionID,
		state:     stateMap,
		updatedAt: platform.Now(ctx),
	}
	createdSession, err := createStorageSession(ctx, val)
	if err != nil {
		return nil, err
	}

	err = s.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		appDelta, userDelta, sessionState := extractStateDeltas(req.State)

		var err error
		// Lock the shared rows this session's state changes, app before user,
		// for the same reasons and in the same order as applyEvent.
		appTx := tx
		if len(appDelta) > 0 {
			if appTx, err = lockStateRow(tx, &storageAppState{AppName: req.AppName, State: map[string]any{}, UpdateTime: createdSession.UpdateTime}); err != nil {
				return fmt.Errorf("failed to lock app state: %w", err)
			}
		}
		// When the app or user row is written back, read it with numbers kept
		// exact so the rewrite does not round integers above 2^53. The state
		// returned to the caller is still decoded as float64, as on reads.
		var storageApp *storageAppState
		if len(appDelta) > 0 {
			storageApp, err = fetchExactStorageAppState(appTx, req.AppName)
		} else {
			storageApp, err = fetchStorageAppState(appTx, req.AppName)
		}
		if err != nil {
			return fmt.Errorf("error on create session: %w", err)
		}
		userTx := tx
		if len(userDelta) > 0 {
			if userTx, err = lockStateRow(tx, &storageUserState{AppName: req.AppName, UserID: req.UserID, State: map[string]any{}, UpdateTime: createdSession.UpdateTime}); err != nil {
				return fmt.Errorf("failed to lock user state: %w", err)
			}
		}
		var storageUser *storageUserState
		if len(userDelta) > 0 {
			storageUser, err = fetchExactStorageUserState(userTx, req.AppName, req.UserID)
		} else {
			storageUser, err = fetchStorageUserState(userTx, req.AppName, req.UserID)
		}
		if err != nil {
			return fmt.Errorf("error on create session: %w", err)
		}

		// apply state delta
		if len(appDelta) > 0 {
			maps.Copy(storageApp.State, appDelta)
			// Maintain UpdateTime explicitly: an unset time.Time serializes to
			// a zero datetime that MySQL rejects under strict mode.
			storageApp.UpdateTime = createdSession.UpdateTime
			if err := tx.Save(&storageApp).Error; err != nil {
				return fmt.Errorf("failed to save app state: %w", err)
			}
		}
		if len(userDelta) > 0 {
			maps.Copy(storageUser.State, userDelta)
			storageUser.UpdateTime = createdSession.UpdateTime
			if err := tx.Save(&storageUser).Error; err != nil {
				return fmt.Errorf("failed to save user state: %w", err)
			}
		}
		createdSession.State = sessionState

		if err := tx.Create(createdSession).Error; err != nil {
			return fmt.Errorf("error creating session on database: %w", err)
		}

		// Stored numbers are returned as float64, as on reads, but the keys this
		// request set keep the caller's own values, which may be json.Number.
		appState := stateNumbersAsFloat64(storageApp.State)
		maps.Copy(appState, appDelta)
		userState := stateNumbersAsFloat64(storageUser.State)
		maps.Copy(userState, userDelta)
		val.state = mergeStates(appState, userState, sessionState)
		val.updatedAt = createdSession.UpdateTime
		return nil
	})
	if err != nil {
		return nil, err
	}

	return &session.CreateResponse{
		Session: val,
	}, nil
}

// Get retrieves a single session from the database using its composite primary key.
func (s *databaseService) Get(ctx context.Context, req *session.GetRequest) (*session.GetResponse, error) {
	// Ensure all parts of the composite key are provided.
	appName, userID, sessionID := req.AppName, req.UserID, req.SessionID
	if appName == "" || userID == "" || sessionID == "" {
		return nil, fmt.Errorf("app_name, user_id, session_id are required, got app_name: %q, user_id: %q, session_id: %q", appName, userID, sessionID)
	}

	var foundSession storageSession
	err := s.db.WithContext(ctx).
		Where(&storageSession{
			AppName: appName,
			UserID:  userID,
			ID:      sessionID,
		}).
		First(&foundSession).Error
	if err != nil {
		if errors.Is(err, gorm.ErrRecordNotFound) {
			return nil, fmt.Errorf("%w: %q: %w", session.ErrNotFound, sessionID, err)
		}
		return nil, fmt.Errorf("database error while fetching session: %w", err)
	}

	// Fetch events
	eventQuery := s.db.WithContext(ctx).
		Model(&storageEvent{}).
		Where("app_name = ?", appName).
		Where("user_id = ?", userID).
		Where("session_id = ?", sessionID)

	// Apply conditional filters from the request
	if !req.After.IsZero() {
		eventQuery = eventQuery.Where("timestamp >= ?", req.After)
	}

	// Order by timestamp DESC to get the most recent events when limiting, with
	// id as a tiebreak so the order is total.
	//
	// Without the tiebreak, events sharing a timestamp come back in whatever
	// order the engine happens to yield and the reversal below then flips them:
	// SQLite's sort is stable, so a tie is returned in reverse insertion order.
	// Timestamps are truncated to microseconds on write, so ties are ordinary
	// rather than exotic. Compaction reads this order to choose what a summary
	// stands for, and a pair that swaps between two reads means a record can
	// cover an event nothing summarized, which is that event gone from every
	// later prompt.
	//
	// The id is arbitrary as an ordering, but it is stable, and stable is what
	// callers need. adk-python orders the same way, by timestamp then id, so
	// this also removes a divergence rather than creating one.
	eventQuery = eventQuery.Order("timestamp DESC, id DESC")

	if req.NumRecentEvents > 0 {
		eventQuery = eventQuery.Limit(req.NumRecentEvents)
	}

	var storageEvents []storageEvent
	// Building eventQuery above sends nothing, so skipping Find skips the whole
	// events read.
	if !req.ExcludeEvents {
		if err := eventQuery.Find(&storageEvents).Error; err != nil {
			// This is a system failure, not a "not found"
			return nil, fmt.Errorf("database error while fetching events: %w", err)
		}
	}

	// fetch app and user states
	storageApp, err := fetchStorageAppState(s.db.WithContext(ctx), appName)
	if err != nil {
		return nil, fmt.Errorf("error on get session: %w", err)
	}
	storageUser, err := fetchStorageUserState(s.db.WithContext(ctx), appName, userID)
	if err != nil {
		return nil, fmt.Errorf("error on get session: %w", err)
	}

	responseSession, err := createSessionFromStorageSession(&foundSession)
	responseSession.state = mergeStates(storageApp.State, storageUser.State, responseSession.state)
	if err != nil {
		return nil, fmt.Errorf("failed to map storage object: %w", err)
	}

	// We fetched in DESC order to get the most recent ones (due to LIMIT).
	// Now we reverse them to be in chronological ASC order for the response.
	// Convert storage events to response events
	responseEvents := make([]*session.Event, 0, len(storageEvents))
	for i := len(storageEvents) - 1; i >= 0; i-- {
		evt, err := createEventFromStorageEvent(&storageEvents[i])
		if err != nil {
			return nil, fmt.Errorf("failed to map storage event: %w", err)
		}
		responseEvents = append(responseEvents, evt)
	}
	responseSession.events = responseEvents

	return &session.GetResponse{
		Session: responseSession,
	}, nil
}

// List retrieves sessions from the database using its appName and optional UserID
func (s *databaseService) List(ctx context.Context, req *session.ListRequest) (*session.ListResponse, error) {
	appName, userID := req.AppName, req.UserID
	if appName == "" {
		return nil, fmt.Errorf("app_name is required, got app_name: %q", req.AppName)
	}

	var foundSessions []storageSession
	listQuery := s.db.WithContext(ctx).
		Where(&storageSession{
			AppName: appName,
		})

	if userID != "" {
		listQuery = listQuery.Where(&storageSession{
			UserID: userID,
		})
	}

	err := listQuery.Find(&foundSessions).Error
	if err != nil {
		// Specifically check if the error is "record not found".
		if errors.Is(err, gorm.ErrRecordNotFound) {
			// This is not a system failure. The record simply doesn't exist.
			return &session.ListResponse{
				Sessions: make([]session.Session, 0),
			}, nil
		}
		// For any other error (e.g., connection lost), return it as a system error.
		return nil, fmt.Errorf("database error while fetching session: %w", err)
	}

	storageApp, err := fetchStorageAppState(s.db.WithContext(ctx), appName)
	if err != nil {
		return nil, fmt.Errorf("error on list sessions: %w", err)
	}

	var userStates map[string]*storageUserState
	if userID != "" {
		userState, err := fetchStorageUserState(s.db.WithContext(ctx), appName, userID)
		if err != nil {
			return nil, fmt.Errorf("error on list sessions: %w", err)
		}
		userStates = map[string]*storageUserState{userID: userState}
	} else {
		userStates, err = fetchAllAppStorageUserState(s.db.WithContext(ctx), appName)
		if err != nil {
			return nil, fmt.Errorf("error on list sessions: %w", err)
		}
	}

	// Sort here rather than with ORDER BY. SQLite stores update_time as RFC 3339
	// text with the value's own offset, so it would compare text, not instants,
	// for rows written in different zones.
	slices.SortStableFunc(foundSessions, func(a, b storageSession) int {
		return cmp.Or(
			a.UpdateTime.Compare(b.UpdateTime),
			strings.Compare(a.UserID, b.UserID),
			strings.Compare(a.ID, b.ID),
		)
	})

	// Create response sessions, transform the storageSessions into
	responseSessions := make([]session.Session, 0, len(foundSessions))
	for _, storage := range foundSessions {
		sess, err := createSessionFromStorageSession(&storage)
		if err != nil {
			// If we encounter a single mapping error, we fail the whole request.
			return nil, fmt.Errorf("failed to map storage object for session %s: %w", storage.ID, err)
		}

		userState, ok := userStates[sess.UserID()]
		if !ok {
			userState = &storageUserState{AppName: appName, UserID: userID, State: make(map[string]any)}
		}
		sess.state = mergeStates(storageApp.State, userState.State, sess.state)
		responseSessions = append(responseSessions, sess)
	}

	return &session.ListResponse{
		Sessions: responseSessions,
	}, nil
}

// Delete, deletes a session given a specific id returning error on failure, implements session.Service
func (s *databaseService) Delete(ctx context.Context, req *session.DeleteRequest) error {
	appName, userID, sessionID := req.AppName, req.UserID, req.SessionID
	if appName == "" || userID == "" || sessionID == "" {
		return fmt.Errorf("app_name, user_id, session_id are required, got app_name: %q, user_id: %q, session_id: %q", appName, userID, sessionID)
	}

	return s.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		// Delete the events explicitly instead of relying on the ON DELETE
		// CASCADE foreign key: SQLite enforces foreign keys only when the
		// connection enables them, and without it the session row goes and its
		// events stay behind.
		if err := tx.Where(&storageEvent{
			AppName:   req.AppName,
			UserID:    req.UserID,
			SessionID: req.SessionID,
		}).Delete(&storageEvent{}).Error; err != nil {
			return fmt.Errorf("database error during session events deletion: %w", err)
		}

		target := &storageSession{}

		result := tx.Where(&storageSession{
			AppName: req.AppName,
			UserID:  req.UserID,
			ID:      req.SessionID,
		}).Delete(target)

		if result.Error != nil {
			return fmt.Errorf("database error during session deletion: %w", result.Error)
		}

		return nil // Returning nil commits the transaction
	})
}

func (s *databaseService) AppendEvent(ctx context.Context, curSession session.Session, event *session.Event) error {
	if curSession == nil {
		return fmt.Errorf("session is nil")
	}
	if event == nil {
		return fmt.Errorf("event is nil")
	}
	// ignore partial events
	if event.Partial {
		return nil
	}
	// A stored request that does not decode would fail every later read of
	// the session. Checked before the local session takes the event.
	if err := sessionutils.CheckRequestedAuthConfigs(event.Actions.RequestedAuthConfigs); err != nil {
		return fmt.Errorf("cannot append event: %w", err)
	}
	// Give the event an identity if it arrived without one, matching the
	// in-memory service. An event built as a struct literal by an agent or a
	// tool never passes through session.NewEvent, and anything that identifies
	// events by ID cannot tell two ID-less events apart.
	if event.ID == "" {
		event.ID = platform.NewUUID(ctx)
	}
	if event.Timestamp.IsZero() {
		event.Timestamp = platform.Now(ctx).UTC()
	}

	// Truncate timestamp to microsecond precision to match database precision and prevent rounding errors.
	event.Timestamp = event.Timestamp.Truncate(time.Microsecond)

	sess, ok := curSession.(*localSession)
	if !ok {
		return fmt.Errorf("unexpected session type %T", sess)
	}
	// Like adk-python, keep temporary state local even if persistence fails.
	sess.mu.Lock()
	if sess.appendGate == nil {
		sess.appendGate = make(chan struct{}, 1)
	}
	appendGate := sess.appendGate
	for key, value := range event.Actions.StateDelta {
		if strings.HasPrefix(key, session.KeyPrefixTemp) {
			sess.state[key] = value
		}
	}
	sess.mu.Unlock()

	select {
	case appendGate <- struct{}{}:
		defer func() { <-appendGate }()
	case <-ctx.Done():
		return ctx.Err()
	}

	event = trimTempDeltaState(event)
	// Publish persistent state, history and update time only after Commit succeeds.
	if err := s.applyEvent(ctx, sess, event); err != nil {
		return err
	}

	return sess.appendEvent(event)
}

// applyEvent fetches the session, validates it, applies state changes from an
// event, and saves the event atomically.
func (s *databaseService) applyEvent(ctx context.Context, sess *localSession, event *session.Event) error {
	// Wrap database operations in a single transaction.
	err := s.db.WithContext(ctx).Transaction(func(tx *gorm.DB) error {
		// Fetch the session object from storage. Its state is decoded with
		// numbers kept exact, because the row is saved again on every append,
		// even when the event has no session state delta. Otherwise the
		// rewrite rounds integers above 2^53 in keys the event does not touch.
		storageSess, err := fetchExactStorageSession(tx, sess)
		if err != nil {
			if errors.Is(err, gorm.ErrRecordNotFound) {
				return fmt.Errorf("%w: %q, cannot apply event: %w", session.ErrNotFound, sess.ID(), err)
			}
			return fmt.Errorf("failed to get session: %w", err)
		}

		// Ensure the session object is not stale.
		// We use UnixMicro() for microsecond-level precision, matching the Python code.
		storageUpdateTime := storageSess.UpdateTime.UnixMicro()
		sessionUpdateTime := sess.LastUpdateTime().UnixMicro()
		if storageUpdateTime > sessionUpdateTime {
			return fmt.Errorf(
				"stale session error: last update time from request (%s) is older than in database (%s)",
				time.UnixMicro(sessionUpdateTime).Format(time.RFC3339Nano),
				time.UnixMicro(storageUpdateTime).Format(time.RFC3339Nano),
			)
		}

		appDelta, userDelta, sessionDelta := extractStateDeltas(event.Actions.StateDelta)

		// App and user state are shared with other sessions and written back
		// whole, so lock their rows before reading them when this event changes
		// them. Otherwise a concurrent append from another session reads the
		// same row and the later write drops the earlier one's keys. This
		// matches adk-python, which locks these rows FOR UPDATE.
		//
		// Lock and read the app row before touching the user row. Create
		// writes app then user, and inserting the user row first would hold
		// it while waiting for an app row lock that Create holds, so the two
		// could deadlock.
		appTx := tx
		if len(appDelta) > 0 {
			if appTx, err = lockStateRow(tx, &storageAppState{AppName: sess.AppName(), State: map[string]any{}, UpdateTime: event.Timestamp}); err != nil {
				return fmt.Errorf("failed to lock app state: %w", err)
			}
		}
		// App and user rows that are written back are read with numbers kept
		// exact, as the session row is. See exactStateMap.
		var storageApp *storageAppState
		if len(appDelta) > 0 {
			storageApp, err = fetchExactStorageAppState(appTx, sess.AppName())
		} else {
			storageApp, err = fetchStorageAppState(appTx, sess.AppName())
		}
		if err != nil {
			return err
		}

		userTx := tx
		if len(userDelta) > 0 {
			if userTx, err = lockStateRow(tx, &storageUserState{AppName: sess.AppName(), UserID: sess.UserID(), State: map[string]any{}, UpdateTime: event.Timestamp}); err != nil {
				return fmt.Errorf("failed to lock user state: %w", err)
			}
		}
		var storageUser *storageUserState
		if len(userDelta) > 0 {
			storageUser, err = fetchExactStorageUserState(userTx, sess.AppName(), sess.UserID())
		} else {
			storageUser, err = fetchStorageUserState(userTx, sess.AppName(), sess.UserID())
		}
		if err != nil {
			return err
		}

		// Merge state deltas and update the storage objects.
		// GORM's .Save() method will correctly perform an INSERT or UPDATE.
		if len(appDelta) > 0 {
			maps.Copy(storageApp.State, appDelta)
			// Maintain UpdateTime explicitly (see Create): an unset time.Time
			// serializes to a zero datetime that MySQL rejects under strict mode.
			storageApp.UpdateTime = event.Timestamp
			if err := tx.Save(&storageApp).Error; err != nil {
				return fmt.Errorf("failed to save app state: %w", err)
			}
		}
		if len(userDelta) > 0 {
			maps.Copy(storageUser.State, userDelta)
			storageUser.UpdateTime = event.Timestamp
			if err := tx.Save(&storageUser).Error; err != nil {
				return fmt.Errorf("failed to save user state: %w", err)
			}
		}
		if len(sessionDelta) > 0 {
			maps.Copy(storageSess.State, sessionDelta)
			// The session state update will be saved along with the event timestamp update.
		}

		// Create the new event record in the database.
		storageEv, err := createStorageEvent(sess, event)
		if err != nil {
			return fmt.Errorf("failed to map event to storage model: %w", err)
		}
		if err := tx.Create(storageEv).Error; err != nil {
			return fmt.Errorf("failed to save event: %w", err)
		}

		storageSess.UpdateTime = event.Timestamp
		// Save the session to update its state and UpdateTime.
		if err := tx.Save(&storageSess).Error; err != nil {
			return fmt.Errorf("failed to save session state: %w", err)
		}

		return nil // Returning nil commits the transaction.
	})

	return err
}

// lockStateRow makes sure the state row exists and returns tx set to read it
// FOR UPDATE. A missing row is inserted empty first, since FOR UPDATE cannot
// lock a row that does not exist yet, and a concurrent insert of the same row
// is ignored. SQLite ignores the locking clause; it serializes writers anyway.
func lockStateRow(tx *gorm.DB, emptyRow any) (*gorm.DB, error) {
	if err := tx.Clauses(clause.OnConflict{DoNothing: true}).Create(emptyRow).Error; err != nil {
		return nil, err
	}
	return tx.Clauses(clause.Locking{Strength: clause.LockingStrengthUpdate}), nil
}

// fetchExactStorageSession reads sess's row as applyEvent did before,
// but decodes its state with numbers kept as json.Number. See exactStateMap.
func fetchExactStorageSession(tx *gorm.DB, sess *localSession) (storageSession, error) {
	var exact exactStorageSession
	err := tx.Where(&storageSession{AppName: sess.AppName(), UserID: sess.UserID(), ID: sess.ID()}).
		First(&exact).Error
	if err != nil {
		// Returned as is, so applyEvent reports a missing row as it did before.
		return storageSession{}, err
	}
	return storageSession{
		AppName:    exact.AppName,
		UserID:     exact.UserID,
		ID:         exact.ID,
		State:      stateMap(exact.State),
		CreateTime: exact.CreateTime,
		UpdateTime: exact.UpdateTime,
	}, nil
}

// fetchExactStorageAppState is fetchStorageAppState with the state decoded by
// exactStateMap. See exactStateMap.
func fetchExactStorageAppState(tx *gorm.DB, appName string) (*storageAppState, error) {
	var exact exactStorageAppState
	if err := tx.First(&exact, "app_name = ?", appName).Error; err != nil {
		if !errors.Is(err, gorm.ErrRecordNotFound) {
			return nil, fmt.Errorf("failed to fetch app state: %w", err)
		}
		return &storageAppState{AppName: appName, State: make(map[string]any)}, nil
	}
	return &storageAppState{
		AppName:    exact.AppName,
		State:      stateMap(exact.State),
		UpdateTime: exact.UpdateTime,
	}, nil
}

// fetchExactStorageUserState is fetchStorageUserState with the state decoded by
// exactStateMap. See exactStateMap.
func fetchExactStorageUserState(tx *gorm.DB, appName, userID string) (*storageUserState, error) {
	var exact exactStorageUserState
	if err := tx.First(&exact, "app_name = ? AND user_id = ?", appName, userID).Error; err != nil {
		if !errors.Is(err, gorm.ErrRecordNotFound) {
			return nil, fmt.Errorf("failed to fetch user state: %w", err)
		}
		return &storageUserState{AppName: appName, UserID: userID, State: make(map[string]any)}, nil
	}
	return &storageUserState{
		AppName:    exact.AppName,
		UserID:     exact.UserID,
		State:      stateMap(exact.State),
		UpdateTime: exact.UpdateTime,
	}, nil
}

// stateNumbersAsFloat64 returns a copy of m in which every json.Number, nested
// ones included, is replaced by the float64 that json.Unmarshal would decode.
// Other values are kept as they are.
func stateNumbersAsFloat64(m stateMap) stateMap {
	out := make(stateMap, len(m))
	for k, v := range m {
		out[k] = numberAsFloat64(v)
	}
	return out
}

func numberAsFloat64(v any) any {
	switch x := v.(type) {
	case json.Number:
		f, _ := x.Float64()
		return f
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, e := range x {
			out[k] = numberAsFloat64(e)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = numberAsFloat64(e)
		}
		return out
	default:
		return v
	}
}

func fetchStorageAppState(tx *gorm.DB, appName string) (*storageAppState, error) {
	var storageApp storageAppState
	if err := tx.First(&storageApp, "app_name = ?", appName).Error; err != nil {
		if !errors.Is(err, gorm.ErrRecordNotFound) {
			return nil, fmt.Errorf("failed to fetch app state: %w", err)
		}
		// If not found, initialize a new object to be created later.
		storageApp = storageAppState{AppName: appName, State: make(map[string]any)}
	}
	return &storageApp, nil
}

func fetchStorageUserState(tx *gorm.DB, appName, userID string) (*storageUserState, error) {
	var storageUser storageUserState
	if err := tx.First(&storageUser, "app_name = ? AND user_id = ?", appName, userID).Error; err != nil {
		if !errors.Is(err, gorm.ErrRecordNotFound) {
			return nil, fmt.Errorf("failed to fetch user state: %w", err)
		}
		// If not found, initialize a new object.
		storageUser = storageUserState{AppName: appName, UserID: userID, State: make(map[string]any)}
	}
	return &storageUser, nil
}

func fetchAllAppStorageUserState(tx *gorm.DB, appName string) (map[string]*storageUserState, error) {
	var storageUserStates []storageUserState

	if err := tx.Find(&storageUserStates, "app_name = ?", appName).Error; err != nil {
		if !errors.Is(err, gorm.ErrRecordNotFound) {
			return nil, fmt.Errorf("failed to fetch user states: %w", err)
		}
		return make(map[string]*storageUserState), nil
	}
	statesByUserId := make(map[string]*storageUserState, len(storageUserStates))
	for _, storageUserState := range storageUserStates {
		statesByUserId[storageUserState.UserID] = &storageUserState
	}
	return statesByUserId, nil
}

// extractStateDeltas splits a single state delta map into three separate maps
// for app, user, and session states based on key prefixes.
// Temporary keys (starting with session.KeyPrefixTemp) are ignored.
func extractStateDeltas(delta map[string]any) (
	appStateDelta, userStateDelta, sessionStateDelta map[string]any,
) {
	// Initialize the maps to be returned.
	appStateDelta = make(map[string]any)
	userStateDelta = make(map[string]any)
	sessionStateDelta = make(map[string]any)

	if delta == nil {
		return appStateDelta, userStateDelta, sessionStateDelta
	}

	for key, value := range delta {
		if cleanKey, found := strings.CutPrefix(key, session.KeyPrefixApp); found {
			appStateDelta[cleanKey] = value
		} else if cleanKey, found := strings.CutPrefix(key, session.KeyPrefixUser); found {
			userStateDelta[cleanKey] = value
		} else if !strings.HasPrefix(key, session.KeyPrefixTemp) {
			// This key belongs to the session state, as long as it's not temporary.
			sessionStateDelta[key] = value
		}
	}
	return appStateDelta, userStateDelta, sessionStateDelta
}

// mergeStates combines app, user, and session state maps into a single map
// for client-side responses, adding the appropriate prefixes back.
func mergeStates(appState, userState, sessionState map[string]any) map[string]any {
	// Pre-allocate map capacity for efficiency.
	totalSize := len(appState) + len(userState) + len(sessionState)
	mergedState := make(map[string]any, totalSize)

	// In Go, we create a new map and copy key-value pairs. This is equivalent
	// to the goal of Python's copy.deepcopy() in this context, which is to
	// avoid modifying the original sessionState map.
	maps.Copy(mergedState, sessionState)

	for key, value := range appState {
		mergedState[session.KeyPrefixApp+key] = value
	}

	for key, value := range userState {
		mergedState[session.KeyPrefixUser+key] = value
	}

	return mergedState
}
