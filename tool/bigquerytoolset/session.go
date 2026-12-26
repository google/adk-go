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

package bigquerytoolset

import (
	"errors"
	"slices"
	"strings"
	"sync"
	"time"

	"golang.org/x/sync/singleflight"

	"google.golang.org/adk/v2/agent"
)

// maxRememberedSessions is how many ADK sessions the toolset remembers the
// BigQuery sessions of, as adk-python does.
const maxRememberedSessions = 1024

// BigQuery ends a session after 24 hours without a query or 7 days after it
// began. The toolset forgets a session an hour before either, since its own
// clock starts after BigQuery's and a query can run for a while.
const (
	sessionIdleLimit = 23 * time.Hour
	sessionAgeLimit  = 7*24*time.Hour - time.Hour
)

// sessionTable is the temporary table whose dry run creates a session. The
// dry run names the table without creating it.
const sessionTable = "adk_session"

// bqSession is a BigQuery session.
type bqSession struct {
	id string
	// tempTables is where the session's temporary tables and models live. The
	// dataset is shared by every session of the same credentials, and only the
	// prefix BigQuery puts on the table id, kept in TableID, is the session's.
	tempTables tableRef
	// mu is held while a statement runs, because BigQuery rejects concurrent
	// queries in a session and the tool calls of a turn run concurrently.
	mu sync.Mutex
}

type tableRef struct {
	ProjectID, DatasetID, TableID string
}

// owns reports whether t is a temporary table or model of s.
func (s *bqSession) owns(t tableRef) bool {
	return t.ProjectID == s.tempTables.ProjectID && t.DatasetID == s.tempTables.DatasetID &&
		strings.HasPrefix(t.TableID, s.tempTables.TableID)
}

// queryOptions returns the request fields that run a query in s, or none
// when s is nil.
func (s *bqSession) queryOptions() map[string]any {
	if s == nil {
		return nil
	}
	return map[string]any{"connectionProperties": []map[string]string{{"key": "session_id", "value": s.id}}}
}

// sessionKey identifies the BigQuery session of an ADK session in a project.
// adk-python leaves the project out, and so runs a query in one project in a
// session created in another.
type sessionKey struct {
	app, user, session, project string
}

func (k sessionKey) String() string {
	return k.app + "\x00" + k.user + "\x00" + k.session + "\x00" + k.project
}

func sessionKeyOf(ctx agent.Context, projectID string) sessionKey {
	return sessionKey{app: ctx.AppName(), user: ctx.UserID(), session: ctx.SessionID(), project: projectID}
}

// sessionCache remembers BigQuery sessions here rather than in session state,
// as adk-python does, because the caller can write state: a session taken
// from there could be one created for someone else, and would decide which
// tables writes are allowed to.
type sessionCache struct {
	mu       sync.Mutex
	sessions map[sessionKey]*cachedSession
	// order holds the keys least recently used first, for eviction.
	order []sessionKey
	// creates deduplicates concurrent first calls of one ADK session, so
	// they share one BigQuery session instead of each creating one.
	creates singleflight.Group
	// now is time.Now, or a fake clock in tests.
	now func() time.Time
}

type cachedSession struct {
	s             *bqSession
	created, used time.Time
}

func (c *sessionCache) clock() time.Time {
	if c.now != nil {
		return c.now()
	}
	return time.Now()
}

// get returns the session of k, or nil when there is none or BigQuery may
// have ended it. It leaves the idle time to touch, so a session BigQuery
// ended early is not kept alive by calls that only fail in it.
func (c *sessionCache) get(k sessionKey) *bqSession {
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.sessions[k]
	if !ok {
		return nil
	}
	c.order = slices.DeleteFunc(c.order, func(o sessionKey) bool { return o == k })
	now := c.clock()
	if now.Sub(e.used) >= sessionIdleLimit || now.Sub(e.created) >= sessionAgeLimit {
		delete(c.sessions, k)
		return nil
	}
	c.order = append(c.order, k)
	return e.s
}

// touch resets the idle time of s, the session of k, after a query ran in it.
func (c *sessionCache) touch(k sessionKey, s *bqSession) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.sessions[k]; ok && e.s == s {
		e.used = c.clock()
	}
}

// add remembers s for k and returns the session kept for k, which is the one
// already there if a concurrent call added one first.
func (c *sessionCache) add(k sessionKey, s *bqSession) *bqSession {
	c.mu.Lock()
	defer c.mu.Unlock()
	if old, ok := c.sessions[k]; ok {
		return old.s
	}
	if c.sessions == nil {
		c.sessions = map[sessionKey]*cachedSession{}
	}
	now := c.clock()
	c.sessions[k] = &cachedSession{s: s, created: now, used: now}
	c.order = append(c.order, k)
	if len(c.order) > maxRememberedSessions {
		delete(c.sessions, c.order[0])
		c.order = slices.Delete(c.order, 0, 1)
	}
	return s
}

// session returns the BigQuery session of the call's ADK session in project
// projectID, creating it with a dry run on first use. Concurrent first calls
// of the same ADK session wait for the one creation in flight, so they share
// one BigQuery session instead of creating one per caller.
func (b *bigQuery) session(ctx agent.Context, project, projectID string, labels map[string]string) (*bqSession, error) {
	key := sessionKeyOf(ctx, projectID)
	if bs := b.sessions.get(key); bs != nil {
		return bs, nil
	}
	ch := b.sessions.creates.DoChan(key.String(), func() (any, error) {
		// Another caller may have finished creating and caching the session
		// between the get above and this callback starting.
		if bs := b.sessions.get(key); bs != nil {
			return bs, nil
		}
		s, err := b.createSession(ctx, project, projectID, labels)
		if err != nil {
			return nil, err
		}
		return b.sessions.add(key, s), nil
	})
	select {
	case res := <-ch:
		if res.Err != nil {
			return nil, res.Err
		}
		return res.Val.(*bqSession), nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// createSession creates a BigQuery session with a dry run.
func (b *bigQuery) createSession(ctx agent.Context, project, projectID string, labels map[string]string) (*bqSession, error) {
	job, err := b.dryRun(ctx, project, projectID, "CREATE TEMP TABLE "+sessionTable+" (x INT64)", labels, map[string]any{"createSession": true})
	if err != nil {
		return nil, err
	}
	stats, _ := job["statistics"].(map[string]any)
	info, _ := stats["sessionInfo"].(map[string]any)
	id, _ := info["sessionId"].(string)
	temp := destinationTable(job)
	prefix, ok := strings.CutSuffix(temp.TableID, sessionTable)
	if id == "" || temp.ProjectID == "" || temp.DatasetID == "" || !ok || prefix == "" {
		return nil, errors.New("BigQuery did not return the session it was asked to create, or where its temporary tables are")
	}
	temp.TableID = prefix
	return &bqSession{id: id, tempTables: temp}, nil
}

// destinationTable returns configuration.query.destinationTable of a job
// resource.
func destinationTable(job map[string]any) tableRef {
	conf, _ := job["configuration"].(map[string]any)
	query, _ := conf["query"].(map[string]any)
	table, _ := query["destinationTable"].(map[string]any)
	project, _ := table["projectId"].(string)
	dataset, _ := table["datasetId"].(string)
	id, _ := table["tableId"].(string)
	return tableRef{ProjectID: project, DatasetID: dataset, TableID: id}
}
