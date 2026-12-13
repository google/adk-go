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
	"sync"
	"time"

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

// bqSession is a BigQuery session and the anonymous dataset that holds its
// temporary tables and models.
type bqSession struct {
	id      string
	dataset datasetRef
}

type datasetRef struct {
	ProjectID, DatasetID string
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

func sessionKeyOf(ctx agent.Context, projectID string) sessionKey {
	return sessionKey{app: ctx.AppName(), user: ctx.UserID(), session: ctx.SessionID(), project: projectID}
}

// sessionCache remembers BigQuery sessions here rather than in session state,
// as adk-python does, because the caller can write state: a session taken
// from there could be one created for someone else, and would decide which
// dataset writes are allowed to.
type sessionCache struct {
	mu       sync.Mutex
	sessions map[sessionKey]*cachedSession
	// order holds the keys least recently used first, for eviction.
	order []sessionKey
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
		c.order = c.order[1:]
	}
	return s
}

// session returns the BigQuery session of the call's ADK session in project
// projectID, creating it with a dry run on first use.
func (b *bigQuery) session(ctx agent.Context, project, projectID string, labels map[string]string) (*bqSession, error) {
	key := sessionKeyOf(ctx, projectID)
	if bs := b.sessions.get(key); bs != nil {
		return bs, nil
	}
	job, err := b.dryRun(ctx, project, projectID, "SELECT 1", labels, map[string]any{"createSession": true})
	if err != nil {
		return nil, err
	}
	stats, _ := job["statistics"].(map[string]any)
	info, _ := stats["sessionInfo"].(map[string]any)
	id, _ := info["sessionId"].(string)
	bs := &bqSession{id: id, dataset: destinationDataset(job)}
	if bs.id == "" || bs.dataset.DatasetID == "" {
		return nil, errors.New("BigQuery did not return the session it was asked to create, or its dataset")
	}
	return b.sessions.add(key, bs), nil
}

// destinationDataset returns the dataset of
// configuration.query.destinationTable of a job resource.
func destinationDataset(job map[string]any) datasetRef {
	conf, _ := job["configuration"].(map[string]any)
	query, _ := conf["query"].(map[string]any)
	table, _ := query["destinationTable"].(map[string]any)
	project, _ := table["projectId"].(string)
	dataset, _ := table["datasetId"].(string)
	return datasetRef{ProjectID: project, DatasetID: dataset}
}
