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

package openapitoolset

import (
	"errors"
	"fmt"
)

// The limits on what reading a spec may produce, so that a small spec from
// an untrusted source cannot exhaust memory or time. A spec is small next to
// what it can expand to, or cost, in five ways:
//
//   - The YAML decoder kin-openapi uses builds a separate copy of the anchored
//     node for every alias it meets. Anchors that each alias the one before
//     nine times expand under a kilobyte to hundreds of millions of nodes, and
//     a long string aliased many times expands to gigabytes in a few nodes.
//     The decoder's own alias limit is a ratio of aliases to nodes, which both
//     shapes stay far below, so the aliases are measured before the spec is
//     decoded.
//   - A schema reached through several references is copied into the
//     declaration once for each, so a few kilobytes of schemas that each refer
//     to the next twice expand to 2^depth copies.
//   - Every argument is inlined on its own, so many arguments that refer to one
//     large schema hold it many times over, and a node that carries a long
//     description weighs more than its count.
//   - kin-openapi decodes untyped data, such as an extension, an example or a
//     default, into a schema anew for every $ref that points into it, so
//     $refs into such data that each refer to the next twice cost 2^depth
//     decodes: 14 levels in 1.3 KB take a second. A $ref that is followed
//     must therefore point at typed data, which the loader has already
//     decoded and shares: a whole component, or a value inside one such as a
//     schema's property or a path's parameter. A $ref that ends in untyped
//     data is refused before the spec is decoded, while one written inside
//     untyped data, which nothing follows, is not checked. Real specs refer
//     to both whole components and values inside them.
//   - kin-openapi's decoding is quadratic in nesting depth, so a 50 KB spec
//     nested 1,000 levels deep takes seconds. The depth is checked before the
//     spec is decoded, against [maxDepth].
//
// Nodes and bytes are both counted, since either alone can be kept small while
// the other grows. Real specs stay far below every limit: the Stripe spec's
// 612 tools hold 17,133 schema nodes and about 1.8 MB of declarations, the
// GitHub spec's 1,307 tools 7,855 nodes and about 1.9 MB, and no argument of
// either exceeds 700 nodes. adk-python has none of these limits.
//
// The limits are carried by a [specLimits], made once for each spec or tool.

// amount is a number of nodes and of bytes: a limit, what is left of one, or
// what an expansion produces.
type amount struct {
	nodes, bytes int
}

var (
	// aliasLimit is what expanding a YAML spec's aliases may add: nodes, and
	// bytes of keys and scalar values.
	aliasLimit = amount{nodes: 100_000, bytes: 1 << 20}
	// specLimit is what the argument schemas of a spec, or of a tool made on
	// its own, may hold together: schema nodes, and bytes of their encoded
	// keywords.
	specLimit = amount{nodes: 100_000, bytes: 16 << 20}
)

// maxDepth is how deeply a spec's objects and arrays may nest, aliases
// followed. The Stripe spec nests 26 levels, the GitHub spec 22.
const maxDepth = 64

// errSpecTooLarge is wrapped by the error of every limit.
var errSpecTooLarge = errors.New("spec too large")

// errSpecTooDeep is the error for a spec that nests deeper than maxDepth.
var errSpecTooDeep = fmt.Errorf("%w: it nests objects and arrays more than %d levels deep", errSpecTooLarge, maxDepth)

// errRefTarget is wrapped by the error for a local $ref whose target is
// untyped data.
var errRefTarget = errors.New("a $ref must not point into untyped data")

var (
	errAliasesTooLarge = fmt.Errorf("%w: its YAML aliases expand to more than %d nodes or %d bytes",
		errSpecTooLarge, aliasLimit.nodes, aliasLimit.bytes)
	errSchemasTooLarge = fmt.Errorf("%w: its argument schemas, with their references inlined, exceed %d nodes or %d bytes in total",
		errSpecTooLarge, specLimit.nodes, specLimit.bytes)
)

// budget is what is left of a limit, and the error to report once it is
// spent.
type budget struct {
	left amount
	err  error
}

// spend takes a from b, and returns b's error once more than its limit has
// been taken.
func (b *budget) spend(a amount) error {
	b.left.nodes -= a.nodes
	b.left.bytes -= a.bytes
	if b.left.nodes < 0 || b.left.bytes < 0 {
		return b.err
	}
	return nil
}

// specLimits carries every limit on reading one spec, or making one tool on
// its own, and what is left of each. One is made per spec, so the alias and
// schema budgets are shared by all of its operations. It is not safe for
// concurrent use.
type specLimits struct {
	// aliases is what the spec's YAML aliases may still add.
	aliases budget
	// schemas is what the argument schemas of all operations may still hold.
	schemas budget
}

// newSpecLimits returns every limit in full. It is the one place a limit is
// paired with its error.
func newSpecLimits() *specLimits {
	return &specLimits{
		aliases: budget{left: aliasLimit, err: errAliasesTooLarge},
		schemas: budget{left: specLimit, err: errSchemasTooLarge},
	}
}
