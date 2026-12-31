**Please ensure you have read the [contribution guide](https://github.com/google/adk-go/blob/main/CONTRIBUTING.md) before creating a pull request.** For guidance on filling in these fields, see [Pull request description](https://github.com/google/adk-go/blob/main/CONTRIBUTING.md#pull-request-description).

### Linked issue

Required for everything except small documentation and typo fixes. If no issue
exists yet, please open one first.

- Closes: #_issue_number_
- Related: #_issue_number_

### Problem

_Explain why this change is needed in plain words, without Go identifiers or
implementation details: which part of ADK it belongs to, who runs into the
problem, in what situation, and what goes wrong or is missing today._

### Usage example

_Tell one real user scenario as a short story in plain words (no code): who is
building what, what they do, what happens today, and what happens with this
PR._

### Solution

_Explain what changed in plain words first, then name the new or changed types
and functions._

| Question | Answer |
| --- | --- |
| Is it core? | _Yes or no, and which users or features it reaches (for example, every agent or session vs. an optional component)._ |
| Breaks code at compile time? | _Yes or no. If yes, state what stops building and why._ |
| Changes behavior at runtime? | _Yes or no for existing callers whose code still builds. If yes, point to Behavior change below._ |
| Depends on what? | _Other ADK components, features, or unmerged pull requests this change relies on, or "Nothing"._ |

### Prompt

_If you used a coding agent, paste the initial prompt you wrote for it inside
the code block below (without secrets or private data). Delete this section if
you did not use a coding agent or do not have the prompt._

````text
````

### Behavior change

**What behaves differently for someone already on the current release?**

_For each change, state what an existing user sees today, what they see after
upgrading, and the test that shows it. Bug fixes count: a fix that alters an
observable result is still a behavior change. Write "Nothing" with one sentence
on why if nothing changes._

### Testing Plan

_Describe what you ran and the results. Required for all PRs that are not small
documentation or typo fixes._

**Unit Tests:**

- [ ] All unit tests pass locally.

_Summarize the `go test` commands run and their results._

**With your source change reverted and your tests kept, which test fails?**

_Name the test and what it reports. For a new feature, this can be a test that
does not build without the change. For a behavior-preserving refactor, state
that existing tests stay green. Otherwise, if nothing fails, the tests do not
yet cover the change._

**Manual End-to-End (E2E) Tests:**

_Where applicable, provide setup instructions, commands, logs, or screenshots
showing the change working end to end._

### Checklist

- [ ] I have read the [CONTRIBUTING.md](https://github.com/google/adk-go/blob/main/CONTRIBUTING.md) document.
- [ ] I have performed a self-review of my own code.
- [ ] I have commented my code, particularly in hard-to-understand areas.
- [ ] I have added tests that prove my fix is effective or that my feature works.
- [ ] New and existing unit tests pass locally with my changes.
- [ ] I have manually tested my changes end-to-end.
- [ ] Any dependent changes have been merged and published in downstream modules.

### Additional context

_Related pull requests and how this one fits with them, planned follow-ups, or
anything else a reviewer should know._

**Other places with the same problem:**

_For bug fixes and cleanups, list any other places in the codebase that have the
same problem and say whether this PR fixes them (write "None" and state what
you searched for if none exist). For standalone new features, write "N/A"._
