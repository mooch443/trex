---
name: trex-pre-commit-review
description: Perform an exhaustive pre-commit review of staged TRex and Commons changes when requested, including topic-by-topic investigation and reachable GUI or CLI checks.
---

# Review staged TRex and Commons changes

1. Inspect both Git indexes and both worktrees. Record the initial state, including the parent’s submodule pointer. Review Commons first. Finish that review before starting the TRex review. If the request covers just one repository, review that repository.
2. For each repository, have one worker map the complete staged diff into distinct topics. Include affected entry points, tests, and files so every staged hunk has an owner. Give each topic to an agent to research in parallel. Queue extra topics as slots become available.
3. For each candidate defect, trace a plausible sequence from a GUI action or command-line invocation to an observable result. Compare with HEAD, intended behavior, and existing assertions. Reproduce with disposable project-local inputs and the prepared Debug binaries when authorized. Identify stale or missing binaries, fixtures, and platform-specific checks explicitly.
4. Exercise affected GUI flows in the real window, including the next operation that consumes a changed value. Read back committed fields and compare displayed destinations with actual artifacts. Use the existing GUI release cases and fixtures where relevant. Keep records sufficient to repeat failures.
5. For recording paths, map each applicable rule in docs/path-resolution.md to a named PathTable case or other precise assertion. Check the reverse direction too. Look for tests that pass despite a broken user workflow, expectations that contradict the rules, and meaningful missing cases. Follow the active repository instructions for test changes.
6. Reconcile overlapping findings and report user impact, reproduction, location, and verification state. Apply only fixes authorized for this review. When micro-fixes are allowed, keep each under ten changed lines and reproduce first. When diff minimization is authorized, restore exact HEAD wording or code only where behavior, performance, and user work are preserved. Keep unrelated work and staging intact.
7. Report confirmed defects first, followed by coverage gaps, applied changes, and checks actually run. Distinguish binary observations from source review and identify any rebuild needed to verify edits. A request to review before committing grants review scope only. Leave the commit decision to the user. Assess whether to proceed or hold only when the user explicitly asks.
