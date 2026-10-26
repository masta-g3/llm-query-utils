# Central model identity — execution evidence

## Completed

- [x] Baseline: 32 passed, 2 explicit-database tests skipped.
- [x] Added explicit reporting aliases for `openai-codex/gpt-6.1-sol`, `openai-codex/gpt-6-sol`, and `claude-bridge/claude-opus-5-5`.
- [x] Shared `insert_usage_rows` now stores the canonical `model_name`, exact `original_model_name`, and recorded `provider`. The 16-field caller contract, query routing, pricing, UUID replay behavior, and transaction ownership stay unchanged. Unknown aliases remain unchanged; providers are not inferred for bare names.
- [x] Added additive schema migration and dry-run-first `backfill-model-identity` command to the existing consolidation tool.
- [x] Tested historical backfill, preservation of existing metadata and unknown models, idempotency, Python callback persistence, and Pi rollback/retry with real disposable PostgreSQL.
- [x] Backed up live table and successfully restored the complete backup into a disposable local database.
- [x] Rehearsed the migration against the restored production data before applying it live.
- [x] Applied migration 002 through the documented `ssh hetzner` / `sudo -u postgres psql` owner path, before changing the live editable writer. The earlier APP_DB permission failure rolled back without a change.
- [x] Backfilled live aliases in one transaction with a bounded lock/statement timeout and aggregate-invariant checks.
- [x] Verified live API model grouping and SQL reconciliation. No homepage code change or deployment was needed.
- [x] Verified the actual Python interpreters for dailies, paper workflows, social workflows, sentiment/engine, and the installed Pi logger all import the updated source from `/Users/manager/Code/llm-query-utils/src/llm_query_utils/usage_db.py`.

## Live data verification

The backfill updated exactly 44,016 rows:

| Original identifier | Rows |
|---|---:|
| claude-bridge/claude-opus-5-5 | 10,322 |
| openai-codex/gpt-6.1-sol | 31,527 |
| openai-codex/gpt-6-sol | 2,167 |

Before and after the live transaction:

- Rows: 1,606,751
- Verified-cost rows: 1,545,255
- Recorded cost: 6799.120858980000070232220
- Prompt tokens: 3,574,368,808
- Completion tokens: 630,069,216
- Cache-read tokens: 3,924,020,352
- Cache-write tokens: 183,319,160
- Reasoning tokens: 30,451,187

A subsequent backfill preview matched zero rows. All 44,016 changed rows retain their exact original identifier and provider. Historical bare names remain unchanged and their provider is unknown.

`https://mg3.dev/api/costs?days=7` returned no known prefixed aliases. Its exact returned time window and existing noise filters reconciled to SQL: 85,601 calls, $962.41 (display-rounded; numeric reconciliation tolerance 1e-6).

No paid LLM calls or posting/collection jobs were triggered. No jobs were restarted. Fresh interpreter imports use the new writer; already-running Python processes keep previously imported code until their next normal process boundary. Natural post-release usage from every application was not forced or observed during this execution.

## Backup

Private backup (not in Git):

`/Users/manager/.local/state/llm-query-utils/backups/20261026T044502Z-model-identity/usage.dump`

- Size: 61,079,553 bytes
- SHA-256: `29dbd33644ade6f89eed47e81999c81bc4bcec8ea75163714132dcc4d091d037`
- Directory mode 0700; backup mode 0600.
- PostgreSQL 16 `pg_restore --exit-on-error` completed successfully; restored row count was 1,606,751.
- Keep this backup. Do not restore over newer usage. Identity reversal can use the preserved original names without replacing newer events.

## Tests

With explicit disposable local `USAGE_POSTGRES_TEST_DSN` and `USAGE_MIGRATION_TEST_DSN`:

`uv run --no-sync pytest -q tests`

**131 passed, 6 skipped.** Skips are opt-in live LLM regressions. Existing LiteLLM Python deprecation warnings remain.

## Review

Code critic inspected all nine implementation/test files and found no actionable issues. No implementation changes were needed. Its forced bundled-only LiteLLM pricing override caused an unchanged Claude pricing test to fail; the normal environment does not reproduce that failure.

Final review verification: `uv run --no-sync pytest -q tests` with a fresh disposable PostgreSQL instance: **131 passed, 6 skipped**. `git diff --check` passed. The temporary review database was stopped and deleted. No production writes occurred during review.

## Reflection candidates

- Bare `pytest -q` recursively collects tests from an existing nested worktree and fails with duplicate-module import errors. Explicit `pytest -q tests` passes. No worktree or pytest configuration was changed.
- Resolved during reflection: README.md and docs/USAGE_LOGGING.md now describe schema prerequisites, canonical identity, backfill commands, and migration order. Docs critic and diff checks passed.
- New aliases require explicit entries in `usage_models.MODEL_ALIASES`; arbitrary prefix stripping is intentionally unsupported.

The disposable PostgreSQL server was stopped and its temporary data, including the restored production copy, were deleted. The protected backup remains. `git diff --check` passed.

Existing unrelated `features.yaml`, `.DS_Store`, planning files, and homepage changes were left untouched. This was an untracked task with no implementation plan to archive or feature status to close.
