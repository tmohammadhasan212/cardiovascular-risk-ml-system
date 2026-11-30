# Private history and non-persistent research demo — application 2.3.0

The default application now classifies synthetic research examples without
storing requests. Private history requires server-side opt-in, a configured
operator bearer key, and explicit per-request persistence. All history endpoints
share the authorization boundary, including statistics, record lookup, deletion
and CSV export. Existing rows and database columns are preserved.

## Behavior and API migration

| Request | Default demo | Private mode without valid key | Authorized private mode |
| --- | --- | --- | --- |
| POST predict, no persist flag | Classify, no write | Classify, no write | Classify, no write |
| POST predict/batch, no persist flag | Classify, no write | Classify, no write | Classify, no write |
| Either prediction endpoint, persist=true | 403 | 401 | Classify and save |
| Any history endpoint | 403 | 401 | Read/export/delete operator workspace |

`persist` now defaults to **false** on both prediction operations. Non-persisted
responses keep `id=null`, `created_at=null`; model outputs and score semantics
are unchanged. An authorization header alone never implies consent to save.
Explicit persistence requires both `HISTORY_ENABLED=true` and a valid header:

```text
Authorization: Bearer <operator-key>
```

Keys in URLs/query parameters are not an authentication mechanism. Missing,
wrong or non-bearer credentials receive 401 with a Bearer challenge when history
is enabled. Disabled history returns 403, regardless of existing row IDs. Auth
checks precede history database dependencies and persistence inference. A
misconfigured private-mode server fails startup; the runtime guard also refuses
access if configuration is changed incorrectly in memory.

Batch inputs contain 1–20 records by default (`MAX_BATCH_SIZE`, configurable
1–100 on restart). Batch inference completes before writes begin; an authorized
persisted batch commits all rows together or rolls back all rows on failure.
Single-record persistence and existing repository callers retain their normal
commit semantics. No history data is exposed through the public analytics
endpoints, which continue to describe the fixed research release.

## Configure a private operator workspace

The ordinary quick start needs no credentials or database initialization. For
private **synthetic-data research** use, copy `.env.example` to an ignored `.env`
and explicitly enable history. Generate a high-entropy key locally:

```bash
.venv/bin/python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Set `HISTORY_ENABLED=true`, `HISTORY_API_KEY` to that generated value and
`DATABASE_URL` to the intended private database. At least 32 ASCII non-whitespace
characters are required. Never commit the key, put it in a URL, embed it in
frontend code or use the test-fixture keys outside tests. Configuration error
strings hide input values. `.env` variants, SQLite journals and conventional
private exports are excluded from Git and Docker build context.

Restart to apply settings. The existing local SQLite filename is retained for
compatibility; enabling private mode intentionally makes that database's old
rows available to the operator. Disabled mode does not erase existing data.
Retention, backups and deletion require the owner's explicit policy; no cleanup
or migration of user history happens automatically.

This is a **single-operator workspace**, not multi-user authentication or
patient-specific authorization. One configured key grants access to all stored
rows. Multi-user use requires identities, ownership checks, credential lifecycle
and database changes. The server, host administrator and authorized operator
remain trusted. This change does not certify clinical use or legal compliance.

## Browser behavior

Demo mode explains that inputs are processed for the request and not saved.
Private mode starts locked. Unlocking requires an access-key password field;
the field is immediately cleared and the key is held only in page memory.
It is not placed in localStorage, sessionStorage, cookies or URLs. Saving remains
unchecked by default and disabled until history is unlocked.

Each prediction can be explicitly saved using the checkbox. History fetches,
CSV download and deletion send the bearer header. CSV is downloaded through an
authenticated fetch, not a public export link. Lock/reload/pagehide clears the
access key, rendered history rows/statistics and save choice. Requests completing
after a lock cannot repopulate history or trigger an export. Locking does not
delete stored records or revoke the server key; restart with a rotated key to
revoke that key. A failed authorization locks the current history view.

History values are rendered as text rather than interpolated HTML; deletion
uses event listeners rather than inline handlers. The dashboard CSP permits only
same-origin scripts/connections, disallows object embeds/framing and restricts
forms/base URLs. Existing inline styles remain allowed for the established UI.
The framework's interactive API docs remain a developer tool and use their
standard external assets; no claim of a fully offline API-docs interface is made.

## Transport, errors and storage

- Browser cross-origin access defaults off. Explicit `CORS_ORIGINS` uses a JSON
  list; wildcard origins are rejected and cookie credential sharing is disabled.
  CORS is not a substitute for endpoint authentication.
- Dashboard/API responses use `Cache-Control: no-store`; responses include
  nosniff, no-referrer and frame-denial headers. This does not control screenshots,
  extensions, host-level capture or copies explicitly exported by an operator.
- Validation details omit submitted input values and context. Inference and
  unhandled API failures return generic messages. SQL parameter values are hidden
  in SQLAlchemy diagnostics. Request bodies/authorization headers are not added
  to application logs. Reverse proxies/custom logging must follow the same policy.
- Default demo startup and inference do not initialize, query or write a history
  database. A SQLAlchemy session object may be allocated, without connecting.
- Health readiness checks an actual database connection only when history is
  enabled; `database_connected=null` means no database is required. Failed
  dependencies return 503 without exception details, replacing the old hardcoded
  database success flag.

## Container configuration and validation limits

Compose publishes only `127.0.0.1:8000`, disables history by default and places
optional SQLite history in a dedicated named volume. Model artifacts are mounted
read-only. The image copies only serving code/deployed models and runs as an unprivileged user. `.dockerignore` excludes keys,
local databases/journals, data archives and research artifacts not needed for
serving; only deployed model artifacts are included from `models/`.

This is a local research-serving configuration. Before any remote private use,
TLS and a trusted access boundary are necessary; bearer tokens are not encrypted
by HTTP. Disk encryption, retention/backups, user accounts and a full audit trail
are not supplied by this patch. Public inference remains unauthenticated, so
Internet exposure also needs request-body/concurrency/rate limits at a suitable
boundary. The batch bound does not replace those protections.

Validation uses isolated memory databases and synthetic examples. The suite
checks disabled/missing/incorrect access, every history operation, opt-in-only
writes, atomic batch rollback, generic errors, redacted validation, default CORS,
readiness and a fresh-process no-database demo. Browser checks cover demo mode,
bad key, authorized unlock/save and lock/reload on desktop/mobile. All current
model weights and previous scientific artifacts are preserved.

`docker-compose config --quiet` passes. A subsequent Docker/Colima startup, image
build and default-demo runtime check passed on 2026-11-29. Three synthetic outputs
were unchanged, history remained disabled and no database was created. The
process ran as UID 10001 with a writable plotting cache. See
`data/reports/privacy_security_v1/docker_runtime.json`. At that checkpoint, operator-mode persistence and container volume permissions
had not yet been tested; see the final-release addendum for subsequent evidence.

Evidence: `data/reports/privacy_security_v1/`. Reproduce application checks with:

```bash
MPLCONFIGDIR=/tmp/cardio-mpl LOKY_MAX_CPU_COUNT=2 .venv/bin/python -m pytest tests/
MPLCONFIGDIR=/tmp/cardio-mpl .venv/bin/python -m src.validate_privacy_security
node --check app/static/js/app.js
docker-compose config --quiet
```

Design references: [FastAPI security](https://fastapi.tiangolo.com/reference/security/),
[FastAPI CORS](https://fastapi.tiangolo.com/tutorial/cors/) and
[OWASP API security](https://owasp.org/API-Security/).

## Final release addendum (2.3.0)

The original 2.2.0 verification below is historical. Subsequent Docker CI
verified authorized private-mode writes, ownership and persistence across
container recreation, keyed replay, and backup/restore on a synthetic volume.
Existing prediction/model-version columns and rows stay unchanged; private
startup additionally creates prediction_receipts for keyed saved operations.
Receipt and history writes commit atomically. Deletion clears response snapshots
and retains minimal tombstones. See [request/recovery contract](idempotency_backup.md)
and [final handover](final_handover.md) for the complete current scope.
