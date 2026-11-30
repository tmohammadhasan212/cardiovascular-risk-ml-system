# Runtime reliability

The serving model and research numbers are unchanged. Prediction service construction
is lazy: an unavailable model permits the app to start, readiness returns 503, and
inference returns a generic retryable 503. Private-history table initialization
still fails startup if its configured database cannot be initialized.

Runtime errors use `cardio.runtime` JSON events containing only a fixed event name,
exception class and a server-generated request ID. Exception messages, stack traces,
measurements, credentials, SQL and query strings are omitted. Responses include
`X-Request-ID` for correlation. Unexpected request errors are caught before the
server receives a private traceback. Rollback failures are recorded without masking
an earlier failure or exposing diagnostics. Infrastructure/access logs outside this
application still need deployment-specific configuration.

`MAX_CONCURRENT_PREDICTIONS` defaults to 2 per process (1–16). Saturation returns 503
with Retry-After immediately; health/history remain accessible. There is no waiting
inference queue. The slot remains held until server processing finishes, including
persistence. This is admission control, not forced cancellation of synchronous ML.

SQLite lock waiting is limited by `SQLITE_BUSY_TIMEOUT_SECONDS`, default 5 (0–30,
exclusive zero). This does not impose a total SQL query execution deadline or
configure another database backend.

The dashboard stops waiting for prediction after 60 seconds. Aborting a fetch does
not cancel server work or roll back a committed save. The dashboard warns operators
to check history before resubmitting a save and does not retry automatically. A hard
server compute deadline would require isolated workers and explicit transaction/
idempotency semantics; it is not claimed by this change.

Reproduce with `bash scripts/ci/check.sh`. Runtime tests inject model/database
failures, check sanitized correlated responses, exercise admission rejection and
slot release, and verify rollback redaction. CI also exercises actual Docker and
synthetic private-volume persistence. Original CI's 260-test result is a historical
checkpoint; the runtime tests are additional cases.
