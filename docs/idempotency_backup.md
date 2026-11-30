# Saved-request replay and SQLite recovery

PR 2 was merged into main at 6ac920b. These changes do not retrain or replace the
research model. Existing prediction/model-version rows are not rewritten: private
startup adds a separate `prediction_receipts` table through create_all.

## Request contract

For authorized `persist=true` single or batch requests, send `Idempotency-Key`
(16–128 ASCII letters, digits, underscore or hyphen). A key is scoped to the
single operator workspace. Its hash, normalized operation/input fingerprint,
complete response and prediction rows commit in one transaction. A retry with
that key and the same inputs returns the original result, ID and time, without
inference or another write. Different inputs or switching single/batch with the
same key returns 409. Concurrent processes contend on a database unique key;
storage contention can return retryable 503. Retry with the same key.

The header is optional for older clients; unkeyed saves cannot be deduplicated.
Non-persisting requests never consult/create receipts. Every replay still requires
history authorization. A saved response can replay while the model is unavailable.
Keys are not credentials and are never accepted as authorization.

Deleting any record represented by a receipt clears that receipt's response and
record references in the same transaction. Its key/fingerprint tombstone remains;
a replay returns 410 rather than recreating the deleted assessment. For a batch,
deleting one member invalidates replay of the complete batch. Other history rows
remain available individually. Receipts/tombstones have no automatic expiry.

The dashboard generates and retains one key per pending identical input in page
memory. A failed/aborted save keeps its key; a confirmed success clears it. No
keys, inputs or credentials are written to browser storage. Reloading the page
loses pending keys: check history before resubmitting an uncertain save after a
reload. API clients should retain their own key through retries. This is not a
promise of exactly-once delivery across clients that discard their keys.

## Backup and recovery

Use explicit trusted local paths, preferably the ignored `private/` directory:

```bash
python scripts/history_backup.py backup --source private/history.db --destination private/backups/snapshot.sqlite3
python scripts/history_backup.py restore --source private/backups/snapshot.sqlite3 --destination private/recovered.sqlite3
```

SQLite's online backup API captures a consistent database including committed WAL
content, receipts, model-version rows and indexes. Backups and checksum manifests
are created with mode 0600; newly created directories use 0700. Sources open
read-only. Integrity checks run on the copied database; restore verifies the
manifest's SHA-256 and row count. Neither operation overwrites an existing file.
Existing databases without receipts remain acceptable backup inputs.

The backup script is also included in the Docker image. Run it with `docker exec`
against `/app/private/history.db`, keeping backup/recovery outputs in that private
volume. Restore always targets a new database: stop serving before switching
DATABASE_URL or replacing the active volume through an explicit operator procedure.
Never copy only a live .db file and omit its WAL.

Backups contain private measurements and saved responses. File permissions and
checksums do not provide encryption, authenticity, off-device redundancy or an
automatic retention schedule. Protect/store copies appropriately; deleting a live
record does not erase old snapshots. This implementation does not copy or replace
any existing user history automatically.

## Verification

Tests exercise replay/conflict/auth/deletion, transaction rollback, a forced
concurrent SQLite key collision, WAL-backed backup/recovery with durable receipts,
0600 modes, corruption detection and refusal to overwrite. Docker CI additionally
recreates the private container, replays the saved key, backs up its synthetic
volume and checks a separately restored database. All temporary Docker resources
are cleaned up. See `data/reports/idempotency_backup_v1/` for local evidence.
