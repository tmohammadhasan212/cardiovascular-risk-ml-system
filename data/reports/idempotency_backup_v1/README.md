# Idempotency and recovery checkpoint

272 application tests passed with 6 existing warnings. Eight new cases cover authorized single/batch replay and changed-input conflicts, deletion tombstones, failed-batch rollback/retry, non-persistence, concurrent SQLite writers, WAL-backed recovery of rows/receipts, and corruption/overwrite safeguards. The actual Docker test additionally exercises keyed replay after recreation and backup/restore of its synthetic volume.

Only temporary synthetic databases were backed up/restored by verification. No real user history, model training, new research scoring or protected research artifacts were changed. See docs/idempotency_backup.md for optional-header compatibility, page-memory key retention, deletion semantics and recovery limits. Hosted CI is the separate authoritative runtime check.
