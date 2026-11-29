# Privacy and persistence verification — application 2.2.0

History storage is disabled by default. Enabling it requires a server-side operator key; each save also requires an explicit authorized `persist=true` request. History reads, CSV exports and deletion require the same operator credential. This is a single-operator boundary, not patient-level authorization.

## Evidence

- `tests.txt`: full suite, 260 passed with 6 warnings.
- `validation.json` and `validation.log`: synthetic inference and isolated in-memory history checks; all 469 protected historical artifacts retain their recorded hashes. Three synthetic numerical examples retain their original outputs. No new research holdout scoring was performed.
- `openapi.json`: current API contract with optional public inference and required private-history authorization.
- `visual_qa.json`: observed desktop/mobile checks using isolated temporary synthetic history.
- `container_checks.json`: Compose configuration validation passed. The initial daemon limitation was subsequently resolved; `docker_runtime.json` records a successful image build and default-demo runtime check on 2026-11-29. Operator-mode container persistence remains untested.

Validation did not read or modify existing user history. An empty root database accidentally created by an initial test was verified empty and removed; the test was corrected to avoid application startup against the workspace database. The final full suite did not recreate it. Browser checks used separate temporary databases and a synthetic key.

The deployed model, input contract, research datasets and historical research reports were preserved. See `docs/security_privacy.md` for configuration, scope and remaining limitations, including shared-operator access and deployment requirements.
