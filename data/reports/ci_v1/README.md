# CI implementation and local verification

The workflow in `.github/workflows/ci.yml` provides quality, Docker and aggregate required-status jobs for push, pull request and manual dispatch. See `docs/ci.md` for reproduction and activation.

Local checks passed: 260 application tests (6 existing warnings), 4 CI-tool tests, pinned actionlint validation, dependency check, JavaScript syntax, tracked-tree Gitleaks/path checks, document/result reconciliation and synthetic non-persistence/privacy regression. Eleven generated reports and 216 published numeric cells agree; all 469 protected historical artifacts retain their hashes. Validators write to `.ci-output/` rather than rewriting research snapshots.

Docker image construction and demo/private smoke checks passed. The private check used a uniquely named disposable volume: operator-only access, explicit single/batch writes, ownership 10001/mode 700 and three synthetic rows preserved across container recreation. All test containers and that volume were removed. Existing user containers/history were not touched. Compose configuration parsed successfully with standalone docker-compose; the smoke checks exercise Dockerfile/named-volume behavior rather than an entire Compose production deployment.

The scanner's initial 13 findings were public-file SHA-256 manifest entries. A rule-specific AND allowlist now matches only known manifest paths plus exact full JSON checksum lines. The real-scanner negative test proves that a generated nonfunctional key-shaped value is still rejected in one of those manifest files and is redacted in the report. No entire report directory or test directory is exempted.

Committed evidence: `tests.txt`, `ci-tools-tests.txt`, `docker-smoke.json` and `validation.json`. Routine local run diagnostics remain ignored in `.ci-output/`; hosted jobs upload that directory for 14 days, even on failure. Scanning covers the current tracked tree, not full Git history or arbitrary personal data.

The preceding evidence and `validation.json` describe the local implementation checkpoint before origin was connected. They are macOS-arm64/Docker-linux-arm64 results, not hosted Actions evidence. Origin was subsequently connected and PR 1 created; main now requires `CI required` with administrator enforcement. See `hosted_activation.json` and the current `docs/ci.md` for activation and live Actions links. No deployment or merge is claimed.
