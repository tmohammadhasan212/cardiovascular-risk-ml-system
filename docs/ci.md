# Continuous integration and local quality gates

The workflow is `.github/workflows/ci.yml`. It runs on pushes, pull requests and
manual dispatch. It does not deploy, publish an image, refit a research model or
score research holdout/external data.

## Checks

| Job | Gate |
| --- | --- |
| Tests and research integrity | Pinned Python 3.12 dependencies, optional workbook-reader tests, dependency consistency, JavaScript syntax, workflow validation, CI-tool checks, tracked-file secret/private-artifact checks, full application tests, document/result consistency and synthetic privacy/model-output regression |
| Docker build and smoke test | Compose configuration, actual image build, three unchanged synthetic example outputs, default non-persistence, non-root/cache permissions, private-history authorization, explicit single/batch saves and named-volume ownership/persistence across container recreation |
| Browser end-to-end | Real Chromium desktop/mobile workflows against isolated local servers and synthetic SQLite stores; real inference and response-loss-after-commit replay |
| CI required | Succeeds only if all three preceding jobs succeed; failure, skip or cancellation cannot count as success |

The Linux jobs use Ubuntu 24.04 and Python 3.12. Actions are pinned to verified
commit IDs. Actionlint 1.7.12 and Gitleaks 8.30.1 are downloaded from their official
releases using committed SHA-256 checksums in `scripts/ci/tool-lock.json`.
Token permissions are limited to repository read access, checkout does not
retain credentials, and pull-request code does not receive a publishing token.
Jobs have time limits; newer runs cancel obsolete runs on the same ref.

## Privacy and evidence

Gitleaks scans a temporary copy of **Git-tracked files only**, with values fully
redacted in its JSON output. Untracked local `.env`, private history, virtual
environments and ignored outputs are never copied or uploaded. The path gate
rejects tracked `.env` variants except `.env.example`, SQLite databases/journals,
private/export directories and the application's private CSV filename.

The narrow scanner allowlist matches three public-file SHA-256 entry names on
whole JSON lines at known manifest paths. It does not exclude whole reports,
test fixtures or JSON files. A disposable fake credential test verifies that
credential-shaped values still fail and remain redacted. Scanning the current
tree is not a full Git-history audit, personal-data classifier or guarantee that
all possible secrets are detectable.

Fresh test logs, JUnit XML, redacted scanner output, document/privacy verification
and container diagnostics go to `.ci-output/`, retained as GitHub artifacts for
14 days even after a failed check. Research snapshots remain in their original
directories. Both validators accept `--output-dir` so CI never overwrites those
snapshots. The Docker test creates only uniquely named disposable containers and
a volume containing synthetic profiles; cleanup runs on success or failure.
This tests Dockerfile/named-volume behavior. Compose configuration is parsed,
but a complete production Compose deployment is not certified by this test.

## Run the same gates locally

Use a fresh Python 3.12 virtual environment and Node 22:

```bash
python -m pip install -r requirements-external-data.txt
python scripts/ci/install_tools.py
bash scripts/ci/check.sh
docker compose config --quiet
docker build -t cardio-ci:local .
python scripts/ci/docker_smoke.py --image cardio-ci:local
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
python -m unittest discover -s e2e -v
```

Where Compose is installed as the standalone binary, use
`docker-compose config --quiet`. The local tool installer supports Linux x86-64
and macOS arm64, the checked environments. Git-tracked files include staged new
files, so add intended new source files before running the tracked-tree gate.
Do not add local credentials or private history.

The application suite and CI-tool tests are separate: the application
suite has 272 tests after runtime and saved-history checks; the CI-tool runner additionally checks private/public paths
and real-scanner behavior. These are test cases, not research sample counts.

## Hosted activation and merge enforcement

Origin is now connected to
[tmohammadhasan212/cardiovascular-risk-ml-system](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system).
The initial research/CI changes were merged in
[pull request 1](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/pull/1),
followed by runtime and saved-history recovery changes in PRs 2 and 3. Hosted
push and pull-request checks already run on main and review branches; see the
[Actions results](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/actions).
The additional browser gate is proposed in
[pull request 4](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/pull/4)
and reaches main when that PR is merged.

The `main` branch now requires the **CI required** check from the GitHub Actions
app (15368), with strict up-to-date checking and administrator enforcement.
Force pushes and deletion are disabled. No mandatory outside review or auto-merge
was introduced. This prevents the repository's ordinary merge path from accepting
failed checks; settings remain editable by the repository administrator.

The first hosted Linux run found an exact-float comparison in a reproduction
test. The test now uses the existing 1e-12 absolute replay tolerance while keeping
native decisions, record memberships and confusion counts exact; serialized
same-platform replay remains exact. No model or scientific output was changed.
Artifact upload explicitly includes the hidden `.ci-output/` directory, whose
contents are restricted to generated diagnostics. Later run results remain
linked from Actions rather than represented as an unchanging local status.

References: [GitHub workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax),
[required status checks](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches),
[Gitleaks configuration](https://github.com/gitleaks/gitleaks#configuration) and
[actionlint](https://github.com/rhysd/actionlint).

## Browser gate

Playwright 1.64.1 runs five workflows in Chromium: desktop real-model/SHAP demo;
private unlock, explicit save, CSV export, lock/reload; response loss after a real
commit and same-key retry; mobile native validation/server-error recovery; and
mobile private-history containment. Desktop is 1280×900 and mobile is 390×844.
No product JavaScript or model results are replaced in successful-path tests.
Only network-fault/error scenarios intercept requests.

Each test launches its own loopback-only Uvicorn process with a newly generated
synthetic operator key, pinned deployed model paths and a temporary database.
No deployment URL, personal browser profile or user database is accepted. Processes
and contexts are cleaned up. Logs and failure screenshots go only to
`.ci-output/browser/`; private database files and browser traces/HARs are never
uploaded. Failure server logs redact the synthetic key. The browser gate is part
of `CI required`, so a browser failure blocks ordinary merging.

These checks cover Chromium with two viewport sizes; they do not establish
Safari/Firefox support, a complete accessibility audit, pixel-level visual
regression or production network behavior. See [Playwright CI](https://playwright.dev/python/docs/ci)
and [network interception](https://playwright.dev/python/docs/network).
