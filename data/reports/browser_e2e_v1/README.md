# Browser end-to-end checkpoint

Five Chromium workflows passed locally in 82.590 seconds using Playwright 1.64.1. Each test launched the real server and pinned deployed model against an independent temporary synthetic database. No UI/model code was changed to make these tests pass.

Covered: desktop Sample A classification (21.6 display score), native class and all 13 SHAP contributions; disabled-history demo without creating a database; wrong-key rejection, authorized unlock, explicit-only saving, CSV download, lock/reload and empty browser storage; response loss after a real server commit followed by a same-key retry leaving one row; mobile native form validation and recovery from a simulated 503; mobile result/history containment and minimum lock-button height.

Viewport sizes: 1280×900 and 390×844. These are behavioral/layout-bound checks, not pixel goldens or complete Safari/Firefox/accessibility validation. Only error/lost-response scenarios intercept browser requests; successful inference and storage use the real API. Test servers bind loopback only and accept no external base URL or real operator key. All synthetic databases/downloads are temporary and removed with their contexts/processes. Failure-only screenshots and redacted server logs are kept in ignored .ci-output/browser; no traces, HARs or databases are uploaded.

The new Browser end-to-end job is included in CI required alongside quality and Docker. Hosted results are recorded on the linked PR/Actions run. See docs/ci.md for reproduction, setup and scope.
