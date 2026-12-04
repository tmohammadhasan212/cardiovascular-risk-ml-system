# Repository presentation review — 2026-12-01

Review input: `CARDIO_REPO_FIXES.md`, an external README-only critique. Each
proposal was checked against current code, documentation and frozen artifacts.
The implementation is a post-v2.3.0 documentation revision, with one dashboard
heading adjustment. No scientific model is retrained or promoted.

## Item-by-item disposition

| Item | Disposition | Evidence / qualification |
| --- | --- | --- |
| F1: headline results | Implemented | [Generated table](headline_results.md), linked populations, conditional intervals and fitted dummy; no invented holdout interval |
| F2: landing-page structure | Implemented | Results and limitations precede engineering; long narrative retained in [studies](studies.md), setup in [getting started](getting_started.md) |
| F3: naming | Implemented for display; compatibility identifiers retained | README, GitHub repository description, API title, package description and dashboard use Explainable Heart Disease Classification; old package/repository slug and legacy wire fields remain explicit compatibility identifiers |
| F4: study table | Implemented with methodological qualification | Ten descriptive rows distinguish delivered investigations from failed adoption gates; no fabricated predeclared criterion or universal pass percentage for studies without an adoption gate. Frozen paths/identifiers retained for traceability |
| F5: authorship | Updated 2026-12-04; scope reconciliation remains open | [Authorship](authorship.md) records the author's self-reported contributions and 60% estimate alongside the broader earlier assistance record; individual-task provenance and manual checks remain unverified |
| F6: defense sheet | Draft delivered; oral verification remains | [Ten preparation answers](defense_notes.md); author rewriting/rehearsal and two-minute oral responses cannot be certified automatically |
| F7: visible limitations | Implemented | Near-top README callout: historical diagnostic data, no clinical/pre-test/future-event validation or fresh representative cohort |
| F8: data citation/licence | Verified and clarified | UCI source page checked 2026-12-01: Janosi/Steinbrunn/Pfisterer/Detrano (1989), DOI 10.24432/C52P4X, CC BY 4.0; README and [data guide](../data/README.md) separate data terms from software MIT |
| F9: historical artifacts | Archive index implemented; physical relocation intentionally omitted | [Archive index](../archive/README.md); thesis/builder/recovery archive occur in frozen preservation manifests. Moving them would break provenance checks. The recovery copy is small and retained |
| F10: test count | Implemented | README uses live CI status. Each CI quality run derives the actual passed/failed/skipped counts from its own JUnit XML and publishes a summary; no manual current-count claim. Separate historical reports retain checkpoint counts |
| F11: headline reproduction | Implemented | `make reproduce-headline` and `make check-headline`; saved-artifact replay only, drift fails. Invoked by the clean-checkout CI quality job. Full research refits remain separate |
| F12: documentation navigation | Implemented | [Index](README.md); executable navigation check requires every Markdown guide under docs to be indexed and checks local file links |
| F13: release/tag | Verified tag and published release | Annotated v2.3.0 resolves to 7bc502d14ba5a9675c733e8b472cd5a51e362d72; [published release](https://github.com/tmohammadhasan212/cardiovascular-risk-ml-system/releases/tag/v2.3.0) was confirmed via the GitHub API (draft=false, prerelease=false), without moving the tag to this later edit |
| F14: folders | Critique not applicable; purpose clarified | [Notebook-stage scripts](../notebooks/README.md) and [prepared data](../data/processed/README.md) contain real files, not empty placeholders |
| F15: honest figure | Implemented | Saved nested family-procedure AUC intervals, with population and uncertainty scope in caption; reproducible generator, no new fitting |
| F16: engineering prominence | Implemented | Short demo section after research/reproduction, details linked to architecture and operations |
| F17: lessons | Evidence-based lessons added; personal reflection pending | README distinguishes lessons supported by negative results from the author's as-yet unconfirmed personal reflections |
| F18: citation metadata | Implemented | [CITATION.cff](../CITATION.cff), author from existing metadata, release version/date/commit; no invented DOI |

## Verification and reproducibility scope

Use the locked Python 3.12 environment. The headline rebuild/check took well under
one second with a warm plotting cache on the local workstation (initial font-cache
construction took about 13 seconds). Dependency installation is additional time.
These timings concern aggregation/plotting, not rerunning model searches.

```bash
make reproduce-headline
make check-headline
python scripts/check_docs_navigation.py
bash scripts/ci/check.sh
```

Fresh local diagnostics are written under ignored `.ci-output/`. The existing
scientific consistency audit verifies 216 numeric cells, replays eleven reports
and checks 469 protected historical file hashes; it does not refit experiments.
Historical release handover and acceptance reports keep their original counts.
Link checks resolve local file targets; external service availability, anchor
correctness, the full Word layout and personal oral competence are outside them.
The generated figure was visually inspected for readable labels and intervals.
The figure integrity check binds its committed bytes to its source hashes; it
does not require identical font rendering on every platform. Rebuilding renders
a fresh figure and updates the manifest.
No claim is made that CI has run this unpushed revision on GitHub.

Portfolio profile bio, pin order and profile index were outside the requested
repository scope and were not changed. No public deployment was created here.

## Local verification outcome

- Application suite: 272 passed. Four CI-tool tests and all five Chromium
  desktop/mobile flows passed. The browser checks required ordinary OS access
  after the first restricted launch was denied before any test ran.
- Scientific consistency: eleven reports reproduced; 216 numeric cells checked;
  all 469 protected historical file hashes unchanged. Privacy validator passed.
- Workflow lint, dependency consistency and JavaScript syntax checks passed.
- A clean staged-tree copy (without local caches/untracked project files) passed
  headline and navigation checks, using the existing locked Python environment.
- Headline negative checks rejected an altered README estimate, altered image
  and altered source file in an isolated temporary copy.
- GitHub repository description corrected from future-risk wording; annotated
  local tag and published stable release verified. No release tag was rewritten.

The full Docker image build was not repeated for this documentation/heading change;
its existing CI job remains required. Local browser flows exercised the changed
heading and mobile containment. Hosted CI must still verify this revision after
it is pushed.
