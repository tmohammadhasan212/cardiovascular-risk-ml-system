#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p .ci-output
export HISTORY_ENABLED=false
unset HISTORY_API_KEY
export MPLCONFIGDIR="${TMPDIR:-/tmp}/cardio-ci-mpl"
export LOKY_MAX_CPU_COUNT=2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

make check-headline
python scripts/check_docs_navigation.py
python -m pip check
node --check app/static/js/app.js
.ci-tools/actionlint -shellcheck= .github/workflows/ci.yml
python -m unittest discover -s scripts/ci/tests -v 2>&1 | tee .ci-output/ci-tools-tests.txt
python scripts/ci/repository_guard.py 2>&1 | tee .ci-output/repository-guard.log
python -m pytest tests/ --junitxml=.ci-output/tests.xml 2>&1 | tee .ci-output/tests.txt
python -m src.audit_documentation --output-dir .ci-output/documentation 2>&1 | tee .ci-output/documentation.log
python -m src.validate_privacy_security --output-dir .ci-output/privacy 2>&1 | tee .ci-output/privacy.log
python -m src.validate_final_release 2>&1 | tee .ci-output/final-release.log
