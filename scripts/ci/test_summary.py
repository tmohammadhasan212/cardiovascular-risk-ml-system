"""Publish current pytest JUnit counts, without a manually maintained README count."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET


def main():
    report = Path('.ci-output/tests.xml')
    if not report.exists():
        print('No application test report: quality job did not reach test completion.')
        return
    root = ET.parse(report).getroot()
    suites = [root] if root.tag == 'testsuite' else list(root.findall('testsuite'))
    totals = {k: sum(int(s.get(k, 0)) for s in suites) for k in ['tests', 'failures', 'errors', 'skipped']}
    passed = totals['tests'] - totals['failures'] - totals['errors'] - totals['skipped']
    summary = (f"## Application test results\n\n{passed} passed; {totals['failures']} failed; "
               f"{totals['errors']} errors; {totals['skipped']} skipped ({totals['tests']} collected).\n\n"
               'Source: `quality-reports/tests.xml` from this run. CI-tool and browser cases run separately.\n')
    print(summary)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as stream:
            stream.write(summary)


if __name__ == '__main__':
    main()
