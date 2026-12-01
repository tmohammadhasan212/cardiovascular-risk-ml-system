"""Check local Markdown links and that every document is indexed."""
from pathlib import Path
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

def targets(path):
    for raw in re.findall(r'\]\(([^)]+)\)', path.read_text()):
        target = unquote(raw.split('#', 1)[0].strip('<>'))
        if target and ':' not in target and not target.startswith('//'):
            yield (path.parent / target).resolve()


def main():
    index = ROOT / 'docs/README.md'
    docs = set((ROOT / 'docs').rglob('*.md'))
    missing = docs - {index} - set(targets(index))
    if missing:
        raise SystemExit('Unindexed docs: ' + ', '.join(str(p.relative_to(ROOT)) for p in sorted(missing)))
    guides = docs | {ROOT / name for name in ['README.md', 'archive/README.md', 'data/README.md',
                                              'notebooks/README.md', 'data/processed/README.md', 'thesis/README.md']}
    checked = 0
    for guide in sorted(guides):
        for target in targets(guide):
            if not target.is_relative_to(ROOT) or not target.exists():
                raise SystemExit(f'Broken/out-of-repository link from {guide.relative_to(ROOT)}: {target}')
            checked += 1
    print(f'Documentation navigation passed: {len(docs)} indexed docs, {checked} local link targets.')

if __name__ == '__main__':
    main()
