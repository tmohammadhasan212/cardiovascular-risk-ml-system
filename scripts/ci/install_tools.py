"""Install pinned, checksum-verified CI tools from their official releases."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / '.ci-tools')
    args = parser.parse_args()
    machine = platform.machine().lower()
    system = platform.system().lower()
    lock = json.loads((ROOT / 'scripts/ci/tool-lock.json').read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for name, tool in lock.items():
        arch = {'x86_64': 'amd64' if name == 'actionlint' else 'x64', 'arm64': 'arm64', 'aarch64': 'arm64'}[machine]
        asset = tool['assets'][f'{system}_{arch}']
        with urllib.request.urlopen(asset['url'], timeout=60) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != asset['sha256']:
            raise ValueError(f'{name}: release checksum mismatch')
        with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as bundle:
            member = next(m for m in bundle.getmembers() if m.name in [name, './' + name] and m.isfile())
            binary = bundle.extractfile(member).read()
        destination = args.output / name
        destination.write_bytes(binary)
        destination.chmod(0o755)
        print(f'{name} {tool["version"]}: verified and installed')


if __name__ == '__main__':
    main()
