#!/usr/bin/env python3
"""Verify the vehicle installation preview and native launch profiles in an extracted release."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'native' / 'tools'))
from switch_registry import check_package_profiles


def main(archive):
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        with zipfile.ZipFile(archive) as package:
            package.extractall(directory)
            bundle, = directory.iterdir()
            if os.name == 'nt':
                command = [os.environ['COMSPEC'], '/d', '/c', 'play-vehicles.bat', '--dry-run']
            else:
                extension = 'command' if sys.platform == 'darwin' else 'sh'
                launcher = f'play-vehicles.{extension}'
                for name in (launcher, f'play.{extension}', 'eo-app'):
                    mode = package.getinfo(f'{bundle.name}/{name}').external_attr >> 16
                    if not mode & 0o111:
                        raise SystemExit(f'{name} is missing its executable permission in the archive')
                    # zipfile.extractall does not restore Unix permissions.
                    (bundle / name).chmod(mode & 0o777)
                command = [str(bundle / launcher), '--dry-run']
        preview = subprocess.run(command, cwd=bundle, check=True, stdout=subprocess.PIPE, text=True)
        print(preview.stdout, end='')
        planned = {line.partition(': ')[0] for line in preview.stdout.splitlines()
                   if ' files pinned by ' in line}
        expected = {'people-motions', 'people-styles', 'radio'}
        if planned != expected:
            raise SystemExit(f'vehicle installation preview expected {sorted(expected)}, got {sorted(planned)}')
        if (bundle / 'external').exists():
            raise SystemExit('an installation preview must leave the release data untouched')
        check_package_profiles(bundle / ('eo-app.exe' if os.name == 'nt' else 'eo-app'))


if __name__ == '__main__':
    main(sys.argv[1])
