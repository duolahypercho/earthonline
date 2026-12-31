#!/usr/bin/env python3
"""Install the verified AgX Base sRGB table from a local Blender color configuration."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

NAME = "AgX_Base_sRGB.cube"
DIGEST = "e707a36f3e90ee79bc342332febf91334c02ce3974cac700ece00ca9d4507491"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("colormanagement", type=Path, help="Blender datafiles/colormanagement directory")
    args = parser.parse_args()
    data = (args.colormanagement / "luts" / NAME).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        parser.error("the supplied table differs from the supported 57³ AgX sRGB table")
    folder = Path(__file__).resolve().parents[2] / "external" / "agx"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / NAME
    if target.exists() and target.read_bytes() != data:
        parser.error(f"refusing to overwrite a different table at {target}")
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(data)
        os.replace(f.name, target)
    print(target, DIGEST)

if __name__ == "__main__":
    main()
