"""Einstieg fuer Blender: blender -b -P radiolarian.py -- <befehl> [optionen]

Siehe README.md oder:  blender -b -P radiolarian.py -- --help
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radiolarien.cli import main  # noqa: E402

if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as exc:  # argparse --help / Fehler
        code = exc.code if isinstance(exc.code, int) else 1
    import bpy

    if bpy.app.background:
        sys.exit(code)
