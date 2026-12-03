"""Schnelltest: baut und rendert winzige Bilder, prueft Dateien und dpi-Angabe.

Aufruf:  blender -b -P tests/smoke_test.py
"""

import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from radiolarien.cli import main  # noqa: E402


def tiff_dpi(path: Path) -> float:
    data = path.read_bytes()
    e = "<" if data[:2] == b"II" else ">"
    ifd = struct.unpack(e + "I", data[4:8])[0]
    for i in range(struct.unpack(e + "H", data[ifd:ifd + 2])[0]):
        tag, typ, _, off = struct.unpack(e + "HHII", data[ifd + 2 + 12 * i: ifd + 14 + 12 * i])
        if tag == 282:
            num, den = struct.unpack(e + "II", data[off:off + 8])
            return num / den
    return 0.0


def run() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="radiolar_test_"))
    small = ["--set", "render.preview_size_px=96", "--set", "render.preview_samples=4"]
    for preset in sorted((ROOT / "presets").glob("*.json")):
        assert main(["render", "--preset", str(preset), "--seed", "1", "--preview", "--out", str(tmp),
                     "--name", preset.stem, *small]) == 0
        out = tmp / f"{preset.stem}.tif"
        assert out.exists(), out
        assert out.with_suffix(".json").exists()
        assert abs(tiff_dpi(out) - 360) < 0.01, tiff_dpi(out)
    assert main(["batch", str(ROOT / "batch" / "beispiel.json"), "--preview", "--out", str(tmp / "batch"),
                 *small[:2], "--set", "render.preview_samples=2"]) == 0
    assert len(list((tmp / "batch").glob("*.tif"))) == 12
    assert main(["plate", "--input", str(tmp / "batch"), "--preview", "--set", "samples=2"]) == 0
    assert (tmp / "batch" / "tafel.tif").exists()
    print("SMOKE TEST OK", tmp)


run()
