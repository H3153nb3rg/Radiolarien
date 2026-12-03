"""Kommandozeile. Aufruf immer ueber Blender, Argumente nach ``--``:

  blender -b -P radiolarian.py -- render --seed 42 --preview
  blender -b -P radiolarian.py -- render --preset presets/dornig.json --set shape.cells=200
  blender -b -P radiolarian.py -- batch batch/beispiel.json --preview
  blender -b -P radiolarian.py -- plate --input renders/beispiel --title "Radiolaria"
  blender    -P radiolarian.py -- build --seed 7        (mit Oberflaeche, zum Entwerfen)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config, batch_seeds, load_config, resolve_variation


def _args(argv: list[str] | None):
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="radiolarian.py", description="Prozedurale Radiolarien fuer Blender")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--preset", help="JSON-Datei mit Parametern")
        sp.add_argument("--seed", type=int, help="Zufallszahl fuer die Form")
        sp.add_argument("--set", action="append", default=[], metavar="gruppe.name=wert",
                        help="einzelnen Parameter ueberschreiben, mehrfach moeglich")
        sp.add_argument("--preview", action="store_true", help="schnelle Vorschau (klein, CPU)")

    b = sub.add_parser("build", help="nur Szene aufbauen (zum Entwerfen in Blender)")
    common(b)
    b.add_argument("--save", help="Szene als .blend speichern")

    r = sub.add_parser("render", help="ein Tierchen rendern")
    common(r)
    r.add_argument("--out", default="renders", help="Zielordner")
    r.add_argument("--name", help="Dateiname ohne Endung (Standard: radiolar_<seed>)")

    bt = sub.add_parser("batch", help="viele Tierchen nach Batch-Datei rendern")
    bt.add_argument("spec", help="Batch-Datei (JSON)")
    bt.add_argument("--preview", action="store_true")
    bt.add_argument("--out", help="Zielordner (Standard: renders/<name der batch-datei>)")
    bt.add_argument("--set", action="append", default=[], metavar="gruppe.name=wert")
    bt.add_argument("--skip-existing", action="store_true", help="vorhandene Bilder nicht neu rendern")

    pl = sub.add_parser("plate", help="gerenderte Tierchen zu einer Tafel zusammensetzen")
    pl.add_argument("--input", required=True, help="Ordner mit Einzelbildern")
    pl.add_argument("--out", help="Zieldatei (Standard: <input>/tafel.tif)")
    pl.add_argument("--layout", help="JSON-Datei mit Tafel-Einstellungen")
    pl.add_argument("--set", action="append", default=[], metavar="name=wert",
                    help="Tafel-Einstellung ueberschreiben, z. B. title=Radiolaria")
    pl.add_argument("--preview", action="store_true", help="Tafel in 1/6 Groesse")
    return p.parse_args(argv)


def _out_name(cfg: Config, name: str | None) -> str:
    ext = ".png" if cfg.render.file_format.upper() == "PNG" else ".tif"
    return (name or f"radiolar_{cfg.shape.seed:05d}") + ext


def main(argv: list[str] | None = None) -> int:
    a = _args(argv)
    from . import render, scene  # erst hier: braucht bpy

    if a.cmd in ("build", "render"):
        cfg = load_config(a.preset, a.set, a.seed)
        if a.preview:
            cfg.render.preview = True
        scene.build_scene(cfg)
        if a.cmd == "build":
            render.configure(cfg)
            if a.save:
                import bpy
                bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.save).resolve()))
            return 0
        render.render_to(cfg, Path(a.out) / _out_name(cfg, a.name))
        return 0

    if a.cmd == "batch":
        spec_path = Path(a.spec)
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        base = Config()
        if spec.get("preset"):
            base = load_config(spec_path.parent / spec["preset"])
        base.update(spec.get("base", {}))
        for item in a.set:
            k, _, v = item.partition("=")
            base.set(k.strip(), v)
        if a.preview:
            base.render.preview = True
        out = Path(a.out or Path("renders") / spec_path.stem)
        seeds = batch_seeds(spec)
        for n, seed in enumerate(seeds, 1):
            cfg = resolve_variation(base, spec.get("vary", {}), seed)
            target = out / _out_name(cfg, None)
            if a.skip_existing and target.exists():
                print(f"[{n}/{len(seeds)}] vorhanden: {target}")
                continue
            print(f"[{n}/{len(seeds)}] Seed {seed}")
            scene.build_scene(cfg)
            render.render_to(cfg, target)
        return 0

    if a.cmd == "plate":
        from . import plate
        layout = plate.PlateLayout()
        if a.layout:
            layout.update(json.loads(Path(a.layout).read_text(encoding="utf-8")))
        for item in a.set:
            k, _, v = item.partition("=")
            layout.set(k.strip(), v)
        out = Path(a.out) if a.out else Path(a.input) / "tafel.tif"
        plate.make_plate(Path(a.input), out, layout, preview=a.preview)
        return 0
    return 1
