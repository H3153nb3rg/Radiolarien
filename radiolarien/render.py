"""Cycles-Einstellungen, GPU-Auswahl, Export als 16-bit-TIFF/PNG mit dpi-Angabe."""

from __future__ import annotations

import json
import time
from pathlib import Path

import bpy

from .config import Config


def setup_device(device: str) -> str:
    """Aktiviert die GPU (OptiX, sonst CUDA/HIP/Metal/oneAPI). Rueckgabe: genutztes Geraet."""
    scene = bpy.context.scene
    if device.upper() == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        scene.cycles.device = "CPU"
        return "CPU"
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        else:
            prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return f"GPU ({backend}: {', '.join(d.name for d in gpus)})"
    if device.upper() == "GPU":
        print("WARNUNG: keine GPU gefunden, rendere auf der CPU")
    scene.cycles.device = "CPU"
    return "CPU"


def configure(cfg: Config) -> str:
    scene = bpy.context.scene
    r = cfg.render
    scene.render.engine = "CYCLES"
    device = setup_device("CPU" if r.preview and r.device == "AUTO" else r.device)

    size = r.preview_size_px if r.preview else r.size_px
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = cfg.light.background == "transparent"

    cy = scene.cycles
    cy.samples = r.preview_samples if r.preview else r.samples
    cy.use_adaptive_sampling = True
    cy.use_denoising = True
    try:
        cy.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    cy.max_bounces = 6
    cy.transparent_max_bounces = 8

    vs = scene.view_settings
    try:
        vs.view_transform = r.view_transform
    except TypeError:
        vs.view_transform = "Standard"
    vs.look = "None"

    im = scene.render.image_settings
    im.file_format = "PNG" if r.file_format.upper() == "PNG" else "TIFF"
    if cfg.light.background == "transparent":
        im.color_mode = "RGBA"
    else:
        im.color_mode = "BW" if r.color_mode.upper() == "BW" else "RGB"
    im.color_depth = "16"
    if im.file_format == "TIFF":
        im.tiff_codec = "DEFLATE"
    return device


def render_to(cfg: Config, out_file: Path) -> dict:
    """Rendert die aktuelle Szene nach ``out_file`` und schreibt Parameter daneben."""
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    device = configure(cfg)
    scene = bpy.context.scene
    scene.render.filepath = str(out_file)
    scene.render.use_file_extension = False
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    seconds = time.time() - t0
    if cfg.render.file_format.upper() != "PNG":
        set_tiff_dpi(out_file, cfg.render.dpi)
    cfg.save(out_file.with_suffix(".json"))
    info = {"file": str(out_file), "device": device, "seconds": round(seconds, 1),
            "size_px": scene.render.resolution_x}
    print("RADIOLAR", json.dumps(info, ensure_ascii=False))
    return info


# --------------------------------------------------------------------------- dpi

def set_tiff_dpi(path: Path, dpi: float) -> bool:
    """Traegt die Aufloesung (dpi) in eine TIFF-Datei ein.

    Blender schreibt keine Aufloesungsfelder. Das erste Verzeichnis (IFD) der
    Datei wird mit XResolution, YResolution und ResolutionUnit=Zoll ergaenzt und
    ans Dateiende geschrieben; die Bilddaten bleiben unveraendert.
    """
    import struct

    path = Path(path)
    data = bytearray(path.read_bytes())
    if data[:2] == b"II":
        e = "<"
    elif data[:2] == b"MM":
        e = ">"
    else:
        return False
    if struct.unpack(e + "H", data[2:4])[0] != 42:
        return False  # BigTIFF wird nicht unterstuetzt
    ifd = struct.unpack(e + "I", data[4:8])[0]
    count = struct.unpack(e + "H", data[ifd:ifd + 2])[0]
    entries = {}
    for i in range(count):
        raw = bytes(data[ifd + 2 + 12 * i: ifd + 14 + 12 * i])
        entries[struct.unpack(e + "H", raw[:2])[0]] = raw
    next_ifd = data[ifd + 2 + 12 * count: ifd + 6 + 12 * count]

    if len(data) % 2:
        data.append(0)
    rational_off = len(data)
    rational = struct.pack(e + "II", int(round(dpi * 1000)), 1000)
    data += rational * 2
    entries[282] = struct.pack(e + "HHII", 282, 5, 1, rational_off)
    entries[283] = struct.pack(e + "HHII", 283, 5, 1, rational_off + 8)
    entries[296] = struct.pack(e + "HHIHH", 296, 3, 1, 2, 0)

    new_ifd = len(data)
    data += struct.pack(e + "H", len(entries))
    for tag in sorted(entries):
        data += entries[tag]
    data += next_ifd
    data[4:8] = struct.pack(e + "I", new_ifd)
    path.write_bytes(bytes(data))
    return True
