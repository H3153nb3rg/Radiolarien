"""Tafeln im Stil von Haeckels "Kunstformen der Natur".

Fertig gerenderte Einzelbilder werden in einem Raster auf eine Seite gesetzt,
mit Titel, Tafelnummer und nummerierten Figuren. Die Tafel wird in Blender als
eigene Szene gebaut (Bildebenen + Textobjekte, orthografische Kamera) und
gerendert. So bleiben Schrift und Bilder in voller Aufloesung scharf.

Am besten passen Einzelbilder mit transparentem Hintergrund
(``light.background = "transparent"``). Die Bildraender werden zum Rand hin weich
in den Tafelhintergrund ausgeblendet, damit Schatten nicht hart abgeschnitten wirken.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import bpy

from .config import _coerce
from .material import _srgb_to_linear
from .render import set_tiff_dpi, setup_device

ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
         (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def roman(n: int) -> str:
    out = ""
    for value, sym in ROMAN:
        while n >= value:
            out += sym
            n -= value
    return out


@dataclass
class PlateLayout:
    width_px: int = 5953              # A2 hoch bei 360 dpi
    height_px: int = 8419
    dpi: int = 360
    per_plate: int = 12               # Figuren pro Tafel; mehr Bilder -> weitere Tafeln
    columns: int = 0                  # 0 = automatisch
    margin: float = 0.06              # Seitenrand (Anteil der Breite)
    gutter: float = 0.02              # Abstand zwischen Figuren (Anteil der Breite)
    background: list = field(default_factory=lambda: [0.10, 0.10, 0.10])  # sRGB 0..1
    text_color: list = field(default_factory=lambda: [0.85, 0.83, 0.78])
    title: str = "Radiolaria"
    subtitle: str = "Tafel {plate}"  # {plate} = roemische Tafelnummer
    labels: str = "number"            # "number", "seed" oder "none"
    first_plate: int = 1
    font: str = ""                    # Pfad zu einer .ttf/.otf; leer = Blender-Standardschrift
    fade_edges: bool = True           # Bildraender (Hintergrund, Schatten) weich ausblenden
    samples: int = 32
    device: str = "AUTO"

    def update(self, data: dict) -> None:
        for k, v in data.items():
            if not k.startswith("_"):
                self.set(k, v)

    def set(self, key: str, value) -> None:
        names = {f.name for f in fields(self)}
        if key not in names:
            raise KeyError(f"Unbekannte Tafel-Einstellung '{key}'. Moeglich: {', '.join(sorted(names))}")
        setattr(self, key, _coerce(value, getattr(self, key)))


def _grid(n: int, avail_w: float, avail_h: float, gutter: float, columns: int):
    best = None
    options = [columns] if columns > 0 else range(1, n + 1)
    for cols in options:
        rows = math.ceil(n / cols)
        cell = min((avail_w - gutter * (cols - 1)) / cols, (avail_h - gutter * (rows - 1)) / rows)
        if best is None or cell > best[0]:
            best = (cell, cols, rows)
    return best


def _emission_material(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*[_srgb_to_linear(c) for c in rgb], 1.0)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _image_material(img: bpy.types.Image, fade: bool):
    mat = bpy.data.materials.new(img.name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.interpolation = "Linear"
    tex.extension = "CLIP"
    em = nodes.new("ShaderNodeEmission")
    links.new(tex.outputs["Color"], em.inputs["Color"])
    transp = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    out = nodes.new("ShaderNodeOutputMaterial")

    alpha = tex.outputs["Alpha"]
    if fade:
        # radiale Ausblendung: Mitte 1, ab 80 % des Halbmessers weich auf 0
        coord = nodes.new("ShaderNodeTexCoord")
        sep = nodes.new("ShaderNodeVectorMath")
        sep.operation = "DISTANCE"
        sep.inputs[1].default_value = (0.5, 0.5, 0.0)
        links.new(coord.outputs["UV"], sep.inputs[0])
        rng = nodes.new("ShaderNodeMapRange")
        rng.interpolation_type = "SMOOTHSTEP"
        rng.inputs["From Min"].default_value = 0.42
        rng.inputs["From Max"].default_value = 0.50
        rng.inputs["To Min"].default_value = 1.0
        rng.inputs["To Max"].default_value = 0.0
        links.new(sep.outputs["Value"], rng.inputs["Value"])
        mul = nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        links.new(tex.outputs["Alpha"], mul.inputs[0])
        links.new(rng.outputs["Result"], mul.inputs[1])
        alpha = mul.outputs["Value"]
    links.new(alpha, mix.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix.inputs[1])
    links.new(em.outputs["Emission"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _text(text, size, x, y, mat, font, collection, align="CENTER"):
    curve = bpy.data.curves.new("Text", "FONT")
    curve.body = text
    curve.size = size
    curve.align_x = align
    curve.align_y = "CENTER"
    if font:
        curve.font = font
    obj = bpy.data.objects.new("Text", curve)
    obj.location = (x, y, 0.01)
    obj.data.materials.append(mat)
    collection.objects.link(obj)
    return obj


def _seed_of(path: Path) -> str:
    digits = "".join(ch for ch in path.stem.split("_")[-1] if ch.isdigit())
    return str(int(digits)) if digits else path.stem


def make_plate(input_dir: Path, out_file: Path, layout: PlateLayout, preview: bool = False) -> list[Path]:
    images = sorted(p for p in Path(input_dir).iterdir()
                    if p.suffix.lower() in (".tif", ".tiff", ".png") and not p.stem.startswith("tafel"))
    if not images:
        raise FileNotFoundError(f"Keine Bilder (.tif/.png) in {input_dir}")
    chunks = [images[i:i + layout.per_plate] for i in range(0, len(images), layout.per_plate)]
    written = []
    for k, chunk in enumerate(chunks):
        number = layout.first_plate + k
        target = out_file if len(chunks) == 1 else out_file.with_name(f"{out_file.stem}_{number:02d}{out_file.suffix}")
        first_fig = k * layout.per_plate + 1
        _render_plate(chunk, target, layout, number, first_fig, preview)
        written.append(target)
    return written


def _render_plate(images, out_file: Path, L: PlateLayout, plate_no: int, first_fig: int, preview: bool):
    from .scene import clear_scene

    scene = clear_scene()
    scene.name = "Tafel"
    col = scene.collection
    scale = 1 / 6 if preview else 1.0
    W, H = L.width_px * scale, L.height_px * scale  # Szene in Pixeleinheiten

    font = bpy.data.fonts.load(L.font) if L.font else None
    text_mat = _emission_material("Schrift", L.text_color)

    margin = L.margin * W
    gutter = L.gutter * W
    title_h = 0.07 * H if L.title else 0.0
    label_h = 0.022 * H if L.labels != "none" else 0.0
    avail_w = W - 2 * margin
    avail_h = H - 2 * margin - title_h
    n = len(images)
    cell, cols, rows = _grid(n, avail_w, avail_h, gutter, L.columns)
    # Platz fuer Beschriftung unter jeder Figur
    fig = cell - label_h

    # Titel
    top = H / 2 - margin
    if L.title:
        _text(L.title, title_h * 0.55, 0, top - title_h * 0.35, text_mat, font, col)
        if L.subtitle:
            _text(L.subtitle.format(plate=roman(plate_no), n=plate_no), title_h * 0.25, 0,
                  top - title_h * 0.85, text_mat, font, col)

    grid_h = rows * cell + (rows - 1) * gutter
    y0 = top - title_h - (avail_h - grid_h) / 2  # Raster vertikal zentrieren
    for i, path in enumerate(images):
        r, c = divmod(i, cols)
        in_row = min(cols, n - r * cols)  # letzte Reihe mittig
        row_w = in_row * cell + (in_row - 1) * gutter
        x = -row_w / 2 + c * (cell + gutter) + cell / 2
        y = y0 - r * (cell + gutter) - fig / 2

        img = bpy.data.images.load(str(path))
        px = max(int(fig), 8)
        if img.size[0] > px * 1.5:
            img.scale(px, px)  # spart Speicher, Tafel braucht nicht die volle Aufloesung
        bpy.ops.mesh.primitive_plane_add(size=fig, location=(x, y, 0))
        plane = bpy.context.active_object
        plane.data.materials.append(_image_material(img, L.fade_edges))
        if L.labels != "none":
            label = str(first_fig + i) if L.labels == "number" else f"Seed {_seed_of(path)}"
            _text(label, label_h * 0.6, x, y - fig / 2 - label_h * 0.45, text_mat, font, col)

    world = bpy.data.worlds.new("Tafel")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*[_srgb_to_linear(c) for c in L.background], 1.0)
    bg.inputs["Strength"].default_value = 1.0

    cam_data = bpy.data.cameras.new("Tafel")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(W, H)
    cam = bpy.data.objects.new("Tafel", cam_data)
    cam.location = (0, 0, 10)
    col.objects.link(cam)
    scene.camera = cam

    r = scene.render
    r.engine = "CYCLES"
    setup_device(L.device)
    r.resolution_x = int(round(W))
    r.resolution_y = int(round(H))
    r.resolution_percentage = 100
    scene.cycles.samples = 8 if preview else L.samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.transparent_max_bounces = 4
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    im = r.image_settings
    im.file_format = "TIFF"
    im.color_mode = "RGB"
    im.color_depth = "16"
    im.tiff_codec = "DEFLATE"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    r.filepath = str(out_file)
    r.use_file_extension = False
    bpy.ops.render.render(write_still=True)
    set_tiff_dpi(out_file, L.dpi * scale)
    print(f"TAFEL {out_file} ({n} Figuren, {cols}x{rows})")
