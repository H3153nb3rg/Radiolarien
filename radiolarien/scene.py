"""Szene: Tierchen, Untergrund fuer den Schatten, Licht-Rig, Kamera, Welt.

Aufbau wie ein Praeparat auf einem Probenteller: das Tierchen schwebt ueber einer
Flaeche, die Kamera blickt senkrecht von oben (+Z) darauf. Das Hauptlicht wird mit
Azimut und Elevation relativ zum Untergrund gesteuert, sein Schatten faellt auf
die Flaeche.
"""

from __future__ import annotations

import math

import bpy
from mathutils import Euler, Vector

from . import geometry
from .config import Config
from .material import _srgb_to_linear, ground_material, radiolarian_material


def clear_scene() -> bpy.types.Scene:
    if bpy.app.background:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    else:
        # mit Oberflaeche: Fenster behalten, nur Inhalte leeren
        for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                     bpy.data.cameras, bpy.data.worlds, bpy.data.curves):
            for item in list(coll):
                coll.remove(item)
    scene = bpy.context.scene
    scene.name = "Radiolar"
    return scene


def _sun(name: str, azimuth_deg: float, elevation_deg: float, strength: float,
         angle_deg: float, collection) -> bpy.types.Object:
    light = bpy.data.lights.new(name, "SUN")
    light.energy = strength
    light.angle = math.radians(max(angle_deg, 0.0))
    obj = bpy.data.objects.new(name, light)
    collection.objects.link(obj)
    az = math.radians(azimuth_deg)
    el = math.radians(min(max(elevation_deg, 1.0), 90.0))
    # Richtung, aus der das Licht kommt
    src = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
    obj.location = src * 10.0
    # Sonne leuchtet entlang ihrer lokalen -Z-Achse
    obj.rotation_euler = (-src).to_track_quat("-Z", "Y").to_euler()
    return obj


def _measure(objects):
    """Groesster Abstand von der Bildachse (xy) und tiefster Punkt (z) der fertigen Form."""
    import numpy as np

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    reach, bottom = 0.0, 0.0
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        mesh = ev.to_mesh()
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        co = co.reshape(-1, 3)
        mw = np.array(obj.matrix_world)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        if len(co):
            reach = max(reach, float(np.sqrt((co[:, :2] ** 2).sum(axis=1)).max()))
            bottom = min(bottom, float(co[:, 2].min()))
    return reach, bottom


def build_scene(cfg: Config) -> bpy.types.Scene:
    scene = clear_scene()
    col = scene.collection
    s, lk, li = cfg.shape, cfg.look, cfg.light

    # Tierchen
    objects = geometry.build(s, col)
    mat = radiolarian_material(lk)
    base = Euler([math.radians(a) for a in geometry.BASE_ROTATION.get(s.type, (0, 0, 0))])
    extra = Euler([math.radians(a) for a in (list(s.rotation) + [0, 0, 0])[:3]])
    rot = (extra.to_matrix() @ base.to_matrix()).to_euler()
    for obj in objects:
        obj.data.materials.append(mat)
        obj.rotation_euler = rot

    # tatsaechliche Ausdehnung (mit Stacheln) fuer Kamera und Untergrund
    reach, bottom = _measure(objects)

    # Untergrund
    gap = li.ground_gap * s.radius
    bpy.ops.mesh.primitive_plane_add(size=reach * 40, location=(0, 0, bottom - gap))
    ground = bpy.context.active_object
    ground.name = "Untergrund"
    ground.data.materials.append(ground_material(li.ground_color))
    if li.background == "transparent":
        ground.is_shadow_catcher = True

    # Licht
    _sun("Hauptlicht", li.azimuth, li.elevation, li.strength, li.softness, col)
    if li.fill_strength > 0:
        fill = _sun("Fuelllicht", li.azimuth + 180.0, max(li.elevation, 30.0),
                    li.fill_strength * li.strength, 25.0, col)
        fill.visible_shadow = False  # nur aufhellen, kein zweiter Schatten

    # Welt (Umgebungslicht)
    world = bpy.data.worlds.new("Welt")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    g = _srgb_to_linear(li.ground_color)
    bg.inputs["Color"].default_value = (g, g, g, 1.0)
    bg.inputs["Strength"].default_value = li.ambient / max(g, 1e-3)

    # Kamera: orthografisch von oben, Tierchen mit Rand im Quadrat
    cam_data = bpy.data.cameras.new("Kamera")
    cam_data.type = "ORTHO"
    usable = max(1.0 - 2.0 * li.margin, 0.1)
    frame = reach
    if li.frame_shadow:
        # Schatten ganz ins Bild: Versatz des Schattens + seine (gestreckte) Ausdehnung
        el = math.radians(min(max(li.elevation, 1.0), 90.0))
        height = (gap - bottom)  # Hoehe der Tierchen-Mitte ueber dem Untergrund
        offset = height / math.tan(el)
        frame = max(reach, offset + reach / math.sin(el) * 0.85)
    cam_data.ortho_scale = 2.0 * frame / usable
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("Kamera", cam_data)
    cam.location = (0.0, 0.0, reach + 10.0)
    cam.rotation_euler = Euler((0.0, 0.0, 0.0))
    col.objects.link(cam)
    scene.camera = cam
    return scene
