"""Prozedurale Geometrie der Radiolarien.

Ablauf fuer den Bauplan "spumellaria" (kugelige Gitterschale):

1. Punkte gleichmaessig auf der Kugel verteilen (Fibonacci-Gitter) und je nach
   ``irregularity`` verwackeln. Jeder Punkt wird spaeter ein Loch.
2. Konvexe Huelle -> Dreiecksnetz; dessen Dual ist ein Voronoi-Gitter auf der
   Kugel mit unregelmaessigen 5- bis 7-eckigen Zellen.
3. Jede Zelle wird nach innen eingerueckt (zufaellige Lochgroesse), die Mitte
   bleibt offen. Zwischen den Loechern bleiben die Stege stehen.
4. Solidify (Wandstaerke) + Subdivision Surface runden Loecher und Stege.
5. Stacheln sitzen auf Gitterknoten und zeigen radial nach aussen.

Neue Bauplaene werden in ``TYPES`` registriert und bekommen dieselbe Config.
"""

from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from .config import Shape

GOLDEN = math.pi * (3.0 - math.sqrt(5.0))


def _rng(seed: int, stream: int) -> np.random.Generator:
    # Getrennte Zufallsstroeme: mehr Stacheln aendern nicht die Loecher.
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, stream])


# --------------------------------------------------------------------------- Kugelgitter

def sphere_points(n: int, irregularity: float, rng: np.random.Generator) -> np.ndarray:
    """n Punkte auf der Einheitskugel, Fibonacci-Gitter + Verwacklung."""
    n = max(int(n), 12)
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    theta = GOLDEN * i
    pts = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
    # zufaellige Drehung, damit die Pole nicht immer gleich liegen
    pts = pts @ _random_rotation(rng).T
    spacing = math.sqrt(4.0 * math.pi / n)
    jitter = rng.normal(size=pts.shape) * spacing * 0.35 * float(irregularity)
    pts = pts + jitter
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def spherical_voronoi(points: np.ndarray):
    """Voronoi-Zellen auf der Einheitskugel.

    Rueckgabe: (vertices, cells) mit vertices = Voronoi-Knoten (m x 3, Einheitslaenge)
    und cells = Liste von Knoten-Indexlisten, gegen den Uhrzeigersinn von aussen gesehen.
    """
    bm = bmesh.new()
    verts = [bm.verts.new(Vector(p)) for p in points]
    bmesh.ops.convex_hull(bm, input=verts, use_existing_faces=False)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    face_index = {}
    centers = []
    for f in bm.faces:
        a, b, c = (np.array(v.co) for v in f.verts)
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n)
        if np.dot(n, a + b + c) < 0:  # nach aussen zeigen lassen
            n = -n
        face_index[f.index] = len(centers)
        centers.append(n)
    centers = np.array(centers)

    cells = []
    for v in verts:
        if not v.link_faces:
            continue  # Punkt liegt nicht auf der Huelle (sollte nicht vorkommen)
        site = np.array(v.co)
        # Tangentialbasis zum Sortieren der Zellecken
        helper = np.array([0.0, 0.0, 1.0]) if abs(site[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(helper, site)
        u /= np.linalg.norm(u)
        w = np.cross(site, u)
        ids = [face_index[f.index] for f in v.link_faces]
        angles = [math.atan2(np.dot(centers[k], w), np.dot(centers[k], u)) for k in ids]
        cells.append([k for _, k in sorted(zip(angles, ids))])
    bm.free()
    return centers, cells


def lattice_shell(points_n: int, radius: float, s: Shape, rng: np.random.Generator,
                  elongation: float = 1.0):
    """Baut die Gitterschale als Mesh-Daten (verts, faces) und gibt die Gitterknoten zurueck."""
    sites = sphere_points(points_n, s.irregularity, rng)
    knots, cells = spherical_voronoi(sites)

    # organische Unebenheit: jeder Knoten leicht radial verschoben
    noise = 1.0 + rng.normal(size=len(knots)) * s.surface_noise
    scale = np.array([1.0, 1.0, elongation])
    knot_pos = knots * (radius * noise)[:, None] * scale

    verts = [tuple(p) for p in knot_pos]
    faces = []
    lo, hi = sorted((s.hole_min, s.hole_max))
    for cell in cells:
        corners = knot_pos[cell]
        centre = corners.mean(axis=0)
        k = float(rng.uniform(lo, hi))
        k = min(max(k, 0.05), 0.95)
        # Lochrand: zwischen Mitte und Ecken, zurueck auf die Schalenflaeche projiziert
        hole = centre + k * (corners - centre)
        r_corner = np.linalg.norm(corners / scale, axis=1)
        dirs = hole / scale
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        hole = dirs * r_corner[:, None] * scale
        # Zwischenpunkte auf dem Lochrand machen das Loch nach dem Glaetten runder
        base = len(verts)
        m = len(cell)
        for j in range(m):
            verts.append(tuple(hole[j]))
        for j in range(m):
            a, b = cell[j], cell[(j + 1) % m]
            ha, hb = base + j, base + (j + 1) % m
            faces.append((a, b, hb, ha))
    return verts, faces, knot_pos


# --------------------------------------------------------------------------- Stacheln

def spike_mesh(start: np.ndarray, direction: np.ndarray, length: float, base_r: float,
               blades: int, twist_deg: float, rings: int = 10):
    """Ein spitzer Stachel von ``start`` entlang ``direction``.

    blades = 0 -> runder Querschnitt; sonst sternfoermig mit so vielen Kanten.
    """
    d = direction / np.linalg.norm(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    w = np.cross(d, u)

    if blades and blades >= 2:
        n = blades * 2
        prof = [(1.0 if j % 2 == 0 else 0.38) for j in range(n)]
    else:
        n = 12
        prof = [1.0] * n
    verts, faces = [], []
    twist = math.radians(twist_deg)
    for r in range(rings):
        t = r / rings
        # leicht bauchig an der Basis, dann spitz zulaufend
        rad = base_r * (1.0 - t) ** 1.15 * (1.0 + 0.25 * max(0.0, 0.15 - t) / 0.15)
        centre = start + d * length * t
        for j in range(n):
            a = 2 * math.pi * j / n + twist * t
            off = (u * math.cos(a) + w * math.sin(a)) * rad * prof[j]
            verts.append(tuple(centre + off))
    tip = len(verts)
    verts.append(tuple(start + d * length))
    for r in range(rings - 1):
        for j in range(n):
            a = r * n + j
            b = r * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    last = (rings - 1) * n
    for j in range(n):
        faces.append((last + j, last + (j + 1) % n, tip))
    # Boden schliessen (liegt in der Schale verborgen)
    faces.append(tuple(reversed(range(n))))
    return verts, faces


ICO_AXES = np.array([
    (0, 1, 1.618), (0, -1, 1.618), (0, 1, -1.618), (0, -1, -1.618),
    (1, 1.618, 0), (-1, 1.618, 0), (1, -1.618, 0), (-1, -1.618, 0),
    (1.618, 0, 1), (-1.618, 0, 1), (1.618, 0, -1), (-1.618, 0, -1),
], dtype=float)


def choose_spike_knots(knots: np.ndarray, count: int, symmetry: str, rng: np.random.Generator):
    """Waehlt Gitterknoten fuer die Stacheln, moeglichst gleichmaessig verteilt."""
    count = int(min(max(count, 0), len(knots)))
    if count == 0:
        return []
    unit = knots / np.linalg.norm(knots, axis=1, keepdims=True)
    if symmetry == "icosahedral":
        axes = ICO_AXES / np.linalg.norm(ICO_AXES, axis=1, keepdims=True)
        axes = axes @ _random_rotation(rng).T
        chosen = []
        for a in axes[:count]:
            idx = int(np.argmax(unit @ a))
            if idx not in chosen:
                chosen.append(idx)
        return chosen
    # Farthest-Point-Sampling mit etwas Zufall
    chosen = [int(rng.integers(len(unit)))]
    dist = 1.0 - unit @ unit[chosen[0]]
    while len(chosen) < count:
        score = dist * rng.uniform(0.75, 1.0, size=len(dist))
        idx = int(np.argmax(score))
        chosen.append(idx)
        dist = np.minimum(dist, 1.0 - unit @ unit[idx])
    return chosen


# --------------------------------------------------------------------------- Blender-Objekte

def _mesh_object(name: str, verts, faces, collection) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate(clean_customdata=False)
    mesh.update()
    # Normalen nach aussen richten
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _merge(parts):
    verts, faces = [], []
    for v, f in parts:
        off = len(verts)
        verts.extend(v)
        faces.extend(tuple(i + off for i in face) for face in f)
    return verts, faces


def build_spumellaria(s: Shape, collection) -> list[bpy.types.Object]:
    R = s.radius
    shell_parts = []
    verts, faces, knots = lattice_shell(s.cells, R, s, _rng(s.seed, 1), s.elongation)
    shell_parts.append((verts, faces))

    inner_knots = None
    if s.inner_shell:
        iv, if_, inner_knots = lattice_shell(s.inner_cells, R * s.inner_radius, s, _rng(s.seed, 2),
                                             s.elongation)
        shell_parts.append((iv, if_))

    shell = _mesh_object("Schale", *_merge(shell_parts), collection)
    solid = shell.modifiers.new("Wandstaerke", "SOLIDIFY")
    solid.thickness = s.wall_thickness * R
    solid.offset = -1.0
    solid.use_even_offset = True
    solid.use_rim = True
    if s.smooth_levels > 0:
        sub = shell.modifiers.new("Glaetten", "SUBSURF")
        sub.levels = s.smooth_levels
        sub.render_levels = s.smooth_levels

    # Stacheln
    rng = _rng(s.seed, 3)
    spike_parts = []
    chosen = choose_spike_knots(knots, s.spike_count, s.spike_symmetry, rng)
    lo, hi = sorted((s.spike_length_min, s.spike_length_max))
    for idx in chosen:
        p = knots[idx]
        d = p / np.linalg.norm(p)
        if s.inner_shell:
            # radialer Stab von der Innenschale bis durch die Aussenschale
            start = d * R * s.inner_radius * 0.98
            outward = np.linalg.norm(p) - np.linalg.norm(start)
        else:
            start = p - d * s.wall_thickness * R * 1.5
            outward = s.wall_thickness * R * 1.5
        length = outward + float(rng.uniform(lo, hi)) * R
        base = s.spike_base * R * float(rng.uniform(0.8, 1.2))
        twist = s.spike_twist * float(rng.uniform(0.5, 1.5)) * (1 if rng.random() < 0.5 else -1)
        spike_parts.append(spike_mesh(start, d, length, base, s.spike_blades, twist))

    # kleine Dornen auf den Gitterknoten
    rng_sp = _rng(s.seed, 4)
    if s.spinule_prob > 0:
        taken = set(chosen)
        for idx, p in enumerate(knots):
            if idx in taken or rng_sp.random() > s.spinule_prob:
                continue
            d = p / np.linalg.norm(p)
            start = p - d * s.wall_thickness * R
            length = s.wall_thickness * R + s.spinule_length * R * float(rng_sp.uniform(0.5, 1.2))
            spike_parts.append(spike_mesh(start, d, length, s.spike_base * R * 0.35, 0, 0, rings=5))

    objects = [shell]
    if spike_parts:
        spikes = _mesh_object("Stacheln", *_merge(spike_parts), collection)
        sub = spikes.modifiers.new("Glaetten", "SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        objects.append(spikes)

    if s.fuse:
        objects = [_fuse(objects, s.fuse_voxel * R, collection)]
    return objects


def _fuse(objects, voxel: float, collection) -> bpy.types.Object:
    """Wendet Modifier an, vereint alles und verschmilzt per Voxel-Remesh."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        bm.from_mesh(ev.to_mesh())
        ev.to_mesh_clear()
    mesh = bpy.data.meshes.new("Radiolar")
    bm.to_mesh(mesh)
    bm.free()
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    fused = bpy.data.objects.new("Radiolar", mesh)
    collection.objects.link(fused)
    rem = fused.modifiers.new("Verschmelzen", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = voxel
    rem.use_smooth_shade = True
    sm = fused.modifiers.new("Weich", "CORRECTIVE_SMOOTH")
    sm.iterations = 4
    sm.smooth_type = "SIMPLE"
    return fused


TYPES = {
    "spumellaria": build_spumellaria,
}


def build(s: Shape, collection) -> list[bpy.types.Object]:
    if s.type not in TYPES:
        raise ValueError(f"Unbekannter Bauplan '{s.type}'. Vorhanden: {', '.join(TYPES)}")
    return TYPES[s.type](s, collection)
