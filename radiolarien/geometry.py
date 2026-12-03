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

import copy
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


def body_field(seed: int, amount: float, waves: int = 7):
    """Weiche, grossraeumige Verformung der Kugel (Beulen, Abflachungen).

    Rueckgabe: Funktion dirs (n x 3, Einheitsvektoren) -> Radiusfaktor (n,).
    Mehrere Kosinuswellen in zufaelligen Richtungen ergeben eine glatte,
    unregelmaessige Form; Schale und Innenschale nutzen dasselbe Feld.
    """
    rng = _rng(seed, 5)
    axes = rng.normal(size=(waves, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    freq = rng.uniform(0.8, 2.2, size=waves)
    phase = rng.uniform(0, 2 * math.pi, size=waves)
    amp = rng.normal(size=waves) / math.sqrt(waves) * amount

    def field(dirs: np.ndarray) -> np.ndarray:
        return 1.0 + (amp * np.cos((dirs @ axes.T) * freq * math.pi / 2 + phase)).sum(axis=1)

    return field


def sphere_surface(radius: float, s: Shape, elongation: float = 1.0):
    """Kugelige (verformte) Flaeche: Einheitsrichtungen -> Punkte."""
    field = body_field(s.seed, s.body_irregularity)
    scale = np.array([1.0, 1.0, elongation])

    def surface(dirs: np.ndarray) -> np.ndarray:
        return dirs * (radius * field(dirs))[:, None] * scale

    return surface


def lattice_shell(points_n: int, s: Shape, rng: np.random.Generator, surface, keep=None):
    """Baut eine Gitterschale als Mesh-Daten.

    surface: bildet Einheitsrichtungen (n x 3) auf Punkte der Schale ab; so laesst sich
             das Kugelgitter auf Glocken, Scheiben usw. uebertragen.
    keep:    optional, Funktion Zellmittelpunkte (n x 3) -> bool; weggelassene Zellen
             ergeben Oeffnungen (z. B. die Muendung einer Glocke).
    Rueckgabe: verts, faces, knot_pos (alle Gitterknoten), used (Indizes der benutzten Knoten).
    """
    sites = sphere_points(points_n, s.irregularity, rng)
    knots, cells = spherical_voronoi(sites)

    # feine Unebenheit: jeder Knoten leicht verschoben
    noise = 1.0 + rng.normal(size=len(knots)) * s.surface_noise
    knot_pos = surface(knots) * noise[:, None]

    mask = keep(sites) if keep is not None else np.ones(len(sites), dtype=bool)
    verts = [tuple(p) for p in knot_pos]
    faces = []
    used = set()
    lo, hi = sorted((s.hole_min, s.hole_max))
    for site_idx, cell in enumerate(cells):
        k = float(rng.uniform(lo, hi))
        kj = np.clip(k * (1.0 + rng.uniform(-1.0, 1.0, size=len(cell)) * s.hole_jitter), 0.05, 0.95)
        if not mask[site_idx]:
            continue
        used.update(cell)
        # Lochrand im Kugelraum einruecken, dann auf die Flaeche abbilden
        cdirs = knots[cell]
        centre = cdirs.mean(axis=0)
        hole = centre + kj[:, None] * (cdirs - centre)
        hole /= np.linalg.norm(hole, axis=1, keepdims=True)
        hole = surface(hole) * noise[cell][:, None]
        base = len(verts)
        m = len(cell)
        for j in range(m):
            verts.append(tuple(hole[j]))
        for j in range(m):
            a, b = cell[j], cell[(j + 1) % m]
            ha, hb = base + j, base + (j + 1) % m
            faces.append((a, b, hb, ha))
    return verts, faces, knot_pos, sorted(used)


# --------------------------------------------------------------------------- Stacheln

def spike_mesh(start: np.ndarray, direction: np.ndarray, length: float, base_r: float,
               blades: int, twist_deg: float, rng: np.random.Generator, bend_deg: float = 0.0,
               tip: float = 0.2, wobble: float = 0.0, rings: int = 18, root: float = 0.0,
               flare: float = 0.0, flare_length: float = 0.2, base_irregularity: float = 0.0,
               wave: float = 0.0):
    """Ein Stachel von ``start`` entlang ``direction``, natuerlich unregelmaessig.

    blades       0 = runder Querschnitt, sonst Anzahl der (verdrillten) Grate
    twist_deg    Drall der Grate ueber die ganze Laenge
    bend_deg     seitliche Biegung, wave = zusaetzliche leichte S-Kruemmung (Anteil der Laenge)
    tip          Radius der abgerundeten Spitze (Anteil des Basisradius)
    wobble       ungleichmaessige Dicke entlang des Stachels
    root         Anteil der Laenge, der in der Schale steckt (dort beginnt die Verbreiterung)
    flare        Verbreiterung an der Basis (1.5 = Basis 2,5-mal so breit), ueber flare_length auslaufend
    base_irregularity  ungleichmaessige, lappige Basis
    """
    d = direction / np.linalg.norm(direction)
    helper = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, helper)
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    a0 = rng.uniform(0, 2 * math.pi)
    side = u * math.cos(a0) + w * math.sin(a0)       # Richtung der Biegung
    side2 = np.cross(d, side)                         # Richtung der S-Kruemmung
    bend = math.radians(bend_deg) * float(rng.uniform(0.4, 1.0)) * (1 if rng.random() < 0.5 else -1)
    wave_amp = wave * float(rng.uniform(0.3, 1.0)) * (1 if rng.random() < 0.5 else -1)
    wave_freq = float(rng.uniform(1.0, 2.0))

    if blades and blades >= 2:
        n = max(blades * 6, 12)
        # Grate mit Rinnen dazwischen, weich verlaufend
        prof = [0.55 + 0.45 * abs(math.cos(blades * math.pi * j / n)) ** 1.5 for j in range(n)]
    else:
        n = 12
        prof = [1.0] * n
    prof = [p * (1.0 + rng.uniform(-0.06, 0.06)) for p in prof]
    bumps = rng.uniform(-1.0, 1.0, size=4) * wobble
    # lappige Basis: geglaettetes Zufallsprofil rund um den Stachel
    lobes = rng.uniform(-1.0, 1.0, size=n)
    for _ in range(2):
        lobes = (np.roll(lobes, 1) + lobes + np.roll(lobes, -1)) / 3.0
    lobes = lobes / (np.abs(lobes).max() + 1e-9) * base_irregularity

    tip_r = base_r * tip

    def centre(t):
        c = start + d * length * t + side * length * bend * 0.5 * t * t
        return c + side2 * length * wave_amp * math.sin(math.pi * wave_freq * t) * t

    def tangent(t, eps=1e-3):
        v = centre(min(t, 1.0)) - centre(max(t - eps, 0.0))
        return v / np.linalg.norm(v)

    verts, faces = [], []
    twist = math.radians(twist_deg)
    for r in range(rings):
        t = r / (rings - 1)
        taper = (1.0 - t) ** 1.25
        x = max(t - root, 0.0) / max(flare_length, 1e-3)
        fl = math.exp(-3.0 * x * x)                  # 1 an der Schale, auslaufend nach aussen
        lumpy = 1.0 + sum(b * math.sin((k + 1) * math.pi * t * 1.7 + k) for k, b in enumerate(bumps))
        rad = (tip_r + (base_r - tip_r) * taper) * (1.0 + flare * fl) * lumpy
        c = centre(t)
        for j in range(n):
            a = 2 * math.pi * j / n + twist * t
            off = (u * math.cos(a) + w * math.sin(a)) * rad * prof[j] * (1.0 + lobes[j] * fl)
            verts.append(tuple(c + off))
    # abgerundete Kappe statt nadelfeiner Spitze
    c_end, t_end = centre(1.0), tangent(1.0)
    cap = len(verts)
    for j in range(n):
        a = 2 * math.pi * j / n + twist
        off = (u * math.cos(a) + w * math.sin(a)) * tip_r * 0.7 * prof[j]
        verts.append(tuple(c_end + t_end * tip_r * 0.7 + off))
    apex = len(verts)
    verts.append(tuple(c_end + t_end * tip_r * 1.1))
    for r in range(rings):
        nxt = (r + 1) * n if r < rings - 1 else cap
        for j in range(n):
            a = r * n + j
            b = r * n + (j + 1) % n
            faces.append((a, b, nxt + (j + 1) % n, nxt + j))
    for j in range(n):
        faces.append((cap + j, cap + (j + 1) % n, apex))
    faces.append(tuple(reversed(range(n))))  # Boden (liegt in der Schale verborgen)
    return verts, faces


def _tilt(d: np.ndarray, deg: float, rng: np.random.Generator) -> np.ndarray:
    """Kippt eine Richtung zufaellig um bis zu ``deg`` Grad (Stacheln nicht exakt radial)."""
    if deg <= 0:
        return d
    v = d + rng.normal(size=3) * math.radians(deg) * 0.6
    return v / np.linalg.norm(v)


ICO_AXES = np.array([
    (0, 1, 1.618), (0, -1, 1.618), (0, 1, -1.618), (0, -1, -1.618),
    (1, 1.618, 0), (-1, 1.618, 0), (1, -1.618, 0), (-1, -1.618, 0),
    (1.618, 0, 1), (-1.618, 0, 1), (1.618, 0, -1), (-1.618, 0, -1),
], dtype=float)


def choose_spike_knots(knots: np.ndarray, count: int, symmetry: str, rng: np.random.Generator,
                       candidates=None):
    """Waehlt Gitterknoten fuer die Stacheln, moeglichst gleichmaessig verteilt."""
    cand = np.array(candidates if candidates is not None else range(len(knots)), dtype=int)
    count = int(min(max(count, 0), len(cand)))
    if count == 0:
        return []
    unit = knots[cand] / np.linalg.norm(knots[cand], axis=1, keepdims=True)
    if symmetry == "icosahedral":
        axes = ICO_AXES / np.linalg.norm(ICO_AXES, axis=1, keepdims=True)
        axes = axes @ _random_rotation(rng).T
        chosen = []
        for ax in axes[:count]:
            idx = int(cand[int(np.argmax(unit @ ax))])
            if idx not in chosen:
                chosen.append(idx)
        return chosen
    # Farthest-Point-Sampling mit etwas Zufall
    first = int(rng.integers(len(unit)))
    chosen = [first]
    dist = 1.0 - unit @ unit[first]
    while len(chosen) < count:
        score = dist * rng.uniform(0.75, 1.0, size=len(dist))
        i = int(np.argmax(score))
        chosen.append(i)
        dist = np.minimum(dist, 1.0 - unit @ unit[i])
    return [int(cand[i]) for i in chosen]


# --------------------------------------------------------------------------- Blender-Objekte

def _mesh_object(name: str, verts, faces, collection) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate(clean_customdata=False)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    # Normalen nach aussen richten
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


def _spike(s: Shape, start, d, outward: float, extra: float, base: float, rng, *,
           blades=None, flare_scale: float = 1.0):
    """Ein Hauptstachel mit den Einstellungen aus ``s``.

    outward: Laenge, die in der Schale steckt; extra: sichtbare Laenge.
    """
    length = outward + extra
    twist = s.spike_twist * float(rng.uniform(0.6, 1.0)) * (1 if rng.random() < 0.5 else -1)
    return spike_mesh(np.asarray(start, dtype=float), _tilt(d, s.spike_tilt, rng), length, base,
                      s.spike_blades if blades is None else blades, twist, rng, s.spike_bend,
                      s.spike_tip, s.spike_wobble, root=outward / length,
                      flare=s.spike_flare * flare_scale, flare_length=s.spike_flare_length,
                      base_irregularity=s.spike_base_irregularity, wave=s.spike_wave)


def _spinules(s: Shape, knots, used, taken, normal, collection_parts):
    """Kleine Dornen auf zufaellig gewaehlten Gitterknoten."""
    if s.spinule_prob <= 0:
        return
    R = s.radius
    rng = _rng(s.seed, 4)
    for idx in used:
        if idx in taken or rng.random() > s.spinule_prob:
            continue
        p = knots[idx]
        d = normal(p)
        start = p - d * s.wall_thickness * R
        length = s.wall_thickness * R + s.spinule_length * R * float(rng.uniform(0.5, 1.2))
        collection_parts.append(spike_mesh(start, _tilt(d, s.spike_tilt * 2, rng), length,
                                           s.spike_base * R * 0.35, 0, 0, rng, s.spike_bend,
                                           0.35, s.spike_wobble, rings=6,
                                           root=s.wall_thickness * R / length,
                                           flare=s.spike_flare * 0.6, flare_length=0.3,
                                           base_irregularity=s.spike_base_irregularity))


def _assemble(s: Shape, shell_parts, spike_parts, collection) -> list[bpy.types.Object]:
    """Schale(n) mit Wandstaerke + Glaettung, Stacheln, optional verschmolzen."""
    R = s.radius
    shell = _mesh_object("Schale", *_merge(shell_parts), collection)
    solid = shell.modifiers.new("Wandstaerke", "SOLIDIFY")
    solid.thickness = s.wall_thickness * R
    solid.offset = -1.0
    solid.use_even_offset = False  # "even" erzeugt Ausreisser an spitzen Winkeln
    solid.use_quality_normals = True
    solid.use_rim = True
    if s.smooth_levels > 0:
        sub = shell.modifiers.new("Glaetten", "SUBSURF")
        sub.levels = s.smooth_levels
        sub.render_levels = s.smooth_levels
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


def _radial(p):
    return p / np.linalg.norm(p)


# --------------------------------------------------------------------------- Bauplaene

def build_spumellaria(s: Shape, collection, spike_zone: str = "all") -> list[bpy.types.Object]:
    """Kugelige Gitterschale (optional mit Innenschale), Stacheln rundum."""
    R = s.radius
    verts, faces, knots, used = lattice_shell(s.cells, s, _rng(s.seed, 1),
                                              sphere_surface(R, s, s.elongation))
    shell_parts = [(verts, faces)]
    if s.inner_shell:
        iv, if_, _, _ = lattice_shell(s.inner_cells, s, _rng(s.seed, 2),
                                      sphere_surface(R * s.inner_radius, s, s.elongation))
        shell_parts.append((iv, if_))

    rng = _rng(s.seed, 3)
    cand = used
    if spike_zone == "equator":
        # nur Knoten nahe der Randlinie (bei flachen Scheiben)
        z = np.abs(knots[used, 2]) / (np.abs(knots[:, 2]).max() + 1e-9)
        cand = [i for i, zz in zip(used, z) if zz < 0.3] or used
    chosen = choose_spike_knots(knots, s.spike_count, s.spike_symmetry, rng, cand)
    lo, hi = sorted((s.spike_length_min, s.spike_length_max))
    spike_parts = []
    for idx in chosen:
        p = knots[idx]
        d = _radial(p)
        if spike_zone == "equator":
            d = _radial(np.array([p[0], p[1], p[2] * 0.2]))  # in der Scheibenebene
        if s.inner_shell:
            start = _radial(p) * R * s.inner_radius * 0.98  # radialer Stab ab der Innenschale
            outward = float(np.linalg.norm(p - start))
        else:
            start = p - d * s.wall_thickness * R * 1.5
            outward = s.wall_thickness * R * 1.5
        base = s.spike_base * R * float(rng.uniform(0.8, 1.2))
        spike_parts.append(_spike(s, start, d, outward, float(rng.uniform(lo, hi)) * R, base, rng))
    _spinules(s, knots, used, set(chosen), _radial, spike_parts)
    return _assemble(s, shell_parts, spike_parts, collection)


def build_discoidea(s: Shape, collection) -> list[bpy.types.Object]:
    """Flache, linsenfoermige Gitterscheibe mit Stacheln am Rand (Blick auf die Scheibe)."""
    flat = copy.copy(s)
    flat.elongation = s.flatness
    return build_spumellaria(flat, collection, spike_zone="equator")


def _bell_profile(s: Shape):
    """Profil einer Nassellaria-Glocke: s in [0, 1] (0 = Spitze) -> (rho, z).

    Mehrere Segmente (Kopf, Brust, Hinterleib) durch Einschnuerungen getrennt;
    die Glocke weitet sich zur Muendung bei s = nass_mouth.
    """
    R, m = s.radius, s.nass_mouth
    H = s.nass_height * R
    seg = max(int(s.nass_segments), 1)
    rng = _rng(s.seed, 6)
    bounds = [m * (k + rng.uniform(-0.15, 0.15)) / seg for k in range(1, seg)]
    widths = [1.0] + [float(rng.uniform(0.75, 1.3)) for _ in range(seg)]

    def rho(t):
        t = np.asarray(t, dtype=float)
        x = np.clip(t / m, 0, 1.2)
        r = R * np.sin(np.minimum(x, 1.0) * math.pi * 0.5) ** s.nass_bell
        r = r * (1.0 + s.nass_flare * np.clip(x - 0.6, 0, None) ** 2)  # Ausstellen zur Muendung
        for k, b in enumerate(bounds):
            r = r * (1.0 - s.nass_constriction * np.exp(-((t - b) / 0.03) ** 2))
            r = r * np.where(t > b, widths[k + 1], 1.0) ** 0.5
        return r

    def z(t):
        return H * (0.5 - np.asarray(t, dtype=float) / m)

    return rho, z


def build_nassellaria(s: Shape, collection) -> list[bpy.types.Object]:
    """Glocken- oder helmfoermige Gitterschale mit offener Muendung, Apikalhorn und Fuessen."""
    R, m = s.radius, s.nass_mouth
    rho, zf = _bell_profile(s)
    # Kugelparameter -> Glocke, flaechentreu, damit die Loecher ueberall aehnlich gross sind
    T = np.linspace(0.0, 1.0, 4001)
    r_t, z_t = rho(T), zf(T)
    dl = np.hypot(np.gradient(r_t, T), np.gradient(z_t, T))
    area = np.concatenate([[0.0], np.cumsum((r_t[1:] + r_t[:-1]) * 0.5 * (dl[1:] + dl[:-1]) * 0.5 * np.diff(T))])
    area /= area[-1]
    field = body_field(s.seed, s.body_irregularity * 0.6)

    def t_of(dirs):
        u = (1.0 - np.clip(dirs[:, 2], -1, 1)) * 0.5  # Flaechenanteil auf der Kugel ab Nordpol
        return np.interp(u, area, T)

    def surface(dirs):
        t = t_of(dirs)
        phi = np.arctan2(dirs[:, 1], dirs[:, 0])
        r = rho(t) * field(dirs)
        return np.stack([r * np.cos(phi), r * np.sin(phi), zf(t)], axis=1)

    verts, faces, knots, used = lattice_shell(s.cells, s, _rng(s.seed, 1), surface,
                                              keep=lambda sites: t_of(sites) < m)
    rng = _rng(s.seed, 3)
    lo, hi = sorted((s.spike_length_min, s.spike_length_max))
    base = s.spike_base * R
    spike_parts = []
    H = s.nass_height * R
    taken = set()

    # Apikalhorn an der Spitze
    top = np.array([0.0, 0.0, H * 0.5])
    up = np.array([0.0, 0.0, 1.0])
    spike_parts.append(_spike(s, top - up * 0.2 * R, up, 0.2 * R, hi * R, base * 1.3, rng))

    def lateral(p):
        v = np.array([p[0], p[1], 0.0])
        n = np.linalg.norm(v)
        return _radial(v / max(n, 1e-6) + np.array([0, 0, 0.25])) if n > 1e-6 else up

    # Fuesse am Muendungsrand, schraeg nach unten aussen
    if s.nass_feet > 0:
        rim = [i for i in used if knots[i, 2] < zf(m) + 0.15 * H]
        feet = choose_spike_knots(knots, s.nass_feet, "random", rng, rim or used)
        for idx in feet:
            p = knots[idx]
            out = np.array([p[0], p[1], 0.0])
            d = _radial(_radial(out) * 0.6 + np.array([0, 0, -1.0]))
            start = p - d * s.wall_thickness * R * 1.5
            spike_parts.append(_spike(s, start, d, s.wall_thickness * R * 1.5,
                                      float(rng.uniform(lo, hi)) * R * 1.2, base * 1.2, rng))
            taken.add(idx)

    # einige seitliche Dornen am Koerper
    side = [i for i in used if i not in taken]
    for idx in choose_spike_knots(knots, s.spike_count // 4, "random", rng, side):
        p = knots[idx]
        d = lateral(p)
        start = p - d * s.wall_thickness * R * 1.5
        spike_parts.append(_spike(s, start, d, s.wall_thickness * R * 1.5,
                                  float(rng.uniform(lo, hi)) * R * 0.5, base * 0.8, rng))
        taken.add(idx)
    _spinules(s, knots, used, taken, lateral, spike_parts)
    return _assemble(s, [(verts, faces)], spike_parts, collection)


def mueller_axes() -> np.ndarray:
    """20 Stachelrichtungen nach Muellers Gesetz (Acantharia):
    5 Kreise zu je 4 Stacheln bei 0, +-30 und +-60 Grad Breite, versetzt um 45 Grad."""
    dirs = []
    for lat, lon0 in ((0, 0), (30, 45), (-30, 45), (60, 0), (-60, 0)):
        for k in range(4):
            la, lo = math.radians(lat), math.radians(lon0 + 90 * k)
            dirs.append((math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)))
    return np.array(dirs)


def build_acantharia(s: Shape, collection) -> list[bpy.types.Object]:
    """Kleine Zentralkapsel mit 20 kraeftigen, vierkantigen Stacheln (Muellers Gesetz)."""
    R = s.radius
    core = R * s.acantharia_core
    verts, faces, knots, used = lattice_shell(max(s.cells // 4, 16), s, _rng(s.seed, 1),
                                              sphere_surface(core, s))
    rng = _rng(s.seed, 3)
    axes = mueller_axes() @ _random_rotation(_rng(s.seed, 7)).T
    lo, hi = sorted((s.spike_length_min, s.spike_length_max))
    spike_parts = []
    for d in axes:
        jitter = _radial(d + rng.normal(size=3) * 0.03)
        start = jitter * core * 0.2
        outward = core * 0.8
        spike_parts.append(_spike(s, start, jitter, outward, R * (0.6 + float(rng.uniform(lo, hi))),
                                  s.spike_base * R * 1.4 * float(rng.uniform(0.85, 1.15)), rng,
                                  blades=s.spike_blades if s.spike_blades else 4))
    _spinules(s, knots, used, set(), _radial, spike_parts)
    return _assemble(s, [(verts, faces)], spike_parts, collection)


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
    "spumellaria": build_spumellaria,   # kugelige Gitterschale
    "discoidea": build_discoidea,       # flache Scheibe mit Randstacheln
    "nassellaria": build_nassellaria,   # Glocke/Helm mit Muendung, Horn und Fuessen
    "acantharia": build_acantharia,     # 20 Stacheln nach Muellers Gesetz
}

# Grundausrichtung je Bauplan (Grad um X, Y, Z), damit die Form von oben gut lesbar ist
BASE_ROTATION = {
    "nassellaria": (-90.0, 0.0, 0.0),   # Glocke liegt, Spitze zeigt im Bild nach oben
    "discoidea": (55.0, 0.0, 0.0),      # Scheibe schraeg, damit Dicke und Rand sichtbar sind
}


def build(s: Shape, collection) -> list[bpy.types.Object]:
    if s.type not in TYPES:
        raise ValueError(f"Unbekannter Bauplan '{s.type}'. Vorhanden: {', '.join(TYPES)}")
    return TYPES[s.type](s, collection)
