"""Parameter, Presets (JSON) und Variation fuer Batch-Laeufe.

Alle Einstellungen eines Tierchens stecken in einer ``Config`` mit vier Gruppen:
``shape`` (Geometrie), ``look`` (Material), ``light`` (Licht, Schatten, Kamera)
und ``render`` (Aufloesung, Samples, Ausgabe). Gleicher Seed + gleiche Config
ergibt exakt dasselbe Tierchen.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class Shape:
    type: str = "spumellaria"        # Bauplan: spumellaria, discoidea, nassellaria, acantharia
    seed: int = 0
    rotation: list = field(default_factory=lambda: [0.0, 0.0, 0.0])  # zusaetzliche Drehung (Grad X, Y, Z)
    radius: float = 1.0               # Radius der Aussenschale
    elongation: float = 1.0           # Streckung entlang der Hochachse (1 = Kugel)
    cells: int = 120                  # Anzahl Gitterzellen = Anzahl Loecher
    irregularity: float = 0.5         # 0 = gleichmaessiges Gitter, 1 = sehr unregelmaessig
    hole_min: float = 0.55            # kleinste Lochgroesse (Anteil der Zelle)
    hole_max: float = 0.85            # groesste Lochgroesse (Anteil der Zelle)
    hole_jitter: float = 0.12         # Unregelmaessigkeit der Lochraender (0 = exakt eckig eingerueckt)
    wall_thickness: float = 0.035     # Wandstaerke (x Radius)
    surface_noise: float = 0.01       # feine Unebenheit der Schale (x Radius)
    body_irregularity: float = 0.07   # grossraeumige Verformung: 0 = ideale Kugel, 0.15 = deutlich beulig
    smooth_levels: int = 2            # Subdivision-Stufe: rundet Loecher und Stege
    inner_shell: bool = False         # zweite, innere Gitterschale
    inner_radius: float = 0.5         # Radius der Innenschale (x Radius)
    inner_cells: int = 40
    spike_count: int = 20             # Anzahl Hauptstacheln
    spike_length_min: float = 0.3     # x Radius
    spike_length_max: float = 1.2     # x Radius
    spike_base: float = 0.05          # Stachelradius an der Basis (x Radius)
    spike_blades: int = 3             # 0 = rund, 3 = dreikantig, 4 = vierkantig ...
    spike_twist: float = 120.0        # Drall der Grate ueber die Stachellaenge in Grad (hoechstens)
    spike_bend: float = 20.0          # seitliche Biegung der Stacheln in Grad (hoechstens)
    spike_wave: float = 0.03          # leichte S-Kruemmung (Anteil der Laenge)
    spike_flare: float = 1.6          # Verbreiterung der Basis (1.6 = Basis 2,6-mal so breit)
    spike_flare_length: float = 0.22  # wie weit die Verbreiterung auslaeuft (Anteil der Stachellaenge)
    spike_base_irregularity: float = 0.35  # lappige, unregelmaessige Basis
    spike_tilt: float = 5.0           # Abweichung von der radialen Richtung in Grad
    spike_tip: float = 0.3            # Radius der abgerundeten Spitze (Anteil des Basisradius, 0 = nadelspitz)
    spike_wobble: float = 0.08        # ungleichmaessige Dicke entlang des Stachels
    spike_symmetry: str = "random"    # "random" oder "icosahedral" (12 regelmaessige Achsen)
    spinule_prob: float = 0.0         # Anteil der Gitterknoten mit kleinen Dornen
    spinule_length: float = 0.08      # Laenge der kleinen Dornen (x Radius)
    # discoidea (flache Scheibe)
    flatness: float = 0.3             # Dicke der Scheibe im Verhaeltnis zum Durchmesser
    # nassellaria (Glocke/Helm)
    nass_height: float = 2.2          # Hoehe der Glocke (x Radius)
    nass_segments: int = 3            # Anzahl Segmente (Kopf, Brust, Hinterleib ...)
    nass_constriction: float = 0.3    # Tiefe der Einschnuerungen zwischen den Segmenten
    nass_mouth: float = 0.8           # Lage der Muendung (kleiner = weitere Oeffnung)
    nass_bell: float = 0.8            # Profilform: klein = bauchig, gross = spitz zulaufend
    nass_flare: float = 0.3           # Ausstellen zur Muendung hin
    nass_feet: int = 3                # Fuesse am Muendungsrand
    # acantharia (20 Stacheln)
    acantharia_core: float = 0.3      # Groesse der Zentralkapsel (x Radius)
    fuse: bool = False                # Schale + Stacheln per Voxel-Remesh verschmelzen (langsam)
    fuse_voxel: float = 0.008         # Voxelgroesse fuer fuse (x Radius)


@dataclass
class Look:
    mode: str = "sem"                 # "sem" = Graustufen, "color" = eingefaerbt
    tint: list = field(default_factory=lambda: [0.85, 0.65, 0.35])  # Farbe fuer mode "color"
    brightness: float = 0.55          # Grundhelligkeit der Schale
    edge_glow: float = 1.4            # SEM-Kantenaufhellung
    ao_strength: float = 0.8          # Abdunkeln von Poren und Ecken
    roughness: float = 0.55
    bump: float = 0.25                # feine Oberflaechenstruktur


@dataclass
class Light:
    azimuth: float = 135.0            # Richtung des Hauptlichts in Grad (0 = von rechts, 90 = von oben im Bild)
    elevation: float = 70.0           # Hoehe ueber dem Untergrund in Grad (90 = senkrecht von vorn)
    softness: float = 4.0             # Winkelgroesse der Lichtquelle in Grad: klein = harter Schatten
    strength: float = 4.0
    fill_strength: float = 0.15       # Fuelllicht von der Gegenseite (0 = aus)
    ambient: float = 0.05             # Umgebungslicht
    background: str = "gray"          # "gray" = sichtbarer Untergrund, "transparent" = nur Schatten mit Alpha
    ground_color: float = 0.10        # Helligkeit des Untergrunds (0..1, sRGB)
    ground_gap: float = 0.25          # Abstand Tierchen-Untergrund (x Radius): weiter = Schatten versetzter
    frame_shadow: bool = True         # Bildausschnitt so waehlen, dass der Schatten ganz hineinpasst
    margin: float = 0.10              # Rand um das Tierchen (Anteil der Bildbreite je Seite)


@dataclass
class Render:
    size_px: int = 5953               # Kantenlaenge des quadratischen Bildes (5953 px = 420 mm @ 360 dpi)
    dpi: int = 360
    samples: int = 512
    device: str = "AUTO"              # "AUTO" (GPU wenn vorhanden), "GPU" oder "CPU"
    preview: bool = False             # Vorschau: kleine Aufloesung, wenige Samples, CPU-tauglich
    preview_size_px: int = 800
    preview_samples: int = 48
    file_format: str = "TIFF"         # "TIFF" oder "PNG", jeweils 16 bit
    color_mode: str = "RGB"           # "RGB" oder "BW"; bei transparentem Hintergrund immer mit Alpha
    view_transform: str = "Standard"  # Blender-Farbverwaltung; "AgX" fuer weichere Lichter


SECTIONS = {"shape": Shape, "look": Look, "light": Light, "render": Render}


@dataclass
class Config:
    shape: Shape = field(default_factory=Shape)
    look: Look = field(default_factory=Look)
    light: Light = field(default_factory=Light)
    render: Render = field(default_factory=Render)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Config":
        cfg = cls()
        cfg.update(data or {})
        return cfg

    def update(self, data: dict) -> None:
        for section, values in data.items():
            if section.startswith("_"):
                continue  # Kommentare in JSON-Dateien
            if section not in SECTIONS:
                raise KeyError(f"Unbekannte Gruppe '{section}' (erlaubt: {', '.join(SECTIONS)})")
            target = getattr(self, section)
            for key, value in values.items():
                if key.startswith("_"):
                    continue
                self.set(f"{section}.{key}", value)

    def set(self, dotted: str, value: Any) -> None:
        section, _, key = dotted.partition(".")
        if section not in SECTIONS or not key:
            raise KeyError(f"Parameter '{dotted}' muss die Form gruppe.name haben, z. B. shape.cells")
        target = getattr(self, section)
        names = {f.name: f for f in fields(target)}
        if key not in names:
            raise KeyError(f"Unbekannter Parameter '{dotted}'. Moeglich: {', '.join(names)}")
        current = getattr(target, key)
        setattr(target, key, _coerce(value, current))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def _coerce(value: Any, current: Any) -> Any:
    """Wandelt Text von der Kommandozeile in den Typ des Standardwerts."""
    if isinstance(value, str) and not isinstance(current, str):
        text = value.strip()
        if isinstance(current, bool):
            if text.lower() in ("1", "true", "ja", "yes", "on"):
                return True
            if text.lower() in ("0", "false", "nein", "no", "off"):
                return False
            raise ValueError(f"'{value}' ist kein Wahrheitswert")
        if isinstance(current, list):
            return [float(x) for x in text.strip("[]").split(",")]
        value = json.loads(text)
    if isinstance(current, bool):
        return bool(value)
    if isinstance(current, int):
        return int(round(float(value)))
    if isinstance(current, float):
        return float(value)
    if isinstance(current, list):
        return [float(x) for x in value]
    return value


def load_config(preset: str | Path | None = None, overrides: list[str] | None = None,
                seed: int | None = None) -> Config:
    cfg = Config()
    if preset:
        cfg.update(json.loads(Path(preset).read_text(encoding="utf-8")))
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set erwartet gruppe.name=wert, bekam '{item}'")
        cfg.set(key.strip(), value)
    if seed is not None:
        cfg.shape.seed = seed
    return cfg


# --------------------------------------------------------------------------- Batch

def resolve_variation(base: Config, vary: dict, seed: int) -> Config:
    """Zieht fuer einen Seed zufaellige Werte aus den Variationsangaben.

    ``vary`` bildet "gruppe.name" auf eine der Formen ab:
      {"range": [min, max]}      gleichverteilt (ganzzahlig, wenn der Parameter ganzzahlig ist)
      {"choice": [a, b, c]}      eine der Moeglichkeiten
    """
    cfg = copy.deepcopy(base)
    rng = random.Random(f"vary-{seed}")
    for dotted in sorted(vary):
        spec = vary[dotted]
        section, _, key = dotted.partition(".")
        current = getattr(getattr(cfg, section), key)
        if "choice" in spec:
            value = rng.choice(spec["choice"])
        elif "range" in spec:
            lo, hi = spec["range"]
            if isinstance(current, int) and not isinstance(current, bool):
                value = rng.randint(int(lo), int(hi))
            else:
                value = rng.uniform(float(lo), float(hi))
        else:
            raise ValueError(f"Variation fuer '{dotted}' braucht 'range' oder 'choice'")
        cfg.set(dotted, value)
    cfg.shape.seed = seed
    # Plausibilitaet: min <= max
    s = cfg.shape
    if s.hole_min > s.hole_max:
        s.hole_min, s.hole_max = s.hole_max, s.hole_min
    if s.spike_length_min > s.spike_length_max:
        s.spike_length_min, s.spike_length_max = s.spike_length_max, s.spike_length_min
    return cfg


def batch_seeds(spec: dict) -> list[int]:
    seeds = spec.get("seeds", {"from": 1, "count": 12})
    if isinstance(seeds, list):
        return [int(s) for s in seeds]
    return list(range(int(seeds.get("from", 1)), int(seeds.get("from", 1)) + int(seeds["count"])))
