# Radiolarien

Prozedurale Radiolarien (Strahlentierchen), Discoidea, Nassellaria, Acantharia für Blender: Gitterschale mit variablen Löchern und Stacheln, SEM-Look, verstellbares Licht mit Schattenwurf. Export einzelner Tierchen in Druckauflösung und automatische Tafeln im Stil von Haeckels *Kunstformen der Natur*.

![Vier Bauplaene: Spumellaria, Discoidea, Nassellaria, Acantharia](docs/beispiel-formen.png)

Getestet mit Blender **4.2 LTS** und **5.3**. Es werden nur Blender-eigene Module gebraucht (bpy, bmesh, numpy).

## Schnellstart

Alle Befehle laufen über Blender, die Argumente für das Script kommen nach `--`. Unter Windows ist `blender` z. B. `"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"`.

```bash
# Vorschau (klein, CPU, ca. 20 s) zum Ausprobieren
blender -b -P radiolarian.py -- render --seed 42 --preview

# Final: 5953 x 5953 px (420 x 420 mm bei 360 dpi), GPU, TIFF 16 bit
blender -b -P radiolarian.py -- render --seed 42

# Preset plus einzelne Änderungen
blender -b -P radiolarian.py -- render --preset presets/dornig.json --seed 7 \
        --set shape.cells=300 --set light.azimuth=200

# Viele Tierchen automatisch, dann zu Tafeln zusammensetzen
blender -b -P radiolarian.py -- batch batch/beispiel.json
blender -b -P radiolarian.py -- plate --input renders/beispiel

# Mit Oberfläche: Szene aufbauen und in Blender ansehen/drehen (ohne GPU möglich)
blender -P radiolarian.py -- build --seed 42 --preview
```

Ergebnisse landen in `renders/`. Neben jedem Bild liegt eine `.json` mit allen Parametern. Mit `--preset renders/radiolar_00042.json` lässt sich genau dieses Tierchen später wieder rendern, z. B. erst als Vorschau auf dem Laptop, dann final auf dem Rechner mit der RTX 4060 Ti.

## Arbeitsweise

1. **Entwerfen ohne GPU:** `--preview` rendert 800 px mit 48 Samples auf der CPU. Seed und Parameter so lange ändern, bis die Form passt. `--set render.preview_size_px=400` macht es noch schneller.
2. **Final rendern:** Dieselben Parameter ohne `--preview` aufrufen. `render.device` steht auf `AUTO`: Das Script sucht OptiX, dann CUDA, und nimmt sonst die CPU. Im Log steht, welches Gerät benutzt wurde.
3. **Serie und Tafel:** In einer Batch-Datei Seeds und Variationsbereiche festlegen, rendern, dann `plate` aufrufen.

## Formen (Baupläne)

Gewählt mit `shape.type` oder über ein Preset:

| `shape.type` | Form | Preset | eigene Parameter |
| --- | --- | --- | --- |
| `spumellaria` | kugelige Gitterschale, Stacheln rundum, optional Innenschale | `standard`, `doppelschale`, `dornig` | `elongation`, `inner_*` |
| `discoidea` | flache, linsenförmige Gitterscheibe mit Stacheln am Rand, schräg gezeigt | `scheibe` | `flatness` |
| `nassellaria` | Glocke/Helm aus mehreren Segmenten, offene Mündung, Apikalhorn, Füße | `nassellaria` | `nass_height`, `nass_segments`, `nass_constriction`, `nass_mouth`, `nass_bell`, `nass_flare`, `nass_feet` |
| `acantharia` | kleine Zentralkapsel mit 20 kräftigen Stacheln nach Müllers Gesetz | `acantharia` | `acantharia_core` |

Alle Formen teilen Lochgitter-, Stachel- und Look-Parameter. `shape.rotation` dreht die Form zusätzlich (Grad um X, Y, Z), z. B. um eine Glocke schräg zu zeigen. Die gemischte Batch-Datei [`batch/gemischt.json`](batch/gemischt.json) zieht die Form zufällig pro Seed.

## Parameter

Alle Werte stehen mit Kommentar in [`radiolarien/config.py`](radiolarien/config.py). Längen sind relativ zum Schalenradius angegeben.

| Gruppe | Parameter | Wirkung |
| --- | --- | --- |
| `shape` | `seed` | Zufallszahl; gleicher Seed + gleiche Werte = gleiches Tierchen |
| `shape` | `cells` | Anzahl Gitterzellen = Anzahl Löcher |
| `shape` | `irregularity` | 0 = gleichmäßiges Gitter, 1 = sehr unregelmäßig |
| `shape` | `hole_min`, `hole_max` | Lochgröße als Anteil der Zelle (größer = dünnere Stege) |
| `shape` | `wall_thickness`, `smooth_levels` | Wandstärke, Rundung von Löchern und Stegen |
| `shape` | `elongation` | Streckung der Kugel (1 = rund) |
| `shape` | `body_irregularity` | große, weiche Beulen: 0 = ideale Kugel, 0,15 = deutlich unregelmäßig |
| `shape` | `hole_jitter` | unregelmäßige Lochränder |
| `shape` | `inner_shell`, `inner_radius`, `inner_cells` | zweite, innere Gitterschale |
| `shape` | `spike_count`, `spike_length_min/max`, `spike_base` | Anzahl, Länge und Dicke der Stacheln |
| `shape` | `spike_blades`, `spike_twist` | 0 = rund, 3 = dreikantig; Drall der Grate in Grad |
| `shape` | `spike_bend`, `spike_wave`, `spike_tilt` | Biegung, leichte S-Krümmung und Schräglage der Stacheln |
| `shape` | `spike_flare`, `spike_flare_length`, `spike_base_irregularity` | breite, lappige Stachelbasis und wie weit sie ausläuft |
| `shape` | `spike_tip`, `spike_wobble` | abgerundete Spitze (0 = nadelspitz), ungleichmäßige Dicke |
| `shape` | `spike_symmetry` | `random` oder `icosahedral` (12 regelmäßige Achsen) |
| `shape` | `spinule_prob`, `spinule_length` | kleine Dornen auf den Gitterknoten |
| `shape` | `fuse` | Schale und Stacheln per Voxel verschmelzen (organischer, langsamer) |
| `look` | `mode` | `sem` (Graustufen) oder `color` mit `tint` |
| `look` | `edge_glow`, `ao_strength`, `brightness`, `bump` | SEM-Kantenaufhellung, Porenschatten, Helligkeit, Struktur |
| `light` | `azimuth`, `elevation` | Richtung und Höhe des Hauptlichts in Grad |
| `light` | `softness`, `strength`, `fill_strength` | Schattenhärte, Helligkeit, Fülllicht |
| `light` | `background` | `gray` (sichtbarer Untergrund) oder `transparent` (nur Schatten, mit Alpha) |
| `light` | `ground_color`, `ground_gap`, `margin` | Untergrund-Helligkeit, Abstand (Schattenversatz), Bildrand |
| `light` | `frame_shadow` | Bildausschnitt so wählen, dass der Schatten ganz im Bild liegt (Standard: an) |
| `render` | `size_px`, `dpi`, `samples`, `device` | Kantenlänge, dpi-Angabe in der Datei, Qualität, CPU/GPU |
| `render` | `file_format`, `color_mode`, `view_transform` | TIFF/PNG (16 bit), RGB/BW, `Standard`/`AgX` |

Presets in [`presets/`](presets): `standard`, `doppelschale`, `dornig`, `farbig-transparent`, `scheibe`, `nassellaria`, `acantharia`.

## Batch und Tafeln

Eine Batch-Datei ([Beispiel](batch/beispiel.json)) enthält ein Basis-Preset, die Seeds und Variationen:

```json
"vary": {
  "shape.cells":       {"range": [60, 260]},
  "shape.inner_shell": {"choice": [false, true]}
}
```

`range` zieht gleichverteilt (ganzzahlig, wenn der Parameter ganzzahlig ist), `choice` wählt einen der Werte. Jeder Seed bekommt reproduzierbar eigene Werte. `--skip-existing` überspringt fertige Bilder, so kann ein abgebrochener Lauf weitergehen.

`plate` setzt die Bilder eines Ordners in ein Raster auf A2 hoch (5953 × 8419 px) mit Titel, Tafelnummer (römisch) und Figurennummern. Mehr Bilder als `per_plate` (Standard 12) ergeben mehrere Tafeln. Für Tafeln am besten mit `light.background=transparent` rendern; die Bildränder werden weich in den Tafelhintergrund ausgeblendet.

```bash
blender -b -P radiolarian.py -- plate --input renders/beispiel \
        --set title="Radiolaria" --set per_plate=9 --set labels=seed \
        --set background=[0.93,0.91,0.86] --set text_color=[0.2,0.2,0.2]
```

![Beispiel-Tafel (Vorschau)](docs/beispiel-tafel.png)

## Druck

* A2 bei 360 dpi: 5953 × 8419 px. Das Einzeltier ist quadratisch mit 5953 px Kante (420 × 420 mm).
* TIFF 16 bit RGB, verlustfrei (Deflate), mit 360 dpi in der Datei. Eine Umwandlung nach CMYK übernimmt die Druckerei oder ein Bildprogramm.
* Rechenzeit final: abhängig von GPU und Samples. Auf einer RTX 4060 Ti grob einige Minuten pro Bild (Schätzung, noch nicht gemessen). `render.samples` senken spart Zeit, der Denoiser glättet das Rauschen.

## Aufbau

| Datei | Aufgabe |
| --- | --- |
| `radiolarian.py` | Einstieg für Blender |
| `radiolarien/config.py` | Parameter, Presets, Batch-Variation |
| `radiolarien/geometry.py` | Voronoi-Gitterschale, Löcher, Stacheln, Bauplan-Register `TYPES` |
| `radiolarien/material.py` | SEM-Shader, Untergrund |
| `radiolarien/scene.py` | Licht-Rig, Schattenfläche, Kamera mit Auto-Framing |
| `radiolarien/render.py` | Cycles, GPU-Auswahl, Export, dpi |
| `radiolarien/plate.py` | Haeckel-Tafeln |
| `tests/smoke_test.py` | Schnelltest: `blender -b -P tests/smoke_test.py` |

Neue Baupläne kommen als Funktion in `geometry.TYPES` dazu. `lattice_shell` überträgt das Lochgitter auf jede Fläche, die sich als Abbildung von Kugelrichtungen schreiben lässt (siehe `build_nassellaria`).
