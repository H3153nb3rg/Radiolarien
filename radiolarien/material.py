"""SEM-Look: Graustufen-Material mit Kantenaufhellung und Ambient Occlusion.

Ein Rasterelektronenmikroskop zeigt Kanten und schraeg stehende Flaechen hell,
Poren dunkel. Nachgebildet mit:
  * diffusem Grundmaterial (Principled BSDF),
  * zusaetzlicher Emission, die mit flacherem Blickwinkel staerker wird (Layer Weight "Facing"),
  * Ambient Occlusion, die Poren und Stachelbasen abdunkelt,
  * feiner Noise-Bump-Struktur.
"""

from __future__ import annotations

import bpy

from .config import Look


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _set(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value


def radiolarian_material(look: Look) -> bpy.types.Material:
    mat = bpy.data.materials.new("Radiolar-SEM")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    if look.mode == "color":
        base_rgb = [_srgb_to_linear(c) for c in look.tint[:3]]
    else:
        g = _srgb_to_linear(look.brightness)
        base_rgb = [g, g, g]

    # Ambient Occlusion -> dunkelt Grundfarbe in Poren ab
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.location = (-600, 200)
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.15
    ao.inputs["Color"].default_value = (*base_rgb, 1.0)

    ao_mix = nodes.new("ShaderNodeMixRGB")  # bewusst MixRGB: in 4.x und 5.x vorhanden
    ao_mix.location = (-350, 200)
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Fac"].default_value = look.ao_strength
    ao_mix.inputs["Color1"].default_value = (*base_rgb, 1.0)
    links.new(ao.outputs["AO"], ao_mix.inputs["Color2"])

    # feine Struktur
    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-600, -250)
    noise.inputs["Scale"].default_value = 60.0
    noise.inputs["Detail"].default_value = 6.0
    bump = nodes.new("ShaderNodeBump")
    bump.location = (-350, -250)
    bump.inputs["Strength"].default_value = look.bump
    bump.inputs["Distance"].default_value = 0.01
    links.new(noise.outputs["Fac"], bump.inputs["Height"])

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-50, 150)
    links.new(ao_mix.outputs["Color"], bsdf.inputs["Base Color"])
    _set(bsdf, "Roughness", look.roughness)
    _set(bsdf, "Specular IOR Level", 0.3)
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    # Kantenaufhellung
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.location = (-350, -50)
    lw.inputs["Blend"].default_value = 0.35
    links.new(bump.outputs["Normal"], lw.inputs["Normal"])
    power = nodes.new("ShaderNodeMath")
    power.location = (-150, -50)
    power.operation = "POWER"
    power.inputs[1].default_value = 2.0
    links.new(lw.outputs["Facing"], power.inputs[0])

    emis = nodes.new("ShaderNodeEmission")
    emis.location = (150, -150)
    edge_rgb = [min(1.0, c * 1.6 + 0.15) for c in base_rgb]
    emis.inputs["Color"].default_value = (*edge_rgb, 1.0)
    strength = nodes.new("ShaderNodeMath")
    strength.location = (50, -50)
    strength.operation = "MULTIPLY"
    strength.inputs[1].default_value = look.edge_glow * 0.6
    links.new(power.outputs["Value"], strength.inputs[0])
    links.new(strength.outputs["Value"], emis.inputs["Strength"])

    add = nodes.new("ShaderNodeAddShader")
    add.location = (600, 0)
    links.new(bsdf.outputs["BSDF"], add.inputs[0])
    links.new(emis.outputs["Emission"], add.inputs[1])
    links.new(add.outputs["Shader"], out.inputs["Surface"])
    return mat


def ground_material(brightness: float) -> bpy.types.Material:
    mat = bpy.data.materials.new("Untergrund")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    g = _srgb_to_linear(brightness)
    bsdf.inputs["Base Color"].default_value = (g, g, g, 1.0)
    _set(bsdf, "Roughness", 0.9)
    _set(bsdf, "Specular IOR Level", 0.1)
    return mat
