"""Headless Blender 4.0 script to build realistic, heroic-proportion 3D rigged
characters (Hero, Mysterious Rival) with clean aligned-roll skeletal armatures,
seamless joint weighting, and baked combat/meditation NLA animations, plus an
anatomical X-Ray Kundalini Spine/Ribcage/Chakra mesh.

Run with:
  blender --background --python scripts/blender/build_characters.py
"""

import math
import os
import bpy
import bmesh
from mathutils import Vector, Euler, Matrix

OUT_DIR = "/home/antigravity/dhyana-game/assets/models"
PREVIEW_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f3a28ffe-543c-4583-b8e3-3cd54fd099e9/scratch"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(name, base_color, roughness=0.55, metallic=0.0, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def create_loft_mesh(name, rings, segments=18, cap_ends=True, mat=None, subdiv=1):
    """Build a smooth organic mesh from rings of ((cx,cy,cz), rx, ry[, shape_fn])."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    vert_rings = []
    for ring in rings:
        center = Vector(ring[0])
        rx = ring[1]
        ry = ring[2]
        shape = ring[3] if len(ring) > 3 else None
        v_ring = []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            ca, sa = math.cos(ang), math.sin(ang)
            r_x, r_y = rx, ry
            if shape == "chest":
                # Subtle pectoral fullness in front (-Y) and lat flare on sides
                if sa < 0:
                    r_y *= 1.0 + 0.12 * (abs(ca) ** 0.7) * (-sa)
                else:
                    # Spine groove along back (+Y)
                    r_y *= 1.0 - 0.10 * ((sa) ** 4)
            elif shape == "abs":
                if sa < 0:
                    r_y *= 1.0 + 0.05 * abs(ca)
                else:
                    r_y *= 1.0 - 0.08 * ((sa) ** 4)
            elif shape == "head":
                # Slightly narrower jaw/front, fuller cranium back
                if sa < 0:
                    r_x *= 0.92
            pos = center + Vector((ca * r_x, sa * r_y, 0.0))
            v_ring.append(bm.verts.new(pos))
        vert_rings.append(v_ring)

    for r in range(len(vert_rings) - 1):
        r1, r2 = vert_rings[r], vert_rings[r + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((r1[i], r1[ni], r2[ni], r2[i]))

    if cap_ends and len(vert_rings) >= 2:
        c_bot = bm.verts.new(Vector(rings[0][0]))
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((c_bot, vert_rings[0][ni], vert_rings[0][i]))
        c_top = bm.verts.new(Vector(rings[-1][0]))
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((c_top, vert_rings[-1][i], vert_rings[-1][ni]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    if subdiv > 0:
        mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        mod.levels = subdiv
        mod.render_levels = subdiv
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def create_limb_segment(name, p_start, p_end, r_start, r_mid, r_end, segments=14, mat=None, subdiv=1):
    p0 = Vector(p_start)
    p1 = Vector(p_end)
    axis = p1 - p0
    length = max(axis.length, 0.01)
    z_dir = axis.normalized()
    up_ref = Vector((0, 1, 0)) if abs(z_dir.y) < 0.9 else Vector((1, 0, 0))
    x_dir = up_ref.cross(z_dir).normalized()
    y_dir = z_dir.cross(x_dir).normalized()

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    fracs = [0.0, 0.14, 0.40, 0.72, 1.0]
    radii = [
        (r_start * 0.94, r_start * 0.94),
        (r_start * 1.05, r_start * 1.03),
        (r_mid * 1.08, r_mid * 1.00),
        (r_end * 1.04, r_end * 1.00),
        (r_end * 0.92, r_end * 0.92),
    ]
    vert_rings = []
    for f, (rx, ry) in zip(fracs, radii):
        center = p0 + z_dir * (length * f)
        v_ring = []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            pos = center + x_dir * (math.cos(ang) * rx) + y_dir * (math.sin(ang) * ry)
            v_ring.append(bm.verts.new(pos))
        vert_rings.append(v_ring)

    for r in range(len(vert_rings) - 1):
        r1, r2 = vert_rings[r], vert_rings[r + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((r1[i], r1[ni], r2[ni], r2[i]))

    c0 = bm.verts.new(p0 - z_dir * (r_start * 0.35))
    c1 = bm.verts.new(p1 + z_dir * (r_end * 0.35))
    for i in range(segments):
        ni = (i + 1) % segments
        bm.faces.new((c0, vert_rings[0][ni], vert_rings[0][i]))
        bm.faces.new((c1, vert_rings[-1][i], vert_rings[-1][ni]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    if subdiv > 0:
        mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        mod.levels = subdiv
        mod.render_levels = subdiv
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)

    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def create_sphere(name, center, radius_xyz, segments=14, rings=10, mat=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings, radius=1.0, location=center)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = Vector(radius_xyz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def assign_weight(obj, bone_name, weight=1.0):
    vg = obj.vertex_groups.get(bone_name) or obj.vertex_groups.new(name=bone_name)
    vg.add([v.index for v in obj.data.vertices], weight, "REPLACE")


def assign_blend(obj, bone_a, w_a, bone_b, w_b):
    vg_a = obj.vertex_groups.get(bone_a) or obj.vertex_groups.new(name=bone_a)
    vg_b = obj.vertex_groups.get(bone_b) or obj.vertex_groups.new(name=bone_b)
    idxs = [v.index for v in obj.data.vertices]
    vg_a.add(idxs, w_a, "REPLACE")
    vg_b.add(idxs, w_b, "REPLACE")


def assign_gradient_z(obj, bone_low, bone_high, z_min, z_max):
    vg_a = obj.vertex_groups.get(bone_low) or obj.vertex_groups.new(name=bone_low)
    vg_b = obj.vertex_groups.get(bone_high) or obj.vertex_groups.new(name=bone_high)
    span = max(z_max - z_min, 1e-4)
    for v in obj.data.vertices:
        t = max(0.0, min(1.0, (v.co.z - z_min) / span))
        t = t * t * (3.0 - 2.0 * t)
        if 1.0 - t > 0.001:
            vg_a.add([v.index], 1.0 - t, "REPLACE")
        if t > 0.001:
            vg_b.add([v.index], t, "REPLACE")


def build_armature(scale=1.0):
    """Build a strictly aligned vertical humanoid armature facing -Y (glTF +Z).
    Every vertical bone has local +Z aligned toward -Y (forward), so:
      - Local X rotation = pitch (forward/back swing)
      - Local Y rotation = twist around limb/spine axis
      - Local Z rotation = lateral sway / abduction
    """
    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones
    s = scale

    def add_bone(name, head, tail, parent=None, connected=False, roll_vec=(0.0, -1.0, 0.0)):
        b = eb.new(name)
        b.head = Vector(head) * s
        b.tail = Vector(tail) * s
        b.align_roll(Vector(roll_vec))
        if parent is not None:
            b.parent = eb[parent]
            b.use_connect = connected
        return b

    # Spine chain (strictly vertical along +Z; +Z local points -Y forward)
    add_bone("pelvis", (0.0, 0.0, 0.94), (0.0, 0.0, 1.10))
    add_bone("spine", (0.0, 0.0, 1.10), (0.0, 0.0, 1.28), "pelvis", True)
    add_bone("chest", (0.0, 0.0, 1.28), (0.0, 0.0, 1.48), "spine", True)
    add_bone("neck", (0.0, 0.0, 1.48), (0.0, 0.0, 1.58), "chest", True)
    add_bone("head", (0.0, 0.0, 1.58), (0.0, 0.0, 1.84), "neck", True)

    # Arms (strictly vertical down along -Z from shoulders so X rotation pitches cleanly forward/back!)
    # Note: for a downward bone (-Z) with roll_vec=(0,-1,0), local +X points -X (right) and +Z points -Y (forward).
    for side, sx in [("L", 1.0), ("R", -1.0)]:
        add_bone(f"upper_arm_{side}", (0.225 * sx, 0.0, 1.42), (0.225 * sx, 0.0, 1.12), "chest", False, (0.0, -1.0, 0.0))
        add_bone(f"forearm_{side}", (0.225 * sx, 0.0, 1.12), (0.225 * sx, 0.0, 0.85), f"upper_arm_{side}", True, (0.0, -1.0, 0.0))
        add_bone(f"hand_{side}", (0.225 * sx, 0.0, 0.85), (0.225 * sx, 0.0, 0.74), f"forearm_{side}", True, (0.0, -1.0, 0.0))

    # Legs (strictly vertical down along -Z)
    for side, sx in [("L", 1.0), ("R", -1.0)]:
        add_bone(f"thigh_{side}", (0.105 * sx, 0.0, 0.92), (0.105 * sx, 0.0, 0.50), "pelvis", False, (0.0, -1.0, 0.0))
        add_bone(f"shin_{side}", (0.105 * sx, 0.0, 0.50), (0.105 * sx, 0.0, 0.09), f"thigh_{side}", True, (0.0, -1.0, 0.0))
        add_bone(f"foot_{side}", (0.105 * sx, 0.0, 0.09), (0.105 * sx, -0.17, 0.05), f"shin_{side}", True, (0.0, 0.0, 1.0))

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def build_humanoid_character(is_rival=False):
    clear_scene()
    s = 1.04 if is_rival else 1.0
    arm_obj = build_armature(scale=s)

    if not is_rival:
        mat_skin = make_material("HeroSkin", (0.50, 0.32, 0.22), roughness=0.44)
        mat_cloth = make_material("HeroCloth", (0.08, 0.10, 0.17), roughness=0.76)
        mat_sash = make_material("HeroSash", (0.72, 0.46, 0.11), roughness=0.48, metallic=0.22)
        mat_gold = make_material("HeroGold", (0.92, 0.70, 0.22), roughness=0.25, metallic=0.88)
        mat_hair = make_material("HeroHair", (0.03, 0.025, 0.028), roughness=0.62)
        mat_wrap = make_material("HeroWrap", (0.74, 0.67, 0.54), roughness=0.80)
        mat_glow = make_material(
            "HeroEnergy", (1.0, 0.78, 0.22), roughness=0.18,
            emission=(1.0, 0.74, 0.16), emission_strength=5.0
        )
    else:
        mat_skin = make_material("RivalShadow", (0.035, 0.03, 0.05), roughness=0.90)
        mat_cloth = make_material("RivalCloak", (0.05, 0.05, 0.08), roughness=0.75)
        mat_sash = make_material("RivalArmor", (0.12, 0.11, 0.16), roughness=0.34, metallic=0.70)
        mat_gold = make_material("RivalTrim", (0.52, 0.10, 0.20), roughness=0.28, metallic=0.80)
        mat_hair = make_material("RivalHood", (0.04, 0.038, 0.065), roughness=0.82)
        mat_wrap = make_material("RivalBracer", (0.14, 0.12, 0.18), roughness=0.36, metallic=0.65)
        mat_glow = make_material(
            "RivalEnergy", (0.95, 0.14, 0.34), roughness=0.18,
            emission=(1.0, 0.12, 0.34), emission_strength=6.0
        )

    parts = []

    # 1. Heroic Sculpted Torso (with pectoral & spine-groove anatomical profiles)
    torso_rings = [
        ((0.0, 0.0, 0.87 * s), 0.162 * s, 0.115 * s, None),
        ((0.0, 0.0, 0.96 * s), 0.168 * s, 0.118 * s, None),
        ((0.0, 0.004 * s, 1.07 * s), 0.148 * s, 0.108 * s, "abs"),
        ((0.0, 0.002 * s, 1.19 * s), 0.172 * s, 0.122 * s, "abs"),
        ((0.0, -0.008 * s, 1.33 * s), 0.220 * s, 0.140 * s, "chest"),
        ((0.0, -0.004 * s, 1.43 * s), 0.214 * s, 0.124 * s, "chest"),
        ((0.0, 0.0, 1.49 * s), 0.110 * s, 0.088 * s, None),
    ]
    torso = create_loft_mesh("Torso", torso_rings, segments=20, mat=(mat_sash if is_rival else mat_skin), subdiv=1)
    vg_p = torso.vertex_groups.new(name="pelvis")
    vg_s = torso.vertex_groups.new(name="spine")
    vg_c = torso.vertex_groups.new(name="chest")
    for v in torso.data.vertices:
        z = v.co.z / s
        if z < 1.10:
            t = max(0.0, min(1.0, (z - 0.98) / 0.12))
            vg_p.add([v.index], 1.0 - t, "REPLACE")
            if t > 0.001:
                vg_s.add([v.index], t, "REPLACE")
        elif z < 1.28:
            t = max(0.0, min(1.0, (z - 1.16) / 0.12))
            vg_s.add([v.index], 1.0 - t, "REPLACE")
            if t > 0.001:
                vg_c.add([v.index], t, "REPLACE")
        else:
            vg_c.add([v.index], 1.0, "REPLACE")
    parts.append(torso)

    # 2. Warrior Attire (Hero: diagonal shoulder shawl + belt + pleated martial skirt + gold accents;
    #    Rival: armored pauldrons + dark mantle + glowing crimson chest rune + long cape)
    if not is_rival:
        # Smooth muscular trapezius transition from chest to neck
        traps = create_loft_mesh("HeroTraps", [
            ((0.0, 0.01 * s, 1.41 * s), 0.215 * s, 0.118 * s),
            ((0.0, 0.005 * s, 1.48 * s), 0.145 * s, 0.088 * s),
            ((0.0, 0.0, 1.54 * s), 0.068 * s, 0.064 * s),
        ], segments=18, mat=mat_skin, subdiv=1)
        assign_gradient_z(traps, "chest", "neck", 1.45 * s, 1.53 * s)
        parts.append(traps)

        # Left shoulder draped martial sash/shawl (leaves right shoulder & center spine heroic!)
        shawl = create_limb_segment(
            "ChestShawl",
            (0.18 * s, 0.0, 1.46 * s),
            (-0.15 * s, -0.02 * s, 1.04 * s),
            0.068 * s, 0.056 * s, 0.050 * s,
            segments=12, mat=mat_cloth, subdiv=1
        )
        assign_weight(shawl, "chest", 1.0)
        parts.append(shawl)

        gold_trim = create_limb_segment(
            "ShawlGoldTrim",
            (0.14 * s, -0.03 * s, 1.45 * s),
            (-0.16 * s, -0.04 * s, 1.05 * s),
            0.016 * s, 0.014 * s, 0.014 * s,
            segments=10, mat=mat_gold, subdiv=0
        )
        assign_weight(gold_trim, "chest", 1.0)
        parts.append(gold_trim)

        # Glowing sacred amulet/medallion at solar plexus / belt buckle
        buckle = create_sphere("BeltMedallion", (0.0, -0.128 * s, 0.99 * s), (0.044 * s, 0.018 * s, 0.044 * s), mat=mat_gold)
        assign_weight(buckle, "pelvis", 1.0)
        parts.append(buckle)

        # Subtle glowing Kundalini spine trace nodes on Hero's exposed back!
        for idx, z_node in enumerate([1.06, 1.16, 1.27, 1.38]):
            node = create_sphere(f"BackSpineGlow_{idx}", (0.0, 0.126 * s, z_node * s), (0.014 * s, 0.008 * s, 0.024 * s), mat=mat_glow)
            assign_weight(node, "chest" if z_node > 1.22 else "spine", 1.0)
            parts.append(node)

        belt = create_loft_mesh("WaistBelt", [
            ((0.0, 0.0, 0.92 * s), 0.178 * s, 0.128 * s),
            ((0.0, 0.0, 1.00 * s), 0.176 * s, 0.126 * s),
            ((0.0, 0.0, 1.06 * s), 0.164 * s, 0.120 * s),
        ], segments=20, mat=mat_sash, subdiv=1)
        assign_weight(belt, "pelvis", 1.0)
        parts.append(belt)

        # Draped martial loin / hip wrap (open enough at sides for dynamic leg movement!)
        skirt = create_loft_mesh("HipWrap", [
            ((0.0, 0.0, 0.64 * s), 0.210 * s, 0.148 * s),
            ((0.0, 0.0, 0.78 * s), 0.192 * s, 0.138 * s),
            ((0.0, 0.0, 0.94 * s), 0.175 * s, 0.126 * s),
        ], segments=20, cap_ends=False, mat=mat_cloth, subdiv=1)
        assign_weight(skirt, "pelvis", 1.0)
        parts.append(skirt)
    else:
        # Layered dark armored mantle + intimidating sleek pauldrons
        mantle = create_loft_mesh("RivalMantle", [
            ((0.0, 0.02 * s, 1.25 * s), 0.265 * s, 0.165 * s),
            ((0.0, 0.01 * s, 1.42 * s), 0.255 * s, 0.155 * s),
            ((0.0, 0.0, 1.53 * s), 0.145 * s, 0.120 * s),
        ], segments=20, cap_ends=False, mat=mat_cloth, subdiv=1)
        assign_weight(mantle, "chest", 1.0)
        parts.append(mantle)

        for side, sx in [("L", 1.0), ("R", -1.0)]:
            pauldron = create_sphere(
                f"Pauldron_{side}",
                (0.225 * sx * s, 0.0, 1.42 * s),
                (0.095 * s, 0.105 * s, 0.068 * s),
                mat=mat_sash
            )
            assign_weight(pauldron, "chest", 1.0)
            parts.append(pauldron)

        cape = create_loft_mesh("RivalCape", [
            ((0.0, 0.155 * s, 0.34 * s), 0.31 * s, 0.040 * s),
            ((0.0, 0.145 * s, 0.86 * s), 0.27 * s, 0.050 * s),
            ((0.0, 0.125 * s, 1.42 * s), 0.23 * s, 0.055 * s),
        ], segments=14, mat=mat_cloth, subdiv=1)
        assign_gradient_z(cape, "pelvis", "chest", 0.72 * s, 1.35 * s)
        parts.append(cape)

        rune = create_sphere("RivalCoreRune", (0.0, -0.156 * s, 1.34 * s), (0.040 * s, 0.014 * s, 0.066 * s), mat=mat_glow)
        assign_weight(rune, "chest", 1.0)
        parts.append(rune)

        belt = create_loft_mesh("RivalBelt", [
            ((0.0, 0.0, 0.90 * s), 0.188 * s, 0.134 * s),
            ((0.0, 0.0, 1.04 * s), 0.182 * s, 0.130 * s),
        ], segments=20, mat=mat_gold, subdiv=1)
        assign_weight(belt, "pelvis", 1.0)
        parts.append(belt)

        skirt = create_loft_mesh("RivalTunic", [
            ((0.0, 0.0, 0.54 * s), 0.228 * s, 0.162 * s),
            ((0.0, 0.0, 0.92 * s), 0.186 * s, 0.134 * s),
        ], segments=20, cap_ends=False, mat=mat_cloth, subdiv=1)
        assign_weight(skirt, "pelvis", 1.0)
        parts.append(skirt)

    # 3. Neck, Sculpted Head, Hair / Deep Open-Front Hood
    neck = create_loft_mesh("Neck", [
        ((0.0, 0.0, 1.46 * s), 0.072 * s, 0.068 * s),
        ((0.0, 0.0, 1.54 * s), 0.060 * s, 0.058 * s),
        ((0.0, 0.0, 1.61 * s), 0.062 * s, 0.060 * s),
    ], segments=14, mat=mat_skin, subdiv=1)
    assign_weight(neck, "neck", 1.0)
    parts.append(neck)

    head = create_loft_mesh("Head", [
        ((0.0, -0.015 * s, 1.59 * s), 0.056 * s, 0.074 * s, "head"),
        ((0.0, -0.014 * s, 1.65 * s), 0.076 * s, 0.092 * s, "head"),
        ((0.0, -0.008 * s, 1.72 * s), 0.084 * s, 0.102 * s, "head"),
        ((0.0, 0.004 * s, 1.79 * s), 0.080 * s, 0.096 * s, None),
        ((0.0, 0.006 * s, 1.85 * s), 0.040 * s, 0.050 * s, None),
    ], segments=18, mat=mat_skin, subdiv=1)
    assign_weight(head, "head", 1.0)
    parts.append(head)

    if not is_rival:
        nose = create_sphere("Nose", (0.0, -0.100 * s, 1.685 * s), (0.014 * s, 0.022 * s, 0.024 * s), mat=mat_skin)
        assign_weight(nose, "head", 1.0)
        parts.append(nose)

        hair = create_loft_mesh("HeroHair", [
            ((0.0, 0.028 * s, 1.65 * s), 0.086 * s, 0.094 * s),
            ((0.0, 0.018 * s, 1.74 * s), 0.094 * s, 0.108 * s),
            ((0.0, 0.014 * s, 1.81 * s), 0.090 * s, 0.102 * s),
            ((0.0, 0.020 * s, 1.87 * s), 0.052 * s, 0.060 * s),
        ], segments=16, mat=mat_hair, subdiv=1)
        assign_weight(hair, "head", 1.0)
        parts.append(hair)

        bun = create_sphere("HairKnot", (0.0, 0.098 * s, 1.77 * s), (0.042 * s, 0.046 * s, 0.042 * s), mat=mat_hair)
        assign_weight(bun, "head", 1.0)
        parts.append(bun)

        for sx in (-1.0, 1.0):
            eye = create_sphere(f"HeroEye_{sx}", (0.030 * sx * s, -0.096 * s, 1.712 * s), (0.013 * s, 0.007 * s, 0.007 * s), mat=mat_glow)
            assign_weight(eye, "head", 1.0)
            parts.append(eye)
    else:
        # Deep hood shifted slightly backward (+Y) so shadowed face & glowing crimson eyes pierce through!
        hood = create_loft_mesh("RivalHood", [
            ((0.0, 0.065 * s, 1.54 * s), 0.132 * s, 0.125 * s),
            ((0.0, 0.058 * s, 1.69 * s), 0.128 * s, 0.130 * s),
            ((0.0, 0.055 * s, 1.83 * s), 0.116 * s, 0.126 * s),
            ((0.0, 0.078 * s, 1.91 * s), 0.065 * s, 0.088 * s),
        ], segments=18, mat=mat_hair, subdiv=1)
        assign_weight(hood, "head", 1.0)
        parts.append(hood)

        # Brow cowl overhang casting dramatic shadow over eyes
        brow = create_sphere("HoodBrow", (0.0, -0.075 * s, 1.805 * s), (0.105 * s, 0.075 * s, 0.045 * s), mat=mat_hair)
        assign_weight(brow, "head", 1.0)
        parts.append(brow)

        for sx in (-1.0, 1.0):
            eye = create_sphere(f"RivalEye_{sx}", (0.032 * sx * s, -0.104 * s, 1.718 * s), (0.016 * s, 0.008 * s, 0.007 * s), mat=mat_glow)
            assign_weight(eye, "head", 1.0)
            parts.append(eye)

    # 4. Muscular Arms (strictly aligned with vertical arm bones + seamless joint spheres!)
    for side, sx in [("L", 1.0), ("R", -1.0)]:
        # Shoulder deltoid cap (tucked cleanly into shoulder socket)
        sh_cap = create_sphere(
            f"ShoulderCap_{side}",
            (0.205 * sx * s, 0.0, 1.40 * s),
            (0.072 * s, 0.072 * s, 0.074 * s),
            mat=(mat_sash if is_rival else mat_skin)
        )
        assign_blend(sh_cap, "chest", 0.45, f"upper_arm_{side}", 0.55)
        parts.append(sh_cap)

        # Upper arm
        uarm = create_limb_segment(
            f"UpperArm_{side}",
            (0.225 * sx * s, 0.0, 1.42 * s),
            (0.225 * sx * s, 0.0, 1.12 * s),
            0.068 * s, 0.062 * s, 0.052 * s,
            segments=14, mat=(mat_cloth if is_rival else mat_skin), subdiv=1
        )
        assign_weight(uarm, f"upper_arm_{side}", 1.0)
        parts.append(uarm)

        # Elbow joint sphere
        elbow = create_sphere(
            f"Elbow_{side}",
            (0.225 * sx * s, 0.0, 1.12 * s),
            (0.052 * s, 0.052 * s, 0.052 * s),
            mat=(mat_cloth if is_rival else mat_skin)
        )
        assign_blend(elbow, f"upper_arm_{side}", 0.5, f"forearm_{side}", 0.5)
        parts.append(elbow)

        # Forearm with wrapped martial guards
        farm = create_limb_segment(
            f"Forearm_{side}",
            (0.225 * sx * s, 0.0, 1.12 * s),
            (0.225 * sx * s, 0.0, 0.85 * s),
            0.054 * s, 0.050 * s, 0.038 * s,
            segments=14, mat=mat_wrap, subdiv=1
        )
        assign_weight(farm, f"forearm_{side}", 1.0)
        parts.append(farm)

        # Glowing energy wrist band
        cuff = create_limb_segment(
            f"WristBand_{side}",
            (0.225 * sx * s, 0.0, 0.905 * s),
            (0.225 * sx * s, 0.0, 0.865 * s),
            0.044 * s, 0.044 * s, 0.042 * s,
            segments=14, mat=mat_glow, subdiv=0
        )
        assign_weight(cuff, f"forearm_{side}", 1.0)
        parts.append(cuff)

        # Fist / Hand
        hand = create_sphere(
            f"Hand_{side}",
            (0.225 * sx * s, -0.005 * s, 0.80 * s),
            (0.044 * s, 0.048 * s, 0.058 * s),
            mat=mat_skin
        )
        assign_weight(hand, f"hand_{side}", 1.0)
        parts.append(hand)

    # 5. Athletic Legs (strictly aligned with vertical leg bones + seamless joint spheres!)
    for side, sx in [("L", 1.0), ("R", -1.0)]:
        hip = create_sphere(
            f"Hip_{side}",
            (0.105 * sx * s, 0.0, 0.92 * s),
            (0.090 * s, 0.088 * s, 0.088 * s),
            mat=mat_cloth
        )
        assign_blend(hip, "pelvis", 0.5, f"thigh_{side}", 0.5)
        parts.append(hip)

        thigh = create_limb_segment(
            f"Thigh_{side}",
            (0.105 * sx * s, 0.0, 0.92 * s),
            (0.105 * sx * s, 0.0, 0.50 * s),
            0.092 * s, 0.084 * s, 0.064 * s,
            segments=14, mat=mat_cloth, subdiv=1
        )
        assign_weight(thigh, f"thigh_{side}", 1.0)
        parts.append(thigh)

        knee = create_sphere(
            f"Knee_{side}",
            (0.105 * sx * s, -0.006 * s, 0.50 * s),
            (0.064 * s, 0.066 * s, 0.064 * s),
            mat=mat_cloth
        )
        assign_blend(knee, f"thigh_{side}", 0.5, f"shin_{side}", 0.5)
        parts.append(knee)

        shin = create_limb_segment(
            f"Shin_{side}",
            (0.105 * sx * s, 0.0, 0.50 * s),
            (0.105 * sx * s, 0.0, 0.09 * s),
            0.064 * s, 0.058 * s, 0.044 * s,
            segments=14, mat=mat_wrap, subdiv=1
        )
        assign_weight(shin, f"shin_{side}", 1.0)
        parts.append(shin)

        foot = create_limb_segment(
            f"Foot_{side}",
            (0.105 * sx * s, 0.03 * s, 0.055 * s),
            (0.105 * sx * s, -0.18 * s, 0.04 * s),
            0.050 * s, 0.048 * s, 0.040 * s,
            segments=12, mat=mat_cloth, subdiv=1
        )
        assign_weight(foot, f"foot_{side}", 1.0)
        parts.append(foot)

    # Join into a single skinned mesh
    bpy.ops.object.select_all(action="DESELECT")
    for p in parts:
        p.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active
    body.name = "RivalMesh" if is_rival else "HeroMesh"

    body.parent = arm_obj
    arm_mod = body.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj

    add_character_animations(arm_obj, is_rival=is_rival)
    return arm_obj, body


def set_pose(arm_obj, frame, bone_rotations_deg, pelvis_loc=(0.0, 0.0, 0.0)):
    """Set pose bone local Euler rotations (degrees) and pelvis local offset."""
    bpy.context.scene.frame_set(frame)
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"
        if pb.name == "pelvis":
            # pelvis bone points +Z, roll aligned to -Y, so local (X, Y, Z) = (+X right, +Z up, -Y forward)
            # We pass world-intuitive (dx_right, dy_forward, dz_up) and map to pelvis local (dx, dz, dy)
            dx, dy_fwd, dz_up = pelvis_loc
            pb.location = Vector((dx, dz_up, dy_fwd))
            pb.keyframe_insert(data_path="location", frame=frame)
        rot = bone_rotations_deg.get(pb.name, (0.0, 0.0, 0.0))
        pb.rotation_euler = Euler(tuple(math.radians(a) for a in rot), "XYZ")
        pb.keyframe_insert(data_path="rotation_euler", frame=frame)


def create_nla_action(arm_obj, name, keyframes):
    action = bpy.data.actions.new(name=name)
    if not arm_obj.animation_data:
        arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    for frame, rots, loc in keyframes:
        set_pose(arm_obj, frame, rots, loc)

    for fcurve in action.fcurves:
        for kp in fcurve.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"

    track = arm_obj.animation_data.nla_tracks.new()
    track.name = name
    strip = track.strips.new(name, int(keyframes[0][0]), action)
    strip.name = name
    arm_obj.animation_data.action = None


def add_character_animations(arm_obj, is_rival=False):
    """Conventions for our strictly aligned armature:
    - Spine bones (+Z up, +Z_local = -Y forward, +X_local = +X left):
        X > 0: lean forward; X < 0: arch back
        Y > 0: twist counter-clockwise (right shoulder forward)
        Z > 0: tilt right
    - Limb bones (-Z down, +Z_local = -Y forward, +X_local = -X right):
        X < 0: swing limb FORWARD (raise arm/thigh forward!)
        X > 0: swing limb BACKWARD (bend knee backward / pull arm back!)
        Z > 0: abduct right / Z < 0: abduct left
    """
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    # 1. Idle — grounded martial arts guard stance (fists raised in front, slight athletic crouch)
    idle_a = {
        "pelvis": (4, -18, 0),
        "spine": (4, 8, 0),
        "chest": (5, 16, 0),
        "head": (-8, -8, 0),
        "upper_arm_L": (-45, 15, -18),
        "forearm_L": (-75, 0, 12),
        "upper_arm_R": (-55, -15, 18),
        "forearm_R": (-85, 0, -14),
        "thigh_L": (-24, 0, -8),
        "shin_L": (28, 0, 0),
        "thigh_R": (16, 0, 8),
        "shin_R": (20, 0, 0),
    }
    idle_b = dict(idle_a)
    idle_b["chest"] = (8, 18, 0)
    idle_b["upper_arm_L"] = (-52, 15, -16)
    idle_b["upper_arm_R"] = (-62, -15, 16)
    create_nla_action(arm_obj, "Idle", [
        (0, idle_a, (0.0, 0.0, -0.05)),
        (20, idle_b, (0.0, 0.0, -0.03)),
        (40, idle_a, (0.0, 0.0, -0.05)),
    ])

    # 2. Run — athletic combat stride
    run_a = {
        "pelvis": (10, 10, 0),
        "spine": (6, -6, 0),
        "chest": (6, -12, 0),
        "head": (-14, 6, 0),
        "upper_arm_L": (32, 0, -10),
        "forearm_L": (-70, 0, 0),
        "upper_arm_R": (-48, 0, 10),
        "forearm_R": (-85, 0, 0),
        "thigh_L": (-45, 0, 0),
        "shin_L": (52, 0, 0),
        "thigh_R": (34, 0, 0),
        "shin_R": (36, 0, 0),
    }
    run_b = {
        "pelvis": (10, -10, 0),
        "spine": (6, 6, 0),
        "chest": (6, 12, 0),
        "head": (-14, -6, 0),
        "upper_arm_L": (-48, 0, -10),
        "forearm_L": (-85, 0, 0),
        "upper_arm_R": (32, 0, 10),
        "forearm_R": (-70, 0, 0),
        "thigh_L": (34, 0, 0),
        "shin_L": (36, 0, 0),
        "thigh_R": (-45, 0, 0),
        "shin_R": (52, 0, 0),
    }
    create_nla_action(arm_obj, "Run", [
        (0, run_a, (0.0, 0.0, -0.04)),
        (10, run_b, (0.0, 0.0, -0.07)),
        (20, run_a, (0.0, 0.0, -0.04)),
    ])

    # 3. LightAttack — explosive right martial punch / palm strike
    atk_wind = {
        "pelvis": (6, -32, 0),
        "spine": (4, -14, 0),
        "chest": (6, -20, 0),
        "head": (-6, 26, 0),
        "upper_arm_R": (22, 0, 26),
        "forearm_R": (-100, 0, 0),
        "upper_arm_L": (-64, 10, -16),
        "forearm_L": (-68, 0, 12),
        "thigh_L": (-28, 0, -8),
        "shin_L": (32, 0, 0),
        "thigh_R": (22, 0, 8),
        "shin_R": (24, 0, 0),
    }
    atk_hit = {
        "pelvis": (10, 34, 0),
        "spine": (8, 16, 0),
        "chest": (12, 24, 0),
        "head": (-12, -30, 0),
        "upper_arm_R": (-92, 0, 4),
        "forearm_R": (-10, 0, 0),
        "upper_arm_L": (22, 0, -24),
        "forearm_L": (-92, 0, 12),
        "thigh_L": (-36, 0, -8),
        "shin_L": (40, 0, 0),
        "thigh_R": (32, 0, 8),
        "shin_R": (18, 0, 0),
    }
    create_nla_action(arm_obj, "LightAttack", [
        (0, idle_a, (0.0, 0.0, -0.05)),
        (6, atk_wind, (0.0, -0.04, -0.08)),
        (13, atk_hit, (0.0, 0.18, -0.10)),
        (24, idle_a, (0.0, 0.0, -0.05)),
    ])

    # 4. HeavyAttack — charged double-palm Kundalini Thrust / Heavy Dark Strike
    heavy_charge = {
        "pelvis": (8, -36, 0),
        "spine": (-6, -18, 0),
        "chest": (-10, -24, 0),
        "head": (4, 34, 0),
        "upper_arm_R": (32, 0, 36),
        "forearm_R": (-105, 0, -10),
        "upper_arm_L": (-28, 0, -34),
        "forearm_L": (-92, 0, 14),
        "thigh_L": (-34, 0, -10),
        "shin_L": (44, 0, 0),
        "thigh_R": (26, 0, 10),
        "shin_R": (34, 0, 0),
    }
    heavy_hit = {
        "pelvis": (14, 36, 0),
        "spine": (12, 18, 0),
        "chest": (16, 26, 0),
        "head": (-14, -36, 0),
        "upper_arm_R": (-98, 0, 4),
        "forearm_R": (-6, 0, 0),
        "upper_arm_L": (-94, 0, -4),
        "forearm_L": (-8, 0, 0),
        "thigh_L": (-42, 0, -10),
        "shin_L": (46, 0, 0),
        "thigh_R": (38, 0, 10),
        "shin_R": (16, 0, 0),
    }
    create_nla_action(arm_obj, "HeavyAttack", [
        (0, idle_a, (0.0, 0.0, -0.05)),
        (12, heavy_charge, (0.0, -0.08, -0.14)),
        (22, heavy_hit, (0.0, 0.28, -0.12)),
        (36, idle_a, (0.0, 0.0, -0.05)),
    ])

    # 5. HitReact — crisp recoil stagger backward
    hit_pose = {
        "pelvis": (-14, -12, 0),
        "spine": (-16, -6, 0),
        "chest": (-20, -10, 0),
        "head": (-26, -8, 0),
        "upper_arm_L": (-32, 0, -42),
        "forearm_L": (-40, 0, 0),
        "upper_arm_R": (-28, 0, 44),
        "forearm_R": (-35, 0, 0),
        "thigh_L": (-14, 0, -8),
        "shin_L": (24, 0, 0),
        "thigh_R": (18, 0, 8),
        "shin_R": (26, 0, 0),
    }
    create_nla_action(arm_obj, "HitReact", [
        (0, idle_a, (0.0, 0.0, -0.05)),
        (6, hit_pose, (0.0, -0.16, -0.07)),
        (18, idle_a, (0.0, 0.0, -0.05)),
    ])

    if not is_rival:
        # 6. Meditate — serene seated lotus pose, spine upright, hands resting on knees
        med_pose = {
            "pelvis": (0, 0, 0),
            "spine": (2, 0, 0),
            "chest": (2, 0, 0),
            "head": (5, 0, 0),
            "upper_arm_L": (-22, 12, -16),
            "forearm_L": (-48, 0, 22),
            "upper_arm_R": (-22, -12, 16),
            "forearm_R": (-48, 0, -22),
            "thigh_L": (-86, 26, -34),
            "shin_L": (122, 0, 18),
            "thigh_R": (-86, -26, 34),
            "shin_R": (122, 0, -18),
        }
        med_breathe = dict(med_pose)
        med_breathe["chest"] = (-2, 0, 0)
        med_breathe["head"] = (2, 0, 0)
        create_nla_action(arm_obj, "Meditate", [
            (0, med_pose, (0.0, 0.0, -0.74)),
            (25, med_breathe, (0.0, 0.0, -0.73)),
            (50, med_pose, (0.0, 0.0, -0.74)),
        ])

        # 7. Awaken — Kundalini surge arching chest & rising smoothly into martial guard
        awaken_surge = {
            "pelvis": (-4, 0, 0),
            "spine": (-10, 0, 0),
            "chest": (-14, 0, 0),
            "head": (-22, 0, 0),
            "upper_arm_L": (-20, 0, -48),
            "forearm_L": (-34, 0, 14),
            "upper_arm_R": (-20, 0, 48),
            "forearm_R": (-34, 0, -14),
            "thigh_L": (-82, 22, -30),
            "shin_L": (116, 0, 16),
            "thigh_R": (-82, -22, 30),
            "shin_R": (116, 0, -16),
        }
        awaken_rise = {
            "pelvis": (12, 0, 0),
            "spine": (8, 0, 0),
            "chest": (4, 0, 0),
            "head": (-8, 0, 0),
            "upper_arm_L": (-36, 12, -26),
            "forearm_L": (-70, 0, 14),
            "upper_arm_R": (-36, -12, 26),
            "forearm_R": (-70, 0, -14),
            "thigh_L": (-54, 0, -10),
            "shin_L": (76, 0, 0),
            "thigh_R": (-30, 0, 10),
            "shin_R": (54, 0, 0),
        }
        create_nla_action(arm_obj, "Awaken", [
            (0, med_pose, (0.0, 0.0, -0.74)),
            (18, awaken_surge, (0.0, 0.0, -0.70)),
            (34, awaken_rise, (0.0, 0.05, -0.26)),
            (48, idle_a, (0.0, 0.0, -0.05)),
        ])

        # 8. Dodge — explosive low evasive dash
        dodge_pose = {
            "pelvis": (26, 22, 0),
            "spine": (16, -8, 0),
            "chest": (14, -14, 0),
            "head": (-22, -8, 0),
            "upper_arm_L": (-48, 0, -32),
            "forearm_L": (-80, 0, 16),
            "upper_arm_R": (24, 0, 32),
            "forearm_R": (-72, 0, -10),
            "thigh_L": (-56, 0, -14),
            "shin_L": (74, 0, 0),
            "thigh_R": (36, 0, 14),
            "shin_R": (40, 0, 0),
        }
        create_nla_action(arm_obj, "Dodge", [
            (0, idle_a, (0.0, 0.0, -0.05)),
            (8, dodge_pose, (0.0, 0.0, -0.24)),
            (18, idle_a, (0.0, 0.0, -0.05)),
        ])
    else:
        # 6. Knockout — dramatic collapse onto stone floor, unconscious & breathing!
        ko_mid = {
            "pelvis": (-40, -20, 0),
            "spine": (-18, -10, 0),
            "chest": (-22, -14, 0),
            "head": (-30, -16, 0),
            "upper_arm_L": (-44, 0, -58),
            "forearm_L": (-30, 0, 0),
            "upper_arm_R": (-36, 0, 62),
            "forearm_R": (-24, 0, 0),
            "thigh_L": (16, 0, -12),
            "shin_L": (42, 0, 0),
            "thigh_R": (26, 0, 12),
            "shin_R": (50, 0, 0),
        }
        ko_down = {
            "pelvis": (-88, -14, 0),
            "spine": (4, 0, 0),
            "chest": (4, 6, 0),
            "head": (10, -20, 0),
            "upper_arm_L": (12, 0, -56),
            "forearm_L": (-28, 0, 10),
            "upper_arm_R": (10, 0, 52),
            "forearm_R": (-34, 0, -10),
            "thigh_L": (8, 0, -12),
            "shin_L": (16, 0, 0),
            "thigh_R": (-12, 0, 14),
            "shin_R": (36, 0, 0),
        }
        ko_down_breathe = dict(ko_down)
        ko_down_breathe["chest"] = (1, 6, 0)
        create_nla_action(arm_obj, "Knockout", [
            (0, idle_a, (0.0, 0.0, -0.05)),
            (10, ko_mid, (0.0, -0.25, -0.22)),
            (24, ko_down, (0.0, -0.55, -0.82)),
            (44, ko_down_breathe, (0.0, -0.55, -0.82)),
            (64, ko_down, (0.0, -0.55, -0.82)),
        ])

    bpy.ops.object.mode_set(mode="OBJECT")


def build_xray_spine_rig():
    clear_scene()
    mat_bone = make_material(
        "XRayBone", (0.55, 0.90, 1.0), roughness=0.20,
        emission=(0.30, 0.80, 1.0), emission_strength=4.5
    )
    mat_cord = make_material(
        "KundaliniCord", (1.0, 0.80, 0.22), roughness=0.12,
        emission=(1.0, 0.72, 0.14), emission_strength=9.0
    )
    chakra_colors = [
        (0.95, 0.18, 0.16),
        (0.98, 0.45, 0.12),
        (1.00, 0.80, 0.14),
        (0.18, 0.92, 0.52),
        (0.18, 0.78, 1.00),
        (0.46, 0.36, 1.00),
        (1.00, 0.95, 0.74),
    ]
    chakra_heights = [0.95, 1.04, 1.15, 1.30, 1.50, 1.71, 1.83]

    # Vertebrae column
    for i in range(18):
        t = i / 17.0
        z = 0.93 + t * 0.68
        y = 0.032 + math.sin(t * math.pi * 1.6) * 0.018
        r = 0.024 - abs(t - 0.35) * 0.008
        create_loft_mesh(f"Vert_{i}", [
            ((0.0, y, z - 0.012), r, r * 0.85),
            ((0.0, y, z), r * 1.12, r * 0.95),
            ((0.0, y, z + 0.012), r, r * 0.85),
        ], segments=10, mat=mat_bone, subdiv=0)

    # Kundalini energy cord spiraling up spine
    cord_rings = []
    for i in range(28):
        t = i / 27.0
        z = 0.93 + t * 0.88
        x = math.sin(t * math.pi * 5.0) * 0.018
        y = 0.028 + math.cos(t * math.pi * 5.0) * 0.012
        cord_rings.append(((x, y, z), 0.010, 0.010))
    create_loft_mesh("KundaliniSpineCord", cord_rings, segments=8, mat=mat_cord, subdiv=0)

    # 7 Chakra orbs
    for idx, (col, z) in enumerate(zip(chakra_colors, chakra_heights)):
        mat_c = make_material(f"Chakra_{idx}", col, roughness=0.1, emission=col, emission_strength=10.0)
        create_sphere(f"ChakraOrb_{idx}", (0.0, 0.015, z), (0.032, 0.032, 0.032), segments=12, rings=8, mat=mat_c)

    # Ribcage
    for r_idx in range(6):
        t = r_idx / 5.0
        z = 1.18 + t * 0.25
        rx = 0.148 - abs(t - 0.55) * 0.045
        ry = 0.096 - abs(t - 0.55) * 0.025
        for side in (-1.0, 1.0):
            pts = []
            for k in range(9):
                a = (k / 8.0) * math.pi * 0.88
                px = side * math.sin(a) * rx
                py = math.cos(a) * ry - 0.01
                pz = z - math.sin(a * 0.5) * 0.025
                pts.append(((px, py, pz), 0.0085, 0.0085))
            create_loft_mesh(f"Rib_{r_idx}_{side}", pts, segments=6, mat=mat_bone, subdiv=0)

    create_limb_segment("Sternum", (0.0, -0.096, 1.24), (0.0, -0.092, 1.43), 0.016, 0.018, 0.014, segments=8, mat=mat_bone, subdiv=0)
    for side in (-1.0, 1.0):
        create_limb_segment(f"Clavicle_{side}", (0.0, -0.088, 1.43), (0.195 * side, -0.01, 1.44), 0.010, 0.011, 0.010, segments=8, mat=mat_bone, subdiv=0)

    create_loft_mesh("XRaySkull", [
        ((0.0, -0.01, 1.62), 0.046, 0.058),
        ((0.0, -0.005, 1.72), 0.068, 0.082),
        ((0.0, 0.004, 1.81), 0.062, 0.076),
    ], segments=12, mat=mat_bone, subdiv=1)

    out_path = os.path.join(OUT_DIR, "xray_skeleton.glb")
    bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", export_materials="EXPORT")
    print("Exported:", out_path)


def export_glb(filepath):
    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        export_animations=True,
        export_nla_strips=True,
        export_nla_strips_merged_animation_name="",
        export_skins=True,
        export_materials="EXPORT",
        export_yup=True,
    )
    print("Exported:", filepath)


def render_preview(out_png):
    """Render Hero (Idle stance), Hero (Meditating), and Mysterious Rival side by side."""
    clear_scene()

    # Import Hero (Idle stance, left)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_DIR, "hero.glb"))
    hero1 = [o for o in bpy.data.objects if o not in before]
    for o in hero1:
        if o.parent is None:
            o.location = Vector((-1.15, 0.0, 0.0))
        if o.type == "ARMATURE" and o.animation_data:
            o.animation_data.action = None
            for tr in o.animation_data.nla_tracks:
                tr.mute = (tr.name != "Idle")

    # Import Hero (Meditating, center)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_DIR, "hero.glb"))
    hero2 = [o for o in bpy.data.objects if o not in before]
    for o in hero2:
        if o.parent is None:
            o.location = Vector((0.0, 0.15, 0.0))
        if o.type == "ARMATURE" and o.animation_data:
            o.animation_data.action = None
            for tr in o.animation_data.nla_tracks:
                tr.mute = (tr.name != "Meditate")

    # Import Rival (Idle stance, right)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_DIR, "rival.glb"))
    rival = [o for o in bpy.data.objects if o not in before]
    for o in rival:
        if o.parent is None:
            o.location = Vector((1.15, 0.0, 0.0))
        if o.type == "ARMATURE" and o.animation_data:
            o.animation_data.action = None
            for tr in o.animation_data.nla_tracks:
                tr.mute = (tr.name != "Idle")

    bpy.context.scene.frame_set(5)

    # Floor plane
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.data.materials.append(make_material("Floor", (0.09, 0.09, 0.11), roughness=0.82))

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 42
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector((0.0, -4.4, 1.35))
    cam.rotation_euler = Euler((math.radians(85), 0.0, 0.0), "XYZ")
    bpy.context.scene.camera = cam

    key_data = bpy.data.lights.new("Key", type="AREA")
    key_data.energy = 420
    key_data.size = 2.5
    key_data.color = (1.0, 0.92, 0.80)
    key = bpy.data.objects.new("Key", key_data)
    bpy.context.collection.objects.link(key)
    key.location = Vector((2.5, -3.2, 3.2))
    key.rotation_euler = Euler((math.radians(52), 0.0, math.radians(36)), "XYZ")

    rim_data = bpy.data.lights.new("Rim", type="AREA")
    rim_data.energy = 380
    rim_data.color = (1.0, 0.72, 0.30)
    rim = bpy.data.objects.new("Rim", rim_data)
    bpy.context.collection.objects.link(rim)
    rim.location = Vector((-2.2, 2.8, 2.5))
    rim.rotation_euler = Euler((math.radians(118), 0.0, math.radians(-32)), "XYZ")

    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.03, 0.04, 0.08, 1.0)
    bg.inputs["Strength"].default_value = 0.75

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.samples = 16
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
    print("Rendered preview:", out_png)


def main():
    print("Building Hero...")
    build_humanoid_character(is_rival=False)
    export_glb(os.path.join(OUT_DIR, "hero.glb"))

    print("Building Mysterious Rival...")
    build_humanoid_character(is_rival=True)
    export_glb(os.path.join(OUT_DIR, "rival.glb"))

    print("Building X-Ray Kundalini Spine/Skeleton...")
    build_xray_spine_rig()

    print("Rendering verification preview...")
    render_preview(os.path.join(PREVIEW_DIR, "characters_preview.png"))


if __name__ == "__main__":
    main()
