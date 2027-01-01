"""Headless Blender 4.0 script to assemble a HIGH-REALISM Ancient Mountain Sanctuary
using real CC0 photoscanned Poly Haven 3D models (boulder_01, namaqualand_boulder_02,
grass_medium_01, fern_02, brass_diya_lantern) and real photographed PBR textures
(stone_tiles_02 & aerial_grass_rock with Diffuse + OpenGL Normal + Roughness maps).

Automatically decimates high-poly scans for 60 FPS WebGL2 performance while
preserving full photoscanned normal-map detail!

Run with:
  blender --background --python scripts/blender/build_arena.py
"""

import math
import os
import random
import bpy
from mathutils import Vector, Euler

RAW_DIR = "/home/antigravity/dhyana-game/assets/raw_cc0"
OUT_DIR = "/home/antigravity/dhyana-game/assets/models"
PREVIEW_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f3a28ffe-543c-4583-b8e3-3cd54fd099e9/scratch"
os.makedirs(OUT_DIR, exist_ok=True)


def make_pbr_mat(name, tex_folder, uv_scale=4.0, tint=None):
    """Build a full Principled BSDF material with Diffuse + Normal + Roughness from Poly Haven."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    diff_path = os.path.join(tex_folder, "Diffuse.jpg")
    if os.path.exists(diff_path):
        img = bpy.data.images.load(diff_path)
        img.pack()
        tex_d = nt.nodes.new("ShaderNodeTexImage")
        tex_d.image = img
        nt.links.new(mp.outputs["Vector"], tex_d.inputs["Vector"])
        if tint is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 0.55
            mix.inputs[7].default_value = (*tint, 1.0)
            nt.links.new(tex_d.outputs["Color"], mix.inputs[6])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            nt.links.new(tex_d.outputs["Color"], bsdf.inputs["Base Color"])

    rough_path = os.path.join(tex_folder, "Rough.jpg")
    if os.path.exists(rough_path):
        img_r = bpy.data.images.load(rough_path)
        img_r.colorspace_settings.name = "Non-Color"
        img_r.pack()
        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = img_r
        nt.links.new(mp.outputs["Vector"], tex_r.inputs["Vector"])
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    nor_path = os.path.join(tex_folder, "nor_gl.jpg")
    if os.path.exists(nor_path):
        img_n = bpy.data.images.load(nor_path)
        img_n.colorspace_settings.name = "Non-Color"
        img_n.pack()
        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = img_n
        nt.links.new(mp.outputs["Vector"], tex_n.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 1.0
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_emissive_mat(name, color, strength=8.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def import_polyhaven_asset(model_id, decimate_ratio=None, target_height=None):
    """Import a Poly Haven glTF model, optionally decimate for 60 FPS WebGL2, and return root mesh(es)."""
    path = os.path.join(RAW_DIR, "models", model_id, f"{model_id}.gltf")
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in objs if o.type == "MESH"]

    empties = [o for o in objs if o.type != "MESH"]

    # Join multiple sub-meshes into a single fast draw-call mesh
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    master = bpy.context.view_layer.objects.active
    master.name = f"PH_{model_id}"

    # Unparent from glTF empties & apply transforms
    world_mat = master.matrix_world.copy()
    master.parent = None
    master.matrix_world = world_mat
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Remove leftover empty nodes
    for o in empties:
        try:
            bpy.data.objects.remove(o, do_unlink=True)
        except Exception:
            pass

    # Normalize origin to bottom-center
    pts = [Vector(b) for b in master.bound_box]
    min_z = min(p.z for p in pts)
    max_z = max(p.z for p in pts)
    cx = (min(p.x for p in pts) + max(p.x for p in pts)) * 0.5
    cy = (min(p.y for p in pts) + max(p.y for p in pts)) * 0.5
    master.location = Vector((-cx, -cy, -min_z))
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    if target_height is not None:
        h = max(max_z - min_z, 0.001)
        s = target_height / h
        master.scale = Vector((s, s, s))
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    if decimate_ratio is not None and decimate_ratio < 0.99:
        mod = master.modifiers.new(name="Decimate", type="DECIMATE")
        mod.ratio = decimate_ratio
        bpy.context.view_layer.objects.active = master
        bpy.ops.object.modifier_apply(modifier=mod.name)

    # Downscale secondary prop textures to 512px max for fast mobile WebGL2 loading & 60 FPS
    for img in bpy.data.images:
        if (img.size[0] > 512 or img.size[1] > 512) and "stone_tiles" not in (img.filepath or ""):
            try:
                img.scale(512, 512)
            except Exception:
                pass
        if not img.packed_file and img.filepath:
            try:
                img.pack()
            except Exception:
                pass

    return master


def spawn_instance(master, name, location, rot_z=0.0, scale=1.0, tilt=(0.0, 0.0)):
    """Create a linked-mesh instance (shares GPU vertex buffer & textures!)."""
    obj = bpy.data.objects.new(name, master.data)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = Euler((tilt[0], tilt[1], rot_z), "XYZ")
    if isinstance(scale, (int, float)):
        obj.scale = Vector((scale, scale, scale))
    else:
        obj.scale = Vector(scale)
    return obj


def add_uv_cylinder(name, radius, depth, verts, location, mat, uv_tile=1.0):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=location)
    obj = bpy.context.active_object
    obj.name = name
    mesh = obj.data
    uv = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            uv.data[li].uv = ((v.x / (radius * 2.0) + 0.5) * uv_tile, (v.y / (radius * 2.0) + 0.5) * uv_tile)
    obj.data.materials.append(mat)
    return obj


def build_arena():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rng = random.Random(108)

    # Real Poly Haven PBR materials
    mat_stone_floor = make_pbr_mat(
        "RealStoneFloor", os.path.join(RAW_DIR, "textures", "stone_tiles_02"), uv_scale=4.5, tint=(0.72, 0.72, 0.76)
    )
    mat_grass_ground = make_pbr_mat(
        "RealGrassRockGround", os.path.join(RAW_DIR, "textures", "aerial_grass_rock"), uv_scale=10.0, tint=(0.75, 0.85, 0.72)
    )
    mat_pillar_stone = make_pbr_mat(
        "RealPillarStone", os.path.join(RAW_DIR, "textures", "stone_tiles_02"), uv_scale=2.0, tint=(0.52, 0.55, 0.60)
    )
    mat_gold_inlay = make_emissive_mat("MandalaGold", (0.95, 0.72, 0.22), strength=1.8)
    mat_fire = make_emissive_mat("FlameCore", (1.0, 0.48, 0.10), strength=9.5)

    # 1. Real PBR Stone Tile Sanctuary Combat Dais (top strictly at z = 0.0)
    add_uv_cylinder("SanctuaryDais", 10.6, 0.55, 48, (0, 0, -0.275), mat_stone_floor, uv_tile=1.0)
    add_uv_cylinder("DaisStepRim", 11.4, 0.60, 48, (0, 0, -0.52), mat_pillar_stone, uv_tile=1.0)

    # Subtle glowing inlaid meditation rings on the real stone floor (z = 0.004)
    for r_ring, thickness in [(1.55, 0.035), (4.6, 0.035), (8.6, 0.045)]:
        bpy.ops.mesh.primitive_torus_add(
            major_radius=r_ring, minor_radius=thickness,
            major_segments=48, minor_segments=8,
            location=(0, 0, 0.006)
        )
        t_obj = bpy.context.active_object
        t_obj.scale = (1.0, 1.0, 0.22)
        t_obj.data.materials.append(mat_gold_inlay)

    # 2. Expansive Real Photographed Grass & Mossy Rock Mountain Terrain surrounding the dais
    add_uv_cylinder("MountainMeadow", 42.0, 2.0, 48, (0, 0, -1.25), mat_grass_ground, uv_tile=1.0)

    # 3. Import Photoscanned Poly Haven 3D Assets (decimated for silky 60 FPS WebGL2!)
    boulder_a = import_polyhaven_asset("boulder_01", decimate_ratio=0.14, target_height=2.2)
    boulder_b = import_polyhaven_asset("namaqualand_boulder_02", decimate_ratio=0.14, target_height=2.4)
    grass_tuft = import_polyhaven_asset("grass_medium_01", decimate_ratio=0.35, target_height=0.52)
    fern_plant = import_polyhaven_asset("fern_02", decimate_ratio=0.45, target_height=0.72)
    brass_lamp = import_polyhaven_asset("brass_diya_lantern", decimate_ratio=0.30, target_height=0.58)

    # Hide master templates below terrain (or reuse first instance and unlink masters)
    masters = [boulder_a, boulder_b, grass_tuft, fern_plant, brass_lamp]

    # 4. Ring of REAL Photoscanned Boulders & Jagged Mountain Cliffs around the Sanctuary
    for i in range(16):
        ang = i * (2.0 * math.pi / 16.0) + rng.uniform(-0.08, 0.08)
        # Keep gateway path open near y = -11 (ang ~ -pi/2)
        if abs(((ang + math.pi / 2.0 + math.pi) % (2 * math.pi)) - math.pi) < 0.26:
            continue
        dist = rng.uniform(11.3, 13.6)
        bx, by = math.cos(ang) * dist, math.sin(ang) * dist
        src = boulder_a if i % 2 == 0 else boulder_b
        sc = rng.uniform(0.75, 1.55)
        spawn_instance(src, f"Boulder_{i}", (bx, by, -0.35), rot_z=rng.uniform(0, 6.28), scale=sc)

    # Distant massive cliff silhouettes (using scaled photoscanned boulders!)
    for i in range(14):
        ang = i * (2.0 * math.pi / 14.0) + 0.12
        dist = rng.uniform(25.0, 36.0)
        mx, my = math.cos(ang) * dist, math.sin(ang) * dist
        src = boulder_b if i % 2 == 0 else boulder_a
        spawn_instance(
            src, f"CliffPeak_{i}", (mx, my, -2.0),
            rot_z=rng.uniform(0, 6.28),
            scale=(rng.uniform(4.5, 7.5), rng.uniform(4.5, 7.5), rng.uniform(5.5, 9.5))
        )

    # 5. Lush REAL 3D Grass Tufts & Wild Ferns growing along the stone perimeter & cracks!
    for i in range(44):
        ang = i * (2.0 * math.pi / 44.0) + rng.uniform(-0.05, 0.05)
        dist = rng.uniform(10.2, 14.5)
        gx, gy = math.cos(ang) * dist, math.sin(ang) * dist
        z_base = -0.02 if dist < 10.9 else -0.24
        sc = rng.uniform(0.85, 1.55)
        spawn_instance(grass_tuft, f"Grass_{i}", (gx, gy, z_base), rot_z=rng.uniform(0, 6.28), scale=sc)

    for i in range(22):
        ang = i * (2.0 * math.pi / 22.0) + rng.uniform(-0.07, 0.07)
        dist = rng.uniform(10.6, 13.8)
        fx, fy = math.cos(ang) * dist, math.sin(ang) * dist
        sc = rng.uniform(0.85, 1.40)
        spawn_instance(fern_plant, f"Fern_{i}", (fx, fy, -0.22), rot_z=rng.uniform(0, 6.28), scale=sc)

    # 6. Ancient Weathered Stone Pillars & Entrance Archway (with real PBR stone_tiles_02!)
    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0) + math.pi / 6.0
        px, py = math.cos(ang) * 10.3, math.sin(ang) * 10.3
        h = 3.2 if i in (1, 4) else 5.8
        add_uv_cylinder(f"Pillar_{i}", 0.44, h, 10, (px, py, h * 0.5 - 0.1), mat_pillar_stone, uv_tile=1.0)
        if i not in (1, 4):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(px, py, h + 0.12))
            cap = bpy.context.active_object
            cap.scale = (1.18, 1.18, 0.36)
            cap.rotation_euler = Euler((0, 0, ang), "XYZ")
            cap.data.materials.append(mat_pillar_stone)

    # Ancient Stone Gateway Archway at y = -10.5 (Bevy +Z)
    for sx in (-2.5, 2.5):
        add_uv_cylinder(f"GateCol_{sx}", 0.55, 6.2, 10, (sx, -10.5, 3.0), mat_pillar_stone, uv_tile=1.0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -10.5, 6.3))
    lintel = bpy.context.active_object
    lintel.scale = (6.8, 1.25, 0.85)
    lintel.data.materials.append(mat_pillar_stone)

    # 7. 6 Real Photoscanned Brass Sanctuary Flame Lamps on stone pedestals (synced to Bevy lights!)
    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0)
        bx, by = math.cos(ang) * 8.4, math.sin(ang) * 8.4
        add_uv_cylinder(f"LampPedestal_{i}", 0.32, 0.95, 10, (bx, by, 0.475), mat_pillar_stone, uv_tile=0.5)
        spawn_instance(brass_lamp, f"BrassLamp_{i}", (bx, by, 0.95), rot_z=ang, scale=1.05)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.14, location=(bx, by, 1.32))
        fl = bpy.context.active_object
        fl.scale = (0.8, 0.8, 1.3)
        fl.data.materials.append(mat_fire)

    # Unlink unused master template objects so only placed instances are exported
    for m in masters:
        bpy.context.collection.objects.unlink(m)

    out_path = os.path.join(OUT_DIR, "arena.glb")
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_yup=True,
    )
    print(f"Exported high-realism arena ({os.path.getsize(out_path)//1024} KB):", out_path)


if __name__ == "__main__":
    build_arena()
