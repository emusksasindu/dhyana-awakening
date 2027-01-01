"""Headless Blender 4.0 script to auto-rig the realistic CC0 19k-triangle
3D human models (male_athlete.glb -> Hero, black_ninja.glb -> Mysterious Rival)
with aligned A-pose humanoid armatures, guaranteed-clean vertex weights,
spiritual Kundalini/crimson accents, and full martial/meditation NLA animations.

Also renders a verification preview inside the real Poly Haven sanctuary arena!

Run with:
  blender --background --python scripts/blender/rig_realistic_warriors.py
"""

import math
import os
import bpy
from mathutils import Vector, Euler

RAW_CHARS = "/home/antigravity/dhyana-game/assets/raw_cc0/chars"
OUT_DIR = "/home/antigravity/dhyana-game/assets/models"
PREVIEW_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/f3a28ffe-543c-4583-b8e3-3cd54fd099e9/scratch"
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_emissive_mat(name, color, strength=5.5):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def import_and_normalize_character(glb_path, target_height=1.84, decimate_ratio=0.52):
    """Import realistic CC0 GLB, merge meshes, clean doubles, normalize height & center at z=0."""
    bpy.ops.import_scene.gltf(filepath=glb_path)
    objs = list(bpy.data.objects)
    meshes = [o for o in objs if o.type == "MESH"]
    empties = [o for o in objs if o.type != "MESH"]

    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active

    wmat = body.matrix_world.copy()
    body.parent = None
    body.matrix_world = wmat
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    for e in empties:
        try:
            bpy.data.objects.remove(e, do_unlink=True)
        except Exception:
            pass

    # Normalize to feet at z=0, centered X/Y, exact target_height
    pts = [Vector(b) for b in body.bound_box]
    min_z, max_z = min(p.z for p in pts), max(p.z for p in pts)
    cx = (min(p.x for p in pts) + max(p.x for p in pts)) * 0.5
    cy = (min(p.y for p in pts) + max(p.y for p in pts)) * 0.5
    h = max(max_z - min_z, 0.01)
    s = target_height / h

    body.location = Vector((-cx, -cy, -min_z))
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    body.scale = Vector((s, s, s))
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Smooth decimate for fast 60 FPS GPU skinning while preserving full realistic PBR textures & silhouette!
    if decimate_ratio < 0.99:
        mod = body.modifiers.new(name="Decimate", type="DECIMATE")
        mod.ratio = decimate_ratio
        bpy.context.view_layer.objects.active = body
        bpy.ops.object.modifier_apply(modifier=mod.name)

    # Merge tiny duplicate vertices so Blender's bone-heat solver succeeds cleanly
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0008)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    for poly in body.data.polygons:
        poly.use_smooth = True

    # Downscale huge embedded character textures to 512px max for fast mobile WebGL2 loading
    for img in bpy.data.images:
        if img.size[0] > 768 or img.size[1] > 768:
            img.scale(512, 512)
        if not img.packed_file:
            try:
                img.pack()
            except Exception:
                pass

    return body


def detect_arm_endpoints(body, height):
    """Inspect actual mesh vertices in the upper-arm/wrist height bands to align
    the A-pose armature bones precisely inside the realistic character's arms!"""
    verts = [v.co for v in body.data.vertices]
    # Find outermost X at wrist level (~48%..56% height) and elbow (~62%..68% height)
    def side_center(z_lo, z_hi, x_min, x_max):
        pts = [v for v in verts if z_lo <= v.z <= z_hi and x_min <= v.x <= x_max]
        if not pts:
            return None
        return Vector((
            sum(p.x for p in pts) / len(pts),
            sum(p.y for p in pts) / len(pts),
            sum(p.z for p in pts) / len(pts),
        ))

    # Right side in Blender is -X, Left side is +X
    sh_l = side_center(height * 0.76, height * 0.82, 0.14, 0.25) or Vector((0.19, 0.0, height * 0.79))
    el_l = side_center(height * 0.61, height * 0.67, 0.22, 0.42) or Vector((0.30, 0.0, height * 0.64))
    wr_l = side_center(height * 0.48, height * 0.55, 0.28, 0.56) or Vector((0.38, 0.0, height * 0.51))

    # Symmetrize cleanly left/right
    sh_x = max(0.16, min(0.24, abs(sh_l.x)))
    el_x = max(sh_x + 0.06, min(0.36, abs(el_l.x)))
    wr_x = max(el_x + 0.04, min(0.46, abs(wr_l.x)))
    return (sh_x, sh_l.z), (el_x, el_l.z), (wr_x, wr_l.z)


def build_apose_armature(body, height=1.84):
    """Build an aligned A-pose humanoid armature fitted to the realistic character mesh."""
    (sh_x, sh_z), (el_x, el_z), (wr_x, wr_z) = detect_arm_endpoints(body, height)
    s = height / 1.84

    arm_data = bpy.data.armatures.new("Armature")
    arm_obj = bpy.data.objects.new("Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    eb = arm_data.edit_bones

    def add_bone(name, head, tail, parent=None, connected=False, roll_vec=(0.0, -1.0, 0.0)):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.align_roll(Vector(roll_vec))
        if parent is not None:
            b.parent = eb[parent]
            b.use_connect = connected
        return b

    # Spine chain (strictly vertical, +Z_local aligned toward -Y front!)
    add_bone("pelvis", (0.0, 0.0, 0.94 * s), (0.0, 0.0, 1.11 * s))
    add_bone("spine", (0.0, 0.0, 1.11 * s), (0.0, 0.0, 1.29 * s), "pelvis", True)
    add_bone("chest", (0.0, 0.0, 1.29 * s), (0.0, 0.0, 1.49 * s), "spine", True)
    add_bone("neck", (0.0, 0.0, 1.49 * s), (0.0, 0.0, 1.59 * s), "chest", True)
    add_bone("head", (0.0, 0.0, 1.59 * s), (0.0, 0.0, 1.84 * s), "neck", True)

    # Arms fitted precisely to A-Pose mesh
    for side, sx in [("L", 1.0), ("R", -1.0)]:
        add_bone(f"shoulder_{side}", (0.05 * sx * s, 0.0, sh_z), (sh_x * sx, 0.0, sh_z), "chest", False)
        add_bone(f"upper_arm_{side}", (sh_x * sx, 0.0, sh_z), (el_x * sx, 0.0, el_z), f"shoulder_{side}", True)
        add_bone(f"forearm_{side}", (el_x * sx, 0.0, el_z), (wr_x * sx, 0.0, wr_z), f"upper_arm_{side}", True)
        add_bone(f"hand_{side}", (wr_x * sx, 0.0, wr_z), ((wr_x + 0.03) * sx, 0.0, wr_z - 0.11 * s), f"forearm_{side}", True)

    # Legs fitted to standing A-Pose
    for side, sx in [("L", 1.0), ("R", -1.0)]:
        add_bone(f"thigh_{side}", (0.105 * sx * s, 0.0, 0.93 * s), (0.115 * sx * s, 0.0, 0.49 * s), "pelvis", False)
        add_bone(f"shin_{side}", (0.115 * sx * s, 0.0, 0.49 * s), (0.120 * sx * s, 0.0, 0.08 * s), f"thigh_{side}", True)
        add_bone(f"foot_{side}", (0.120 * sx * s, 0.0, 0.08 * s), (0.125 * sx * s, -0.17 * s, 0.03 * s), f"shin_{side}", True, (0.0, 0.0, 1.0))

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj, (wr_x, wr_z)


def bind_with_guaranteed_weights(body, arm_obj):
    """Bind realistic mesh to armature using Blender's Automatic Bone Heat,
    then verify/repair any unweighted vertices using smooth nearest-bone distance fallback!"""
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    try:
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception as e:
        print("ARMATURE_AUTO fallback triggered:", e)
        bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")

    # Precompute bone segment endpoints in object space for fallback
    bone_segs = []
    for b in arm_obj.data.bones:
        bone_segs.append((b.name, b.head_local.copy(), b.tail_local.copy()))
        if b.name not in body.vertex_groups:
            body.vertex_groups.new(name=b.name)

    def dist_to_seg(p, a, b):
        ab = b - a
        l2 = ab.length_squared
        if l2 < 1e-8:
            return (p - a).length
        t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
        return (p - (a + ab * t)).length

    fixed = 0
    for v in body.data.vertices:
        total_w = sum(g.weight for g in v.groups)
        if total_w < 0.05:
            # Find nearest bone (respecting left/right X sign for limbs so L/R never cross-bind!)
            best_name = "pelvis"
            best_d = 1e9
            for bname, ha, tb in bone_segs:
                if bname.endswith("_L") and v.co.x < -0.02:
                    continue
                if bname.endswith("_R") and v.co.x > 0.02:
                    continue
                d = dist_to_seg(v.co, ha, tb)
                if d < best_d:
                    best_d = d
                    best_name = bname
            body.vertex_groups[best_name].add([v.index], 1.0, "REPLACE")
            fixed += 1
    print(f"Rigged {body.name}: {len(body.data.vertices)} verts (repaired {fixed} unweighted verts)")


def add_spiritual_accents(body, arm_obj, wr_x, wr_z, is_rival=False):
    """Add subtle glowing Kundalini golden wrist bands (Hero) or crimson energy cuffs (Rival),
    aligned precisely along each forearm bone axis so they hug the wrist tightly during punches!"""
    mat_glow = (
        make_emissive_mat("RivalCrimsonCuff", (1.0, 0.14, 0.34), strength=4.5)
        if is_rival
        else make_emissive_mat("HeroKundaliniCuff", (1.0, 0.78, 0.22), strength=4.2)
    )
    accents = []
    for side in ("L", "R"):
        bone = arm_obj.data.bones[f"forearm_{side}"]
        head = bone.head_local
        tail = bone.tail_local
        axis = (tail - head).normalized()
        # Place cuff 85% down the forearm (right at the wrist joint)
        pos = head.lerp(tail, 0.86)
        quat = Vector((0.0, 0.0, 1.0)).rotation_difference(axis)
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.037, minor_radius=0.0055,
            major_segments=16, minor_segments=8,
            location=pos,
        )
        ring = bpy.context.active_object
        ring.name = f"EnergyBand_{side}"
        ring.rotation_euler = quat.to_euler("XYZ")
        ring.data.materials.append(mat_glow)
        vg = ring.vertex_groups.new(name=f"forearm_{side}")
        vg.add([v.index for v in ring.data.vertices], 1.0, "REPLACE")
        accents.append(ring)

    # Join accents into the rigged body mesh so single skinned mesh exports cleanly
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    for a in accents:
        a.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()


def set_pose(arm_obj, frame, bone_rotations_deg, pelvis_loc=(0.0, 0.0, 0.0)):
    bpy.context.scene.frame_set(frame)
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "XYZ"
        if pb.name == "pelvis":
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


def add_martial_animations(arm_obj, is_rival=False):
    """Exact local bone sign convention (verified for roll=(0,-1,0)):
    - Upward bones (pelvis/spine/chest/head): +X leans forward, -X leans back.
    - Downward bones (arms/forearms/thighs/shins): +X swings forward (elbow bend / knee lift),
      -X swings backward (knee bend / backswing).
      For Z adduction/abduction: L side -Z tucks inward / +Z lifts outward;
      R side +Z tucks inward / -Z lifts outward."""
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    # Tight grounded God-of-War martial arts guard (elbows tucked into ribs, fists forward!)
    idle_a = {
        "pelvis": (6, -18, 0),
        "spine": (4, 8, 0),
        "chest": (5, 14, 0),
        "head": (-6, -8, 0),
        "upper_arm_L": (34, 18, -26),
        "forearm_L": (78, 0, -14),
        "upper_arm_R": (42, -18, 26),
        "forearm_R": (88, 0, 14),
        "thigh_L": (20, 0, 6),
        "shin_L": (-24, 0, 0),
        "thigh_R": (-16, 0, -6),
        "shin_R": (-18, 0, 0),
    }
    idle_b = dict(idle_a)
    idle_b["chest"] = (8, 16, 0)
    idle_b["upper_arm_L"] = (38, 18, -26)
    idle_b["upper_arm_R"] = (46, -18, 26)
    create_nla_action(arm_obj, "Idle", [
        (0, idle_a, (0.0, 0.0, -0.04)),
        (20, idle_b, (0.0, 0.0, -0.02)),
        (40, idle_a, (0.0, 0.0, -0.04)),
    ])

    run_a = {
        "pelvis": (10, 10, 0),
        "spine": (6, -6, 0),
        "chest": (6, -12, 0),
        "head": (-12, 6, 0),
        "upper_arm_L": (-28, 0, -20),
        "forearm_L": (68, 0, 0),
        "upper_arm_R": (46, 0, 20),
        "forearm_R": (82, 0, 0),
        "thigh_L": (42, 0, 0),
        "shin_L": (-48, 0, 0),
        "thigh_R": (-30, 0, 0),
        "shin_R": (-34, 0, 0),
    }
    run_b = {
        "pelvis": (10, -10, 0),
        "spine": (6, 6, 0),
        "chest": (6, 12, 0),
        "head": (-12, -6, 0),
        "upper_arm_L": (46, 0, -20),
        "forearm_L": (82, 0, 0),
        "upper_arm_R": (-28, 0, 20),
        "forearm_R": (68, 0, 0),
        "thigh_L": (-30, 0, 0),
        "shin_L": (-34, 0, 0),
        "thigh_R": (42, 0, 0),
        "shin_R": (-48, 0, 0),
    }
    create_nla_action(arm_obj, "Run", [
        (0, run_a, (0.0, 0.0, -0.04)),
        (10, run_b, (0.0, 0.0, -0.07)),
        (20, run_a, (0.0, 0.0, -0.04)),
    ])

    atk_wind = {
        "pelvis": (6, -30, 0),
        "spine": (4, -14, 0),
        "chest": (6, -18, 0),
        "head": (-6, 24, 0),
        "upper_arm_R": (-20, 0, 14),
        "forearm_R": (96, 0, 0),
        "upper_arm_L": (56, 12, -22),
        "forearm_L": (66, 0, -12),
        "thigh_L": (24, 0, 6),
        "shin_L": (-28, 0, 0),
        "thigh_R": (-18, 0, -6),
        "shin_R": (-22, 0, 0),
    }
    atk_hit = {
        "pelvis": (10, 32, 0),
        "spine": (8, 16, 0),
        "chest": (12, 22, 0),
        "head": (-10, -28, 0),
        "upper_arm_R": (92, 0, 24),
        "forearm_R": (10, 0, 0),
        "upper_arm_L": (-16, 0, -18),
        "forearm_L": (88, 0, -10),
        "thigh_L": (32, 0, 6),
        "shin_L": (-36, 0, 0),
        "thigh_R": (-28, 0, -6),
        "shin_R": (-16, 0, 0),
    }
    create_nla_action(arm_obj, "LightAttack", [
        (0, idle_a, (0.0, 0.0, -0.04)),
        (6, atk_wind, (0.0, -0.04, -0.07)),
        (13, atk_hit, (0.0, 0.18, -0.09)),
        (24, idle_a, (0.0, 0.0, -0.04)),
    ])

    heavy_charge = {
        "pelvis": (8, -34, 0),
        "spine": (-6, -16, 0),
        "chest": (-10, -22, 0),
        "head": (4, 30, 0),
        "upper_arm_R": (-26, 0, 14),
        "forearm_R": (102, 0, 10),
        "upper_arm_L": (28, 0, -18),
        "forearm_L": (88, 0, -12),
        "thigh_L": (30, 0, 8),
        "shin_L": (-40, 0, 0),
        "thigh_R": (-22, 0, -8),
        "shin_R": (-32, 0, 0),
    }
    heavy_hit = {
        "pelvis": (14, 34, 0),
        "spine": (12, 16, 0),
        "chest": (16, 24, 0),
        "head": (-12, -32, 0),
        "upper_arm_R": (96, 0, 24),
        "forearm_R": (6, 0, 0),
        "upper_arm_L": (92, 0, -24),
        "forearm_L": (8, 0, 0),
        "thigh_L": (38, 0, 8),
        "shin_L": (-42, 0, 0),
        "thigh_R": (-34, 0, -8),
        "shin_R": (-16, 0, 0),
    }
    create_nla_action(arm_obj, "HeavyAttack", [
        (0, idle_a, (0.0, 0.0, -0.04)),
        (12, heavy_charge, (0.0, -0.08, -0.12)),
        (22, heavy_hit, (0.0, 0.28, -0.10)),
        (36, idle_a, (0.0, 0.0, -0.04)),
    ])

    hit_pose = {
        "pelvis": (-14, -10, 0),
        "spine": (-16, -6, 0),
        "chest": (-20, -10, 0),
        "head": (-24, -8, 0),
        "upper_arm_L": (26, 0, 12),
        "forearm_L": (42, 0, 0),
        "upper_arm_R": (24, 0, -12),
        "forearm_R": (36, 0, 0),
        "thigh_L": (14, 0, 6),
        "shin_L": (-22, 0, 0),
        "thigh_R": (-16, 0, -6),
        "shin_R": (-24, 0, 0),
    }
    create_nla_action(arm_obj, "HitReact", [
        (0, idle_a, (0.0, 0.0, -0.04)),
        (6, hit_pose, (0.0, -0.16, -0.06)),
        (18, idle_a, (0.0, 0.0, -0.04)),
    ])

    if not is_rival:
        # Seated lotus meditation pose (calm upright spine, knees wide, shins tucked, hands on knees!)
        med_pose = {
            "pelvis": (0, 0, 0),
            "spine": (2, 0, 0),
            "chest": (2, 0, 0),
            "head": (5, 0, 0),
            "upper_arm_L": (26, 12, -16),
            "forearm_L": (44, 0, -14),
            "upper_arm_R": (26, -12, 16),
            "forearm_R": (44, 0, 14),
            "thigh_L": (86, -24, 34),
            "shin_L": (-120, 0, -16),
            "thigh_R": (86, 24, -34),
            "shin_R": (-120, 0, 16),
        }
        med_breathe = dict(med_pose)
        med_breathe["chest"] = (-2, 0, 0)
        med_breathe["head"] = (2, 0, 0)
        create_nla_action(arm_obj, "Meditate", [
            (0, med_pose, (0.0, 0.0, -0.72)),
            (25, med_breathe, (0.0, 0.0, -0.71)),
            (50, med_pose, (0.0, 0.0, -0.72)),
        ])

        awaken_surge = {
            "pelvis": (-4, 0, 0),
            "spine": (-10, 0, 0),
            "chest": (-14, 0, 0),
            "head": (-20, 0, 0),
            "upper_arm_L": (18, 0, 8),
            "forearm_L": (34, 0, -10),
            "upper_arm_R": (18, 0, -8),
            "forearm_R": (34, 0, 10),
            "thigh_L": (82, -22, 30),
            "shin_L": (-114, 0, -14),
            "thigh_R": (82, 22, -30),
            "shin_R": (-114, 0, 14),
        }
        awaken_rise = {
            "pelvis": (12, 0, 0),
            "spine": (8, 0, 0),
            "chest": (4, 0, 0),
            "head": (-8, 0, 0),
            "upper_arm_L": (34, 12, -20),
            "forearm_L": (68, 0, -12),
            "upper_arm_R": (34, -12, 20),
            "forearm_R": (68, 0, 12),
            "thigh_L": (50, 0, 8),
            "shin_L": (-72, 0, 0),
            "thigh_R": (28, 0, -8),
            "shin_R": (-50, 0, 0),
        }
        create_nla_action(arm_obj, "Awaken", [
            (0, med_pose, (0.0, 0.0, -0.72)),
            (18, awaken_surge, (0.0, 0.0, -0.68)),
            (34, awaken_rise, (0.0, 0.05, -0.25)),
            (48, idle_a, (0.0, 0.0, -0.04)),
        ])

        dodge_pose = {
            "pelvis": (26, 20, 0),
            "spine": (16, -8, 0),
            "chest": (14, -14, 0),
            "head": (-22, -8, 0),
            "upper_arm_L": (46, 0, -18),
            "forearm_L": (78, 0, -14),
            "upper_arm_R": (-20, 0, 16),
            "forearm_R": (70, 0, 10),
            "thigh_L": (52, 0, 10),
            "shin_L": (-70, 0, 0),
            "thigh_R": (-32, 0, -10),
            "shin_R": (-38, 0, 0),
        }
        create_nla_action(arm_obj, "Dodge", [
            (0, idle_a, (0.0, 0.0, -0.04)),
            (8, dodge_pose, (0.0, 0.0, -0.22)),
            (18, idle_a, (0.0, 0.0, -0.04)),
        ])
    else:
        ko_mid = {
            "pelvis": (-40, -18, 0),
            "spine": (-18, -10, 0),
            "chest": (-22, -14, 0),
            "head": (-28, -14, 0),
            "upper_arm_L": (40, 0, 14),
            "forearm_L": (28, 0, 0),
            "upper_arm_R": (34, 0, -16),
            "forearm_R": (22, 0, 0),
            "thigh_L": (-14, 0, 8),
            "shin_L": (-40, 0, 0),
            "thigh_R": (-24, 0, -8),
            "shin_R": (-48, 0, 0),
        }
        ko_down = {
            "pelvis": (-88, -14, 0),
            "spine": (4, 0, 0),
            "chest": (4, 6, 0),
            "head": (10, -18, 0),
            "upper_arm_L": (-10, 0, 16),
            "forearm_L": (26, 0, -10),
            "upper_arm_R": (-10, 0, -16),
            "forearm_R": (30, 0, 10),
            "thigh_L": (-6, 0, 8),
            "shin_L": (-16, 0, 0),
            "thigh_R": (12, 0, -10),
            "shin_R": (-34, 0, 0),
        }
        ko_down_breathe = dict(ko_down)
        ko_down_breathe["chest"] = (1, 6, 0)
        create_nla_action(arm_obj, "Knockout", [
            (0, idle_a, (0.0, 0.0, -0.04)),
            (10, ko_mid, (0.0, -0.24, -0.20)),
            (24, ko_down, (0.0, -0.54, -0.80)),
            (44, ko_down_breathe, (0.0, -0.54, -0.80)),
            (64, ko_down, (0.0, -0.54, -0.80)),
        ])

    bpy.ops.object.mode_set(mode="OBJECT")


def process_warrior(src_glb, out_glb, height, is_rival):
    clear_scene()
    body = import_and_normalize_character(src_glb, target_height=height, decimate_ratio=0.52)
    body.name = "RivalMesh" if is_rival else "HeroMesh"
    arm_obj, (wr_x, wr_z) = build_apose_armature(body, height=height)
    bind_with_guaranteed_weights(body, arm_obj)
    add_spiritual_accents(body, arm_obj, wr_x, wr_z, is_rival=is_rival)
    add_martial_animations(arm_obj, is_rival=is_rival)

    bpy.ops.export_scene.gltf(
        filepath=out_glb,
        export_format="GLB",
        export_animations=True,
        export_nla_strips=True,
        export_nla_strips_merged_animation_name="",
        export_skins=True,
        export_materials="EXPORT",
        export_image_format="JPEG",
        export_yup=True,
    )
    print(f"Exported rigged warrior ({os.path.getsize(out_glb)//1024} KB):", out_glb)


def render_sanctuary_showcase(out_png):
    """Render an actual God-of-War Over-the-Shoulder combat frame of our REALISTIC
    Hero & Hooded Rival standing inside our REAL Poly Haven grass/boulder sanctuary!"""
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_DIR, "arena.glb"))

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_DIR, "hero.glb"))
    for o in [x for x in bpy.data.objects if x not in before]:
        if o.parent is None:
            o.location = Vector((0.0, 1.4, 0.0))  # Bevy z=-1.4 -> Blender y=+1.4, facing -Y!
        if o.type == "ARMATURE" and o.animation_data:
            o.animation_data.action = None
            for tr in o.animation_data.nla_tracks:
                tr.mute = (tr.name != "Idle")

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(OUT_DIR, "rival.glb"))
    for o in [x for x in bpy.data.objects if x not in before]:
        if o.parent is None:
            o.location = Vector((0.0, -2.2, 0.0))  # Bevy z=+2.2 -> Blender y=-2.2, facing +Y!
            o.rotation_euler = Euler((0, 0, math.pi), "XYZ")
        if o.type == "ARMATURE" and o.animation_data:
            o.animation_data.action = None
            for tr in o.animation_data.nla_tracks:
                tr.mute = (tr.name != "Idle")

    bpy.context.scene.frame_set(5)

    # God-of-War Over-the-Shoulder Camera behind Hero looking at Rival + Sanctuary Rocks/Grass!
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 35
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector((0.62, 3.95, 1.56))
    direction = Vector((-0.05, -0.65, 1.28)) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    # Dramatic golden-hour sun + warm firelight
    sun_d = bpy.data.lights.new("Sun", type="SUN")
    sun_d.energy = 3.2
    sun_d.color = (1.0, 0.84, 0.62)
    sun = bpy.data.objects.new("Sun", sun_d)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(52), 0, math.radians(38)), "XYZ")

    world = bpy.data.worlds.new("W")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.04, 0.055, 0.10, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.7

    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.use_denoising = False
    s.cycles.samples = 16
    s.render.resolution_x = 960
    s.render.resolution_y = 540
    s.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
    print("Rendered realistic showcase:", out_png)


def main():
    process_warrior(
        os.path.join(RAW_CHARS, "male_athlete.glb"),
        os.path.join(OUT_DIR, "hero.glb"),
        height=1.84,
        is_rival=False,
    )
    process_warrior(
        os.path.join(RAW_CHARS, "black_ninja.glb"),
        os.path.join(OUT_DIR, "rival.glb"),
        height=1.90,
        is_rival=True,
    )
    render_sanctuary_showcase(os.path.join(PREVIEW_DIR, "realistic_sanctuary_ots.png"))


if __name__ == "__main__":
    main()
