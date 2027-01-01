"""Cut Muscular Sri Lankan Martial-Artist Physique Sculptor & 5-Bone Layered Hair System.

Provides:
1. `sculpt_athletic_srilankan_physique(basemesh, rig)`:
   Applies anatomically defined martial-artist muscle cuts (strong neck & traps,
   sculpted left/right pectoral slabs with sternal cleavage groove, V-taper lats,
   deltoid cap with bicep tie-in, peaked biceps brachii, horseshoe triceps, and
   tapered brachioradialis/flexor forearms fading cleanly to 0 at wrists/hands).
2. `build_layered_animated_hair(basemesh, rig, base_hair_obj, z_c)`:
   Adds 5 spring hair bones under `head`, reshapes `short01` into a dense tapered
   barber-fade scalp undercap, and constructs 68 volumetric cambered 3D hair-lock
   cards (`HeroLayeredHair`) weighted from locked scalp roots to dynamic spring tips.
"""

from __future__ import annotations

import math
import random
import struct
import zlib
from typing import Dict, List, Tuple

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sign(x: float) -> float:
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


def _bone_world_endpoints(rig: bpy.types.Object, bone_name: str) -> Tuple[Vector, Vector]:
    mw = rig.matrix_world
    pb = rig.pose.bones.get(bone_name)
    if pb is not None:
        return (mw @ pb.head.copy(), mw @ pb.tail.copy())
    db = rig.data.bones.get(bone_name)
    if db is not None:
        return (mw @ db.head_local.copy(), mw @ db.tail_local.copy())
    raise KeyError(f"Bone '{bone_name}' not found on rig '{rig.name}'")


def _recalc_smooth_normals(mesh_obj: bpy.types.Object) -> None:
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for face in bm.faces:
        face.smooth = True
    bm.to_mesh(mesh_obj.data)
    bm.free()
    mesh_obj.data.update()


def _build_world_bvh(mesh_obj: bpy.types.Object) -> BVHTree:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = mesh_obj.evaluated_get(depsgraph)
    bm = bmesh.new()
    bm.from_mesh(eval_obj.to_mesh())
    bm.transform(mesh_obj.matrix_world)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    eval_obj.to_mesh_clear()
    return bvh


# ---------------------------------------------------------------------------
# A. Cut Muscular Sri Lankan Martial-Artist Physique Sculptor
# ---------------------------------------------------------------------------


def sculpt_athletic_srilankan_physique(
    basemesh: bpy.types.Object,
    rig: bpy.types.Object,
) -> None:
    """Sculpt defined martial-artist musculature onto `basemesh` prior to outfit wrapping."""
    bpy.context.view_layer.update()

    neck_h, neck_t = _bone_world_endpoints(rig, "neck_01")
    chest_h, chest_t = _bone_world_endpoints(rig, "spine_03")
    waist_h, _ = _bone_world_endpoints(rig, "spine_01")
    pelvis_h, _ = _bone_world_endpoints(rig, "pelvis")

    side_bones: Dict[str, Dict[str, Tuple[Vector, Vector]]] = {}
    for sfx in ("l", "r"):
        side_bones[sfx] = {
            "clav": _bone_world_endpoints(rig, f"clavicle_{sfx}"),
            "ua": _bone_world_endpoints(rig, f"upperarm_{sfx}"),
            "la": _bone_world_endpoints(rig, f"lowerarm_{sfx}"),
            "hand": _bone_world_endpoints(rig, f"hand_{sfx}"),
            "th": _bone_world_endpoints(rig, f"thigh_{sfx}"),
            "ca": _bone_world_endpoints(rig, f"calf_{sfx}"),
        }

    # Classify vertex groups so muscle displacements never bleed across limbs/hands/face
    vg_names = {vg.index: vg.name.lower() for vg in basemesh.vertex_groups}
    finger_prefixes = ("thumb_", "index_", "middle_", "ring_", "pinky_")

    mesh = basemesh.data
    bmw = basemesh.matrix_world.copy()
    bmw_inv = bmw.inverted()

    for v in mesh.vertices:
        w_head = 0.0
        w_neck = 0.0
        w_torso = 0.0
        w_clav = {"l": 0.0, "r": 0.0}
        w_ua = {"l": 0.0, "r": 0.0}
        w_la = {"l": 0.0, "r": 0.0}
        w_hand = {"l": 0.0, "r": 0.0}
        w_th = {"l": 0.0, "r": 0.0}
        w_ca = {"l": 0.0, "r": 0.0}
        w_foot = {"l": 0.0, "r": 0.0}
        total_w = 0.0

        for g in v.groups:
            w = g.weight
            if w <= 1e-6:
                continue
            name = vg_names.get(g.group, "")
            if not name:
                continue
            total_w += w

            if name == "head" or name.startswith(("head_", "jaw", "eye_", " hair_")):
                w_head += w
            elif name.startswith("neck"):
                w_neck += w
            elif name.startswith(("spine", "pelvis")):
                w_torso += w
            else:
                for sfx in ("l", "r"):
                    tag = f"_{sfx}"
                    if not name.endswith(tag):
                        continue
                    if name.startswith("clavicle"):
                        w_clav[sfx] += w
                        w_torso += 0.45 * w
                    elif name.startswith("upperarm"):
                        w_ua[sfx] += w
                    elif name.startswith("lowerarm"):
                        w_la[sfx] += w
                    elif name.startswith("hand") or name.startswith(finger_prefixes):
                        w_hand[sfx] += w
                    elif name.startswith("thigh"):
                        w_th[sfx] += w
                    elif name.startswith("calf"):
                        w_ca[sfx] += w
                    elif name.startswith(("foot", "ball", "toe")):
                        w_foot[sfx] += w

        inv_tot = 1.0 / total_w if total_w > 1e-6 else 0.0
        n_head = w_head * inv_tot
        n_neck = w_neck * inv_tot
        n_torso = w_torso * inv_tot
        n_la_all = (w_la["l"] + w_la["r"]) * inv_tot
        n_hand_all = (w_hand["l"] + w_hand["r"]) * inv_tot

        wp = bmw @ v.co
        dx = 0.0
        dy = 0.0
        dz = 0.0

        # -------------------------------------------------------------------
        # 1. Strong Athletic Neck & Upper Trapezius Slope (zero face/jaw bleed)
        # -------------------------------------------------------------------
        neck_z_lo = neck_h.z - 0.03
        neck_z_hi = neck_t.z + 0.01
        if neck_z_lo < wp.z < neck_z_hi and abs(wp.x) < 0.125:
            u_nz = _clamp((wp.z - neck_z_lo) / max(neck_z_hi - neck_z_lo, 1e-5))
            bell_z = math.sin(math.pi * u_nz) ** 1.15
            # Strict head/face protection so jaw/chin remain 100% untouched
            jaw_guard = _clamp(1.0 - 1.45 * n_head, 0.0, 1.0)
            neck_w_gate = _clamp(
                n_neck + 0.70 * n_torso + 0.55 * (w_clav["l"] + w_clav["r"]) * inv_tot,
                0.0,
                1.0,
            )
            rad_gate = 1.0 - _smoothstep(0.075, 0.122, abs(wp.x))
            neck_mask = bell_z * jaw_guard * neck_w_gate * rad_gate
            if neck_mask > 1e-5:
                # Smooth midline sign via tanh prevents center-seam creasing
                sx = math.tanh(wp.x / 0.014)
                sy = math.tanh(wp.y / 0.016)
                dx += sx * 0.0065 * neck_mask
                dy += 0.0035 * sy * neck_mask

        # Upper trapezius bridge from neck base onto clavicular shoulder slope
        trap_z_lo = chest_t.z - 0.025
        trap_z_hi = neck_h.z + 0.032
        if trap_z_lo < wp.z < trap_z_hi and 0.032 < abs(wp.x) < 0.145 and wp.y > -0.028:
            trap_z = math.sin(
                math.pi * _clamp((wp.z - trap_z_lo) / max(trap_z_hi - trap_z_lo, 1e-5))
            )
            trap_x = _smoothstep(0.032, 0.062, abs(wp.x)) * (
                1.0 - _smoothstep(0.112, 0.145, abs(wp.x))
            )
            trap_y = _smoothstep(-0.028, 0.018, wp.y)
            trap_gate = _clamp(1.0 - 1.5 * n_head - 2.0 * (n_la_all + n_hand_all))
            dz += 0.0038 * trap_z * trap_x * trap_y * trap_gate

        # -------------------------------------------------------------------
        # 2. Sculpted Pectoral Chest (with Sternal Cleavage Groove) & V-Taper Lats
        # -------------------------------------------------------------------
        torso_gate = _clamp(n_torso * 1.25, 0.0, 1.0) * _clamp(
            1.0 - 2.5 * (n_la_all + n_hand_all + n_head),
            0.0,
            1.0,
        )
        if torso_gate > 1e-4:
            # Pectoral slabs: crisp 0.0 groove at x=0 and defined lower-pec undercut
            pec_z_lo = chest_h.z - 0.045
            pec_z_hi = neck_h.z - 0.025
            if pec_z_lo < wp.z < pec_z_hi and wp.y < -0.025 and 0.010 < abs(wp.x) < 0.148:
                pec_x = _smoothstep(0.010, 0.038, abs(wp.x)) * (
                    1.0 - _smoothstep(0.105, 0.148, abs(wp.x))
                )
                pec_z = _smoothstep(chest_h.z - 0.045, chest_h.z - 0.015, wp.z) * (
                    1.0 - _smoothstep(neck_h.z - 0.055, neck_h.z - 0.025, wp.z)
                )
                front_fade = _smoothstep(0.028, 0.068, -wp.y)
                pec_amt = pec_x * pec_z * front_fade * torso_gate
                dy -= 0.0105 * pec_amt
                dx += _sign(wp.x) * 0.0018 * pec_amt

            # Upper V-taper latissimus dorsi sweep
            lat_z_lo = chest_h.z - 0.06
            lat_z_hi = neck_h.z - 0.04
            if lat_z_lo < wp.z < lat_z_hi and 0.095 < abs(wp.x) < 0.188:
                lat_x = _smoothstep(0.10, 0.128, abs(wp.x)) * (
                    1.0 - _smoothstep(0.162, 0.185, abs(wp.x))
                )
                lat_z = _smoothstep(lat_z_lo, lat_z_lo + 0.045, wp.z) * (
                    1.0 - _smoothstep(lat_z_hi - 0.035, lat_z_hi, wp.z)
                )
                lat_y = 0.45 + 0.55 * _smoothstep(-0.045, 0.025, wp.y)
                lat_amt = lat_x * lat_z * lat_y * torso_gate
                dx += _sign(wp.x) * 0.0085 * lat_amt
                dy += 0.0024 * _smoothstep(0.005, 0.065, wp.y) * lat_amt

            # Subtle athletic core taper (keeps waist tight between pelvis & ribcage)
            if pelvis_h.z < wp.z < chest_h.z - 0.035 and wp.y < -0.04:
                abs_z = math.sin(
                    math.pi
                    * _clamp(
                        (wp.z - waist_h.z + 0.04)
                        / max((chest_h.z - 0.04) - (waist_h.z - 0.04), 1e-4)
                    )
                )
                rectus_groove = _smoothstep(0.008, 0.026, abs(wp.x)) * (
                    1.0 - _smoothstep(0.062, 0.088, abs(wp.x))
                )
                dy -= 0.0024 * abs_z * rectus_groove * _smoothstep(0.045, 0.085, -wp.y) * torso_gate

        # -------------------------------------------------------------------
        # 3. Cut Muscular Arms (Deltoid Cap, Biceps Peak, Triceps Horseshoe, Forearms)
        #    + Subtle Athletic Quad/Calf Tone
        # -------------------------------------------------------------------
        arm_delta = Vector((0.0, 0.0, 0.0))
        for sfx in ("l", "r"):
            n_hand_s = w_hand[sfx] * inv_tot
            hand_fade = _clamp(1.0 - n_hand_s, 0.0, 1.0) ** 2
            if hand_fade <= 1e-4:
                continue

            n_ua_s = w_ua[sfx] * inv_tot
            n_clav_s = w_clav[sfx] * inv_tot
            n_la_s = w_la[sfx] * inv_tot

            # Upper arm & deltoid weight gate (excludes chest/opposite side & hands)
            ua_gate = (
                _clamp(n_ua_s + 0.85 * n_clav_s + 0.30 * n_la_s, 0.0, 1.0)
                * hand_fade
            )
            if ua_gate > 1e-4:
                ua_h, ua_t = side_bones[sfx]["ua"]
                ax = ua_t - ua_h
                L_ua = ax.length
                if L_ua > 1e-5:
                    t = (wp - ua_h).dot(ax) / (L_ua * L_ua)
                    if -0.14 <= t <= 1.02:
                        p_axis = ua_h + ax * t
                        r_vec = wp - p_axis
                        r_len = r_vec.length
                        if r_len > 1e-5:
                            r_dir = r_vec / r_len
                            ant = -r_dir.y
                            post = r_dir.y
                            sup = 0.55 * r_dir.z + 0.83 * abs(r_dir.x)

                            d_rad = 0.0
                            # Deltoid cap with deltoid-bicep separation tie-in at t ~ 0.35
                            if -0.10 < t < 0.38 and sup > 0.0:
                                u_d = _clamp((t + 0.10) / 0.48)
                                tie_in = 1.0 - 0.26 * math.exp(-(((t - 0.35) / 0.055) ** 2))
                                d_rad += 0.0105 * math.sin(math.pi * u_d) * sup * tie_in

                            # Peaked Biceps Brachii belly
                            if 0.24 < t < 0.88:
                                bic_dir = ant * 0.85 + 0.25 * r_dir.z
                                if bic_dir > 0.0:
                                    u_b = _clamp((t - 0.24) / 0.64)
                                    d_rad += (
                                        0.0115
                                        * (math.sin(math.pi * u_b) ** 1.15)
                                        * (bic_dir ** 1.4)
                                    )

                            # Triceps Horseshoe (lateral/long head + distal tendon flat)
                            if 0.18 < t < 0.82 and post > 0.0:
                                u_tr = _clamp((t - 0.18) / 0.64)
                                tendon_flat = 1.0 - 0.35 * math.exp(
                                    -(((t - 0.68) / 0.12) ** 2)
                                )
                                d_rad += (
                                    0.0098
                                    * math.sin(math.pi * u_tr)
                                    * (post ** 1.3)
                                    * tendon_flat
                                )

                            # Overall athletic upper-arm girth across [0.0, 0.95]
                            if -0.02 < t < 0.96:
                                girth_env = _smoothstep(-0.02, 0.12, t) * (
                                    1.0 - _smoothstep(0.80, 0.95, t)
                                )
                                d_rad += 0.0035 * girth_env

                            if d_rad != 0.0:
                                arm_delta += r_dir * (d_rad * ua_gate)

            # Forearm brachioradialis ridge & flexor cut, tapering strictly to 0 at wrist
            la_gate = _clamp(n_la_s + 0.32 * n_ua_s, 0.0, 1.0) * hand_fade
            if la_gate > 1e-4:
                la_h, la_t = side_bones[sfx]["la"]
                hand_h, _ = side_bones[sfx]["hand"]
                fax = la_t - la_h
                Lf = fax.length
                if Lf > 1e-5:
                    tf = (wp - la_h).dot(fax) / (Lf * Lf)
                    # Additional spatial wrist guard relative to hand_h
                    wrist_dist = (wp - hand_h).length
                    wrist_guard = _smoothstep(0.022, 0.060, wrist_dist)
                    if -0.08 < tf < 0.85 and wrist_guard > 1e-4:
                        pf_axis = la_h + fax * tf
                        rf_vec = wp - pf_axis
                        rf_len = rf_vec.length
                        if rf_len > 1e-5:
                            rf_dir = rf_vec / rf_len
                            taper_env = (
                                _smoothstep(-0.08, 0.14, tf)
                                * (1.0 - _smoothstep(0.35, 0.82, tf))
                                * (1.0 - _smoothstep(0.76, 0.85, tf))
                                * wrist_guard
                            )
                            brach_align = max(
                                0.0,
                                0.62 * rf_dir.z + 0.58 * abs(rf_dir.x) - 0.22 * rf_dir.y,
                            )
                            flex_align = max(
                                0.0,
                                -0.76 * rf_dir.y - 0.32 * rf_dir.z,
                            )
                            d_brach = 0.0092 * (brach_align ** 1.25)
                            d_flex = 0.0055 * (flex_align ** 1.25)
                            groove = 1.0 + 0.18 * math.cos(
                                4.0 * math.atan2(rf_vec.z, rf_vec.y)
                            )
                            d_fore = taper_env * ((d_brach + d_flex) * groove + 0.0016)
                            arm_delta += rf_dir * (d_fore * la_gate)

            # Subtle athletic gastrocnemius calf & quad sweep (ankles/feet untouched)
            n_foot_s = w_foot[sfx] * inv_tot
            n_ca_s = w_ca[sfx] * inv_tot
            n_th_s = w_th[sfx] * inv_tot
            if n_th_s > 0.05:
                th_h, th_t = side_bones[sfx]["th"]
                tax = th_t - th_h
                Lt = tax.length
                if Lt > 1e-5:
                    tt = (wp - th_h).dot(tax) / (Lt * Lt)
                    if 0.12 < tt < 0.88:
                        rv = wp - (th_h + tax * tt)
                        rl = rv.length
                        if rl > 1e-5:
                            rd = rv / rl
                            quad_dir = max(0.0, -0.80 * rd.y + 0.35 * abs(rd.x))
                            d_th = (
                                0.0038
                                * math.sin(math.pi * _clamp((tt - 0.12) / 0.76))
                                * (quad_dir ** 1.2)
                                * _clamp(n_th_s, 0.0, 1.0)
                            )
                            arm_delta += rd * d_th

            if n_ca_s > 0.05 and n_foot_s < 0.45:
                ca_h, ca_t = side_bones[sfx]["ca"]
                cax = ca_t - ca_h
                Lc = cax.length
                if Lc > 1e-5:
                    tc = (wp - ca_h).dot(cax) / (Lc * Lc)
                    if 0.08 < tc < 0.68:
                        rv = wp - (ca_h + cax * tc)
                        rl = rv.length
                        if rl > 1e-5:
                            rd = rv / rl
                            gastroc = max(0.0, 0.85 * rd.y + 0.25 * abs(rd.x))
                            d_ca = (
                                0.0042
                                * math.sin(math.pi * _clamp((tc - 0.08) / 0.60))
                                * (gastroc ** 1.25)
                                * _clamp(n_ca_s * (1.0 - 2.0 * n_foot_s), 0.0, 1.0)
                            )
                            arm_delta += rd * d_ca

        wp.x += dx + arm_delta.x
        wp.y += dy + arm_delta.y
        wp.z += dz + arm_delta.z
        v.co = bmw_inv @ wp

    _recalc_smooth_normals(basemesh)
    bpy.context.view_layer.update()
    print("[Physique] Cut muscular Sri Lankan martial-artist physique sculpted.")


# ---------------------------------------------------------------------------
# B. 5-Bone Layered Volumetric Hair-Card System (96 Skull-Hugging Swept Ribbons)
# ---------------------------------------------------------------------------


def _make_feathered_espresso_png(width: int = 256, height: int = 256) -> bytes:
    """Create a packed 256x256 RGBA PNG placeholder for `HeroLayeredStrands_PBR`.

    `dhyana-forge skin-craft` upgrades `HeroLayeredStrands_PBR` with high-detail
    keratin strand albedo + anisotropic strand normals; this PNG provides soft
    feathered `BLEND` strand alpha and dark-espresso tone directly out of Blender.
    """
    rows = []
    for py in range(height):
        # PNG row 0 is top of image -> UV v = 1.0 (feathered tip); bottom -> v = 0.0 (root)
        v = 1.0 - (py / max(height - 1, 1))
        row = bytearray([0])  # filter type 0
        for px in range(width):
            u = px / max(width - 1, 1)
            # Softly feathered lateral ribbon borders so wide overlapping locks blend seamlessly
            edge_env = _smoothstep(0.02, 0.24, u) * (1.0 - _smoothstep(0.76, 0.98, u))
            comb = (
                0.56
                + 0.22 * math.sin(u * math.pi * 24.0 + 0.6 * math.sin(v * 4.5))
                + 0.13 * math.sin(u * math.pi * 52.0 + 1.1)
                + 0.09 * math.cos(u * math.pi * 84.0)
            )
            root_fade = _smoothstep(0.0, 0.10, v) * 0.25 + 0.75
            tip_taper = 1.0 - 0.82 * (_smoothstep(0.52, 1.0, v) ** 1.35)
            alpha_f = _clamp(edge_env * root_fade * (0.35 + 0.85 * comb) * tip_taper)

            # Warm dark-espresso Sri Lankan hair pigment (#14100E .. #261D18)
            sheen = _clamp(comb, 0.0, 1.0) * (0.30 + 0.70 * math.sin(math.pi * _clamp(v)))
            r = int(_clamp(18.0 + 19.0 * sheen, 0.0, 255.0))
            g = int(_clamp(14.0 + 14.0 * sheen, 0.0, 255.0))
            b = int(_clamp(12.0 + 11.0 * sheen, 0.0, 255.0))
            a = int(_clamp(alpha_f * 255.0, 0.0, 255.0))
            row.extend((r, g, b, a))
        rows.append(bytes(row))

    raw_data = b"".join(rows)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw_data, level=6)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _build_layered_strands_material() -> bpy.types.Material:
    mat_name = "HeroLayeredStrands_PBR"
    old_mat = bpy.data.materials.get(mat_name)
    if old_mat is not None:
        bpy.data.materials.remove(old_mat, do_unlink=True)

    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    mat.use_backface_culling = False
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "BLENDED"
        except Exception:  # noqa: BLE001
            pass
    if hasattr(mat, "shadow_method"):
        mat.shadow_method = "CLIP"

    img_name = "HeroLayeredStrands_Placeholder"
    old_img = bpy.data.images.get(img_name)
    if old_img is not None:
        bpy.data.images.remove(old_img, do_unlink=True)

    png_bytes = _make_feathered_espresso_png(256, 256)
    img = bpy.data.images.new(name=img_name, width=256, height=256, alpha=True)
    img.file_format = "PNG"
    img.pack(data=png_bytes, data_len=len(png_bytes))
    if hasattr(img, "colorspace_settings"):
        img.colorspace_settings.name = "sRGB"

    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out_node = nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (420, 0)

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = 0.62
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0

    tex_node = nodes.new("ShaderNodeTexImage")
    tex_node.location = (-260, 0)
    tex_node.image = img
    tex_node.extension = "CLIP"

    links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    return mat


def _add_five_hair_spring_bones(rig: bpy.types.Object, z_c: float) -> List[str]:
    """Add 5 dynamic spring-bones parented to `head` on `HeroRig`."""
    spring_specs = [
        ("hair_fringe_c", Vector((0.0, -0.085, z_c + 0.082)), Vector((0.0, -0.125, z_c + 0.098))),
        ("hair_fringe_l", Vector((0.042, -0.075, z_c + 0.078)), Vector((0.068, -0.110, z_c + 0.092))),
        ("hair_fringe_r", Vector((-0.042, -0.075, z_c + 0.078)), Vector((-0.068, -0.110, z_c + 0.092))),
        ("hair_crown_f", Vector((0.0, -0.035, z_c + 0.112)), Vector((0.0, -0.075, z_c + 0.138))),
        ("hair_crown_b", Vector((0.0, 0.030, z_c + 0.108)), Vector((0.0, 0.010, z_c + 0.136))),
    ]

    prev_active = bpy.context.view_layer.objects.active
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")

    rig_mw_inv = rig.matrix_world.inverted()
    ebs = rig.data.edit_bones
    head_eb = ebs.get("head")
    if head_eb is None:
        for candidate in ebs:
            if candidate.name.lower() == "head":
                head_eb = candidate
                break
    if head_eb is None:
        bpy.ops.object.mode_set(mode="OBJECT")
        raise KeyError(f"Could not find 'head' edit_bone in rig '{rig.name}'")

    created_names: List[str] = []
    for b_name, h_ws, t_ws in spring_specs:
        eb = ebs.get(b_name)
        if eb is None:
            eb = ebs.new(b_name)
        eb.head = rig_mw_inv @ h_ws
        eb.tail = rig_mw_inv @ t_ws
        eb.use_connect = False
        eb.parent = head_eb
        eb.use_deform = True
        eb.roll = 0.0
        created_names.append(b_name)

    bpy.ops.object.mode_set(mode="OBJECT")
    if prev_active is not None and prev_active.name in bpy.data.objects:
        bpy.context.view_layer.objects.active = prev_active
    bpy.context.view_layer.update()
    return created_names


def _reshape_undercap_hair(
    base_hair_obj: bpy.types.Object,
    body_bvh: BVHTree,
    z_c: float,
) -> None:
    """Taper puffy `short01` helmet top closer to skull as a dense barber-fade scalp base."""
    if base_hair_obj is None or base_hair_obj.type != "MESH":
        return

    head_center = Vector((0.0, -0.008, z_c + 0.025))
    hmw = base_hair_obj.matrix_world.copy()
    hmw_inv = hmw.inverted()

    for v in base_hair_obj.data.vertices:
        wp = hmw @ v.co
        if wp.z > z_c + 0.045:
            pull_blend = _smoothstep(z_c + 0.045, z_c + 0.072, wp.z)
            factor = 1.0 - 0.055 * pull_blend
            wp = head_center + (wp - head_center) * factor

        loc, norm, _idx, _dist = body_bvh.find_nearest(wp)
        if loc is not None and norm is not None:
            out_n = norm if norm.dot(wp - head_center) >= 0.0 else -norm
            signed_gap = (wp - loc).dot(out_n)
            if signed_gap < 0.0015:
                wp = loc + out_n * 0.0016

        v.co = hmw_inv @ wp

    vg_head = base_hair_obj.vertex_groups.get("head")
    if vg_head is None:
        base_hair_obj.vertex_groups.clear()
        vg_head = base_hair_obj.vertex_groups.new(name="head")
    all_indices = [v.index for v in base_hair_obj.data.vertices]
    if all_indices:
        for vg in base_hair_obj.vertex_groups:
            if vg.name != "head":
                vg.remove(all_indices)
        vg_head.add(all_indices, 1.0, "REPLACE")

    _recalc_smooth_normals(base_hair_obj)
    bpy.context.view_layer.update()


def _project_to_scalp_surface(
    pt: Vector,
    head_center: Vector,
    body_bvh: BVHTree,
    undercap_bvh: BVHTree,
) -> Tuple[Vector, Vector]:
    """Project `pt` onto a smooth C1 scalp/undercap envelope around the cranium.

    Blends seamlessly from `HeroBody + 1.8 mm` at the lower front hairline onto the
    outer surface of `short01` so ribbons starting at `z_c + 0.056..0.072` cover the
    front cap rim cleanly without snapping or kinking at the cap boundary.
    """
    b_loc, b_norm, _bi, _bd = body_bvh.find_nearest(pt)
    if b_loc is None or b_norm is None:
        radial = (pt - head_center).normalized()
        return (pt, radial)

    bn = b_norm.copy()
    if bn.dot(b_loc - head_center) < 0.0:
        bn = -bn
    bn.normalize()

    base_shell_h = 0.0018
    u_loc, u_norm, _ui, _ud = undercap_bvh.find_nearest(pt)
    if u_loc is not None and u_norm is not None:
        un = u_norm.copy()
        if un.dot(u_loc - head_center) < 0.0:
            un = -un
        un.normalize()

        # Check tangential distance so points below short01's front rim don't snap upward onto the rim
        diff_ub = u_loc - b_loc
        radial_h = diff_ub.dot(bn)
        tang_err = (diff_ub - bn * radial_h).length
        if tang_err < 0.0075 and radial_h > base_shell_h:
            blend_u = 1.0 - _smoothstep(0.0022, 0.0075, tang_err)
            h_surf = base_shell_h * (1.0 - blend_u) + radial_h * blend_u
            surf_n = (bn * (1.0 - 0.55 * blend_u) + un * (0.55 * blend_u)).normalized()
            return (b_loc + bn * h_surf, surf_n)

    return (b_loc + bn * base_shell_h, bn)


def _find_hairline_or_crown_root(
    seed: Vector,
    z_c: float,
    head_center: Vector,
    body_bvh: BVHTree,
    undercap_bvh: BVHTree,
) -> Tuple[Vector, Vector] | None:
    """Locate root on exact hairline height `seed.z` for front/side locks, or radially on top crown."""
    if seed.z < z_c + 0.092:
        # Horizontal inward ray at exact Z=seed.z preserves lower front hairline z_c + 0.056..0.072!
        axis_pt = Vector((0.0, -0.008, seed.z))
        horiz = Vector((seed.x - axis_pt.x, seed.y - axis_pt.y, 0.0))
        if horiz.length < 1e-5:
            horiz = Vector((0.0, -1.0, 0.0))
        else:
            horiz.normalize()
        ray_orig = axis_pt + horiz * 0.26
        hit_b, _nb, _, _ = body_bvh.ray_cast(ray_orig, -horiz, 0.30)
        if hit_b is not None:
            return _project_to_scalp_surface(hit_b, head_center, body_bvh, undercap_bvh)

    # Top dome radial inward raycast
    ray_dir = (seed - head_center).normalized()
    ray_orig = head_center + ray_dir * 0.28
    hit_u, _nu, _, _ = undercap_bvh.ray_cast(ray_orig, -ray_dir, 0.34)
    if hit_u is not None:
        return _project_to_scalp_surface(hit_u, head_center, body_bvh, undercap_bvh)
    hit_b, _nb, _, _ = body_bvh.ray_cast(ray_orig, -ray_dir, 0.34)
    if hit_b is not None:
        return _project_to_scalp_surface(hit_b, head_center, body_bvh, undercap_bvh)
    return _project_to_scalp_surface(seed, head_center, body_bvh, undercap_bvh)


def _generate_zone_lock_specs(z_c: float) -> List[Dict]:
    """Generate 96 overlapping, skull-hugging Sri Lankan swept wavy hair ribbons across 5 zones."""
    rng = random.Random(20270502)
    specs: List[Dict] = []

    # 1. Front Hairline Swept Quiff / Fringe (`hair_fringe_c`, 24 ribbons)
    # Rooted directly along the lower front hairline (z_c + 0.056..0.072) to completely cover short01's rim,
    # sweeping smoothly upward, backward (+Y), and slightly right (-X) across the crown!
    for i in range(24):
        tier = i // 8  # 3 staggered overlapping hairline rows (0: z_c+0.056..0.061, 1: +0.062..0.067, 2: +0.068..0.072)
        k = i % 8
        frac = (k / 7.0) * 2.0 - 1.0 + (0.07 if tier == 1 else (-0.05 if tier == 2 else 0.0))
        frac = _clamp(frac, -1.05, 1.05)
        x_seed = frac * 0.043 + rng.uniform(-0.002, 0.002)
        # Subtle natural widow's/arch curve across front hairline within z_c + 0.056..0.072
        z_base = z_c + 0.0565 + 0.0062 * tier + 0.0022 * (1.0 - 0.6 * frac * frac)
        z_seed = _clamp(z_base + rng.uniform(-0.0010, 0.0010), z_c + 0.0555, z_c + 0.0725)
        y_seed = -0.115
        # Flow tangent: upward over hairline, backward (+Y) over skull, and swept slightly right (-X)
        flow_vec = Vector((-0.26 - 0.08 * frac, 0.72, 0.64)).normalized()
        w_base = rng.uniform(0.019, 0.026)
        specs.append(
            {
                "bone": "hair_fringe_c",
                "seed": Vector((x_seed, y_seed, z_seed)),
                "flow": flow_vec,
                "length": rng.uniform(0.060, 0.082),
                "width": w_base,
                "tip_ratio": rng.uniform(0.54, 0.60),
                "tier_lift": 0.00035 * tier,
                "wave_phase": rng.uniform(0.0, 2.4) + 0.35 * frac,
                "roll": rng.uniform(-0.14, 0.14),
            }
        )

    # 2. Left Front-Temple & Side-Part Swept Ribbons (`hair_fringe_l`, 18 ribbons, +X side)
    # Starts right at left front-temple hairline (z_c + 0.056..0.072) & upper temple, sweeping back-and-slightly-right
    for i in range(18):
        tier = i // 6  # 0..2 vertical tiers starting at z_c + 0.056
        col = i % 6    # 0..5 front hairline corner around temple
        u_c = col / 5.0
        angle = 0.42 + 0.92 * u_c  # radians from front (-Y) around left temple (+X)
        x_seed = 0.088 * math.sin(angle)
        y_seed = -0.008 - 0.105 * math.cos(angle)
        z_seed = z_c + 0.0565 + 0.0072 * tier + 0.004 * u_c + rng.uniform(-0.0012, 0.0012)
        flow_vec = Vector((-0.24 - 0.10 * (1.0 - u_c), 0.84, 0.48 - 0.10 * u_c)).normalized()
        w_base = rng.uniform(0.0185, 0.025)
        specs.append(
            {
                "bone": "hair_fringe_l",
                "seed": Vector((x_seed, y_seed, z_seed)),
                "flow": flow_vec,
                "length": rng.uniform(0.056, 0.076),
                "width": w_base,
                "tip_ratio": rng.uniform(0.53, 0.59),
                "tier_lift": 0.0003 * tier,
                "wave_phase": rng.uniform(0.0, 3.14),
                "roll": rng.uniform(-0.14, 0.14),
            }
        )

    # 3. Right Front-Temple & Side Swept Ribbons (`hair_fringe_r`, 18 ribbons, -X side)
    # Starts right at right front-temple hairline (z_c + 0.056..0.072), sweeping smoothly backward along right crown
    for i in range(18):
        tier = i // 6
        col = i % 6
        u_c = col / 5.0
        angle = 0.42 + 0.92 * u_c
        x_seed = -0.088 * math.sin(angle)
        y_seed = -0.008 - 0.105 * math.cos(angle)
        z_seed = z_c + 0.0565 + 0.0072 * tier + 0.004 * u_c + rng.uniform(-0.0012, 0.0012)
        flow_vec = Vector((-0.10 * (1.0 - u_c) + 0.08 * u_c, 0.86, 0.46 - 0.10 * u_c)).normalized()
        w_base = rng.uniform(0.0185, 0.025)
        specs.append(
            {
                "bone": "hair_fringe_r",
                "seed": Vector((x_seed, y_seed, z_seed)),
                "flow": flow_vec,
                "length": rng.uniform(0.056, 0.076),
                "width": w_base,
                "tip_ratio": rng.uniform(0.53, 0.59),
                "tier_lift": 0.0003 * tier,
                "wave_phase": rng.uniform(0.0, 3.14),
                "roll": rng.uniform(-0.14, 0.14),
            }
        )

    # 4. Flowing Wavy Front/Mid Crown Ribbons (`hair_crown_f`, 20 ribbons)
    # Sweeping smoothly backward (+Y) and slightly right (-X) across the top of the skull
    for i in range(20):
        row = i // 5  # 0..3 front-to-mid crown tiers
        col = i % 5   # 0..4 lateral spread
        frac_x = (col / 4.0) * 2.0 - 1.0 + (0.09 if row % 2 == 1 else -0.09)
        x_seed = frac_x * 0.048 + rng.uniform(-0.0025, 0.0025)
        y_seed = -0.068 + 0.022 * row + rng.uniform(-0.0025, 0.0025)
        z_seed = z_c + 0.115 + 0.008 * (1.0 - 0.35 * abs(frac_x))
        flow_vec = Vector((-0.22 - 0.06 * frac_x, 0.94, 0.12)).normalized()
        w_base = rng.uniform(0.0195, 0.026)
        specs.append(
            {
                "bone": "hair_crown_f",
                "seed": Vector((x_seed, y_seed, z_seed)),
                "flow": flow_vec,
                "length": rng.uniform(0.058, 0.080),
                "width": w_base,
                "tip_ratio": rng.uniform(0.54, 0.58),
                "tier_lift": 0.00025 * (3 - row),
                "wave_phase": rng.uniform(0.0, 3.14),
                "roll": rng.uniform(-0.12, 0.12),
            }
        )

    # 5. Skull-Hugging Upper-Back Crown Ribbons (`hair_crown_b`, 16 ribbons)
    # Flows smoothly over the posterior vertex and down the back crown into the barber fade
    for i in range(16):
        row = i // 4  # 0..3 vertex-to-occipital tiers
        col = i % 4
        frac_x = (col / 3.0) * 2.0 - 1.0 + (0.10 if row % 2 == 1 else -0.10)
        x_seed = frac_x * 0.048 + rng.uniform(-0.0025, 0.0025)
        y_seed = 0.005 + 0.022 * row + rng.uniform(-0.0025, 0.0025)
        z_seed = z_c + 0.118 - 0.012 * row
        flow_vec = Vector((-0.12 + 0.16 * frac_x, 0.80, -0.45 - 0.12 * row)).normalized()
        w_base = rng.uniform(0.0185, 0.025)
        specs.append(
            {
                "bone": "hair_crown_b",
                "seed": Vector((x_seed, y_seed, z_seed)),
                "flow": flow_vec,
                "length": rng.uniform(0.055, 0.072),
                "width": w_base,
                "tip_ratio": rng.uniform(0.53, 0.58),
                "tier_lift": 0.0002 * (3 - row),
                "wave_phase": rng.uniform(0.0, 3.14),
                "roll": rng.uniform(-0.12, 0.12),
            }
        )

    assert len(specs) == 96, f"Expected 96 hair ribbons, built {len(specs)}"
    return specs


def build_layered_animated_hair(
    basemesh: bpy.types.Object,
    rig: bpy.types.Object,
    base_hair_obj: bpy.types.Object,
    z_c: float,
) -> bpy.types.Object:
    """Create 5 spring bones, taper undercap, and build 96 skull-hugging swept 3D hair ribbons."""
    bpy.context.view_layer.update()

    # 1. Add 5 hair spring bones under `head`
    spring_bones = _add_five_hair_spring_bones(rig, z_c)

    # 2. Build world-space skull BVH and taper `base_hair_obj` into barber-fade undercap
    body_bvh = _build_world_bvh(basemesh)
    _reshape_undercap_hair(base_hair_obj, body_bvh, z_c)
    undercap_bvh = (
        _build_world_bvh(base_hair_obj)
        if (base_hair_obj is not None and base_hair_obj.type == "MESH")
        else body_bvh
    )

    # Remove any previous HeroLayeredHair object/mesh cleanly on hot-reload
    obj_name = "HeroLayeredHair"
    old_obj = bpy.data.objects.get(obj_name)
    if old_obj is not None:
        old_data = old_obj.data
        bpy.data.objects.remove(old_obj, do_unlink=True)
        if old_data is not None and old_data.users == 0:
            bpy.data.meshes.remove(old_data)

    head_center = Vector((0.0, -0.008, z_c + 0.025))
    lock_specs = _generate_zone_lock_specs(z_c)

    # 7 lengthwise segments (8 stations) x 3 crosswise vertices (2 strips) = 14 quads per ribbon
    n_segs = 7
    s_stations = tuple(k / n_segs for k in range(n_segs + 1))
    u_norms = (-1.0, 0.0, 1.0)
    u_uvs = (0.05, 0.50, 0.95)

    verts: List[Vector] = []
    faces: List[Tuple[int, int, int, int]] = []
    face_uvs: List[Tuple[Tuple[float, float], ...]] = []
    vert_weight_meta: List[Tuple[str, float]] = []

    for spec in lock_specs:
        root_res = _find_hairline_or_crown_root(
            spec["seed"], z_c, head_center, body_bvh, undercap_bvh
        )
        if root_res is None:
            continue
        surf_p, surf_n = root_res

        # Initial tangent direction projected strictly onto the local skull/scalp surface
        raw_flow: Vector = spec["flow"]
        dir_t = raw_flow - surf_n * raw_flow.dot(surf_n)
        if dir_t.length < 1e-4:
            fallback = Vector((-0.2, 0.85, 0.45))
            dir_t = fallback - surf_n * fallback.dot(surf_n)
        dir_t.normalize()

        L_lock: float = spec["length"]
        ds = L_lock / n_segs
        w_base: float = spec["width"]
        tip_ratio: float = spec["tip_ratio"]
        tier_lift: float = spec["tier_lift"]
        wave_phase: float = spec["wave_phase"]
        roll_ang: float = spec["roll"]
        bone_name: str = spec["bone"]

        # Geodesically march along the curved head/hair-cap surface so every ribbon hugs the skull!
        surf_pts: List[Vector] = [surf_p]
        surf_norms: List[Vector] = [surf_n]
        cur_p = surf_p.copy()
        cur_n = surf_n.copy()
        cur_t = dir_t.copy()
        prev_wave = 0.0

        for k in range(1, n_segs + 1):
            s = k / n_segs
            side_t = cur_t.cross(cur_n)
            if side_t.length < 1e-5:
                side_t = Vector((1.0, 0.0, 0.0))
            else:
                side_t.normalize()

            # Gentle S-wave (3 mm amplitude) ramped smoothly away from anchored root
            cur_wave = 0.003 * math.sin(s * 5.0 + wave_phase) * _smoothstep(0.0, 0.25, s)
            d_wave = cur_wave - prev_wave
            prev_wave = cur_wave

            cand_p = cur_p + cur_t * ds + side_t * d_wave
            proj_p, proj_n = _project_to_scalp_surface(
                cand_p, head_center, body_bvh, undercap_bvh
            )

            # Parallel-transport tangent vector onto the updated curved skull normal
            next_t = cur_t - proj_n * cur_t.dot(proj_n)
            if next_t.length > 1e-5:
                next_t.normalize()
                cur_t = next_t

            cur_p = proj_p
            cur_n = proj_n
            surf_pts.append(cur_p)
            surf_norms.append(cur_n)

        # Compute lifted centerline points: arches at most ~4.5 mm smoothly over undercap
        # and curves back down parallel to the head surface at s = 1.0!
        lifts: List[float] = []
        centers: List[Vector] = []
        for idx_s, s in enumerate(s_stations):
            sp = surf_pts[idx_s]
            sn = surf_norms[idx_s]
            if s == 0.0:
                lift_s = -0.0004
            else:
                lift_s = (
                    0.0045 * math.sin(math.pi * (s ** 0.85))
                    + 0.0012 * s
                    + tier_lift * math.sin(math.pi * s)
                )
            lifts.append(lift_s)
            centers.append(sp + sn * lift_s)

        base_v_idx = len(verts)
        cos_r = math.cos(roll_ang)
        sin_r = math.sin(roll_ang)

        for idx_s, s in enumerate(s_stations):
            sp = surf_pts[idx_s]
            sn = surf_norms[idx_s]
            lift_s = lifts[idx_s]

            if idx_s == 0:
                tang = (centers[1] - centers[0]).normalized()
            elif idx_s == len(s_stations) - 1:
                tang = (centers[-1] - centers[-2]).normalized()
            else:
                tang = (centers[idx_s + 1] - centers[idx_s - 1]).normalized()

            lat0 = tang.cross(sn)
            if lat0.length < 1e-5:
                lat0 = Vector((1.0, 0.0, 0.0))
            else:
                lat0.normalize()
            norm_ortho = lat0.cross(tang).normalized()

            lat = (lat0 * cos_r + norm_ortho * sin_r).normalized()

            # Wide flowing ribbon profile: 1.8-2.6 cm wide, gently tapering only to ~0.55x at tip
            if s < 0.18:
                w_cur = w_base * (0.88 + 0.12 * (s / 0.18))
            else:
                t_tap = (s - 0.18) / 0.82
                w_cur = w_base * (1.0 - (1.0 - tip_ratio) * (t_tap ** 1.1))
            half_w = 0.5 * w_cur

            # Subtle 1.0 mm volumetric camber so wide ribbons follow skull curvature smoothly
            camber = 0.0010 * (0.3 + 0.7 * math.sin(math.pi * _clamp(s)))

            for u_n in u_norms:
                # Project crosswise offset onto curved scalp shell so 2.5 cm wide ribbons hug the sphere concentrically!
                edge_seed = sp + lat * (u_n * half_w)
                edge_surf, edge_n = _project_to_scalp_surface(
                    edge_seed, head_center, body_bvh, undercap_bvh
                )
                ridge = camber * (1.0 - 0.85 * (u_n * u_n))
                eff_lift = max(-0.0004, lift_s + ridge) if s == 0.0 else max(0.0009, lift_s + ridge)
                vp = edge_surf + edge_n * eff_lift

                # Ensure zero forehead/skull skin intersection even at tucked roots
                b_loc, b_norm, _, _ = body_bvh.find_nearest(vp)
                if b_loc is not None and b_norm is not None:
                    bn = b_norm if b_norm.dot(b_loc - head_center) >= 0.0 else -b_norm
                    min_skin = 0.0012 if s == 0.0 else 0.0024
                    if (vp - b_loc).dot(bn) < min_skin:
                        vp = b_loc + bn * min_skin

                verts.append(vp)
                vert_weight_meta.append((bone_name, s))

        # Stitch 7 x 2 = 14 quads for this ribbon
        for r_i in range(n_segs):
            s0 = s_stations[r_i]
            s1 = s_stations[r_i + 1]
            for c_i in range(2):
                i00 = base_v_idx + r_i * 3 + c_i
                i01 = base_v_idx + r_i * 3 + (c_i + 1)
                i11 = base_v_idx + (r_i + 1) * 3 + (c_i + 1)
                i10 = base_v_idx + (r_i + 1) * 3 + c_i
                faces.append((i00, i01, i11, i10))
                face_uvs.append(
                    (
                        (u_uvs[c_i], s0),
                        (u_uvs[c_i + 1], s0),
                        (u_uvs[c_i + 1], s1),
                        (u_uvs[c_i], s1),
                    )
                )

    # Build Blender mesh & object in rig world alignment
    hair_mesh = bpy.data.meshes.new(f"{obj_name}Mesh")
    hair_mesh.from_pydata([tuple(v) for v in verts], [], faces)
    hair_mesh.update()

    uv_layer = hair_mesh.uv_layers.new(name="UVMap")
    for poly_idx, poly in enumerate(hair_mesh.polygons):
        quad_uv = face_uvs[poly_idx]
        for local_k, loop_idx in enumerate(poly.loop_indices):
            uv_layer.data[loop_idx].uv = quad_uv[local_k]

    hair_obj = bpy.data.objects.new(obj_name, hair_mesh)
    target_coll = (
        rig.users_collection[0]
        if rig.users_collection
        else bpy.context.scene.collection
    )
    target_coll.objects.link(hair_obj)

    # Parent & bind Armature modifier to HeroRig
    hair_obj.parent = rig
    hair_obj.matrix_parent_inverse = rig.matrix_world.inverted()
    arm_mod = hair_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = rig

    # Assign smooth root-to-tip vertex group weights (roots & lower hairline snug to head, tips dynamic)
    vg_head = hair_obj.vertex_groups.new(name="head")
    vg_zones = {b_name: hair_obj.vertex_groups.new(name=b_name) for b_name in spring_bones}

    for v_idx, (zone_bone, s_val) in enumerate(vert_weight_meta):
        if s_val <= 1e-6:
            vg_head.add([v_idx], 1.0, "REPLACE")
        else:
            w_spring = (s_val ** 1.55) * 0.82
            w_head = 1.0 - w_spring
            vg_head.add([v_idx], w_head, "REPLACE")
            vg_zones[zone_bone].add([v_idx], w_spring, "REPLACE")

    # Assign HeroLayeredStrands_PBR material
    mat = _build_layered_strands_material()
    hair_obj.data.materials.clear()
    hair_obj.data.materials.append(mat)

    _recalc_smooth_normals(hair_obj)
    bpy.context.view_layer.update()
    print(
        f"[Hair] Added {len(spring_bones)} spring bones + {len(lock_specs)} skull-hugging swept hair ribbons ({len(faces)} quads)."
    )
    return hair_obj
