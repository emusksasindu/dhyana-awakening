"""Procedural AAA Sri Lankan Dhyana Yogi & Angampora Martial-Arts Warrior Outfit.

Builds skin-weighted, zero-clipping martial & monastic cloth garments directly
from ``HeroBody``'s subdivided quad topology and ``HeroRig``'s 53-bone weights,
using ``bmesh.ops.bisect_plane`` for razor-straight tailored hems, collars,
armholes, and cuffs while keeping ``HeroBody`` barefoot with bare muscular arms:
  1. ``YogiMartialPants``    — Tapered charcoal-indigo woven linen trousers + bump folds
  2. ``YogiShinWraps``       — Bound natural hemp ankle/shin wraps above bare feet
  3. ``YogiMartialTunic``    — Broad-shouldered V-neck saffron-terracotta gi + raised gold lapel
  4. ``YogiWaistSash``       — Antique saffron-gold martial obi waist sash
  5. ``MartialForearmWraps`` — Bound natural hemp wrist/forearm wraps
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Set, Tuple, Union

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


# ---------------------------------------------------------------------------
# 1. Procedural 1024x1024 Woven Fabric PBR Textures & glTF 2.0 Materials
# ---------------------------------------------------------------------------

def _make_woven_cloth_image(
    name: str,
    base_rgb: Tuple[float, float, float],
    accent_rgb: Optional[Tuple[float, float, float]] = None,
    trim_band: bool = False,
    wrap_stripes: bool = False,
    weave_strength: float = 1.0,
    drape_folds: bool = False,
    size: int = 1024,
) -> bpy.types.Image:
    """Generate a high-definition procedural woven linen/cotton/hemp RGBA image."""
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)

    img = bpy.data.images.new(name, width=size, height=size, alpha=False)
    try:
        img.colorspace_settings.name = "sRGB"
    except Exception:
        pass

    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]

    # Fine warp/weft linen weave micro-variation + multi-frequency organic slub grain
    weave = np.sin(u * 260.0) * np.sin(v * 260.0)
    cross_threads = 0.5 * (
        np.sin(u * 520.0 + 0.35 * np.sin(v * 38.0))
        + np.sin(v * 520.0 + 0.35 * np.sin(u * 42.0))
    )
    twill_diag = np.sin((u + v) * 340.0) * 0.35
    slub_grain = (
        0.55 * np.sin(u * 47.0 + v * 13.0) * np.cos(v * 71.0 - u * 19.0)
        + 0.30 * np.sin(u * 137.0 - v * 97.0)
        + 0.15 * np.cos(u * 29.0 + v * 23.0)
    )

    ws = float(weave_strength)
    shade = (
        1.0
        + (0.068 * ws) * weave
        + (0.032 * ws) * cross_threads
        + (0.022 * ws) * twill_diag
        + (0.042 * ws) * slub_grain
    )

    if drape_folds:
        # Subtle vertical & diagonal woven fabric fold shading for martial trousers
        vert_pleats = (
            0.095 * np.cos(u * (2.0 * math.pi * 6.0) + 0.35 * np.sin(v * (2.0 * math.pi * 2.0)))
            + 0.055 * np.sin(u * (2.0 * math.pi * 11.0) - v * (2.0 * math.pi * 3.0))
            + 0.040 * np.sin(v * (2.0 * math.pi * 9.0) + u * (2.0 * math.pi * 4.0))
        )
        shade = shade * (1.0 + vert_pleats)

    rgb = np.empty((size, size, 3), dtype=np.float32)
    rgb[..., 0] = base_rgb[0] * shade
    rgb[..., 1] = base_rgb[1] * shade
    rgb[..., 2] = base_rgb[2] * shade

    if wrap_stripes:
        # Horizontal bandage-wrap overlapping cloth strip shading & seam creases
        band_phase = v * (2.0 * math.pi * 12.0) + 0.10 * np.sin(u * (2.0 * math.pi * 3.0))
        seam_crease = np.exp(-((np.sin(0.5 * band_phase)) ** 2) / 0.018)
        crown_light = 1.0 + 0.045 * np.sin(band_phase) - 0.165 * seam_crease
        rgb *= crown_light[..., None]

        if accent_rgb is not None:
            stripe_mask = (np.abs(np.cos(0.5 * band_phase)) > 0.965).astype(np.float32) * 0.42
            for ch in range(3):
                rgb[..., ch] = rgb[..., ch] * (1.0 - stripe_mask) + (accent_rgb[ch] * shade) * stripe_mask

    if trim_band and accent_rgb is not None:
        # Subtle woven border accent bands near bottom/top edges
        lower_band = ((v > 0.022) & (v < 0.062)).astype(np.float32)
        upper_band = ((v > 0.938) & (v < 0.978)).astype(np.float32)
        motif = 0.5 + 0.5 * np.sign(np.sin(u * (2.0 * math.pi * 36.0)) * np.sin(v * (2.0 * math.pi * 36.0)))
        trim_mask = np.clip((lower_band + upper_band) * (0.45 + 0.35 * motif), 0.0, 0.80)
        for ch in range(3):
            rgb[..., ch] = rgb[..., ch] * (1.0 - trim_mask) + (accent_rgb[ch] * shade) * trim_mask

    np.clip(rgb, 0.0, 1.0, out=rgb)

    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[..., :3] = rgb

    img.pixels.foreach_set(rgba.ravel())
    img.update()
    img.pack()
    return img


def _make_woven_normal_image(
    name: str,
    size: int = 512,
    wrap_stripes: bool = False,
) -> bpy.types.Image:
    """Generate a genuine Non-Color tangent-space normal map (0.5+dx, 0.5+dy, ~1.0) for glTF 2.0."""
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)

    img = bpy.data.images.new(name, width=size, height=size, alpha=False)
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass

    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]

    # Fine warp/weft linen height field derivatives
    du_weave = 0.085 * np.cos(u * 260.0) * np.sin(v * 260.0) + 0.030 * np.cos(u * 130.0 + v * 40.0)
    dv_weave = 0.085 * np.sin(u * 260.0) * np.cos(v * 260.0) + 0.030 * np.cos(v * 130.0 - u * 40.0)

    if wrap_stripes:
        band_phase = v * (2.0 * math.pi * 12.0) + 0.10 * np.sin(u * (2.0 * math.pi * 3.0))
        dv_weave = dv_weave + 0.110 * np.cos(band_phase)

    nx = -du_weave
    ny = -dv_weave
    nz = np.ones_like(nx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgba = np.ones((size, size, 4), dtype=np.float32)
    rgba[..., 0] = np.clip(0.5 + 0.5 * nx, 0.0, 1.0)
    rgba[..., 1] = np.clip(0.5 + 0.5 * ny, 0.0, 1.0)
    rgba[..., 2] = np.clip(0.5 + 0.5 * nz, 0.5, 1.0)

    img.pixels.foreach_set(rgba.ravel())
    img.update()
    img.pack()
    return img


def _make_cloth_material(
    mat_name: str,
    img: bpy.types.Image,
    roughness: float = 0.84,
    normal_img: Optional[bpy.types.Image] = None,
    normal_strength: float = 0.30,
) -> bpy.types.Material:
    """Create a 100% glTF-2.0-compliant Principled-BSDF cloth material (no Bump or Sheen extensions)."""
    old = bpy.data.materials.get(mat_name)
    if old is not None:
        bpy.data.materials.remove(old)

    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    mat.use_backface_culling = False

    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (360, 0)

    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (40, 0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0

    tex = nt.nodes.new(type="ShaderNodeTexImage")
    tex.location = (-420, 40)
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if normal_img is not None and normal_strength > 0.0:
        norm_tex = nt.nodes.new(type="ShaderNodeTexImage")
        norm_tex.location = (-440, -240)
        norm_tex.image = normal_img
        norm_map = nt.nodes.new(type="ShaderNodeNormalMap")
        norm_map.location = (-160, -220)
        norm_map.space = "TANGENT"
        norm_map.inputs["Strength"].default_value = normal_strength
        nt.links.new(norm_tex.outputs["Color"], norm_map.inputs["Color"])
        nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# 2. Razor-Straight Planar Tailoring Helper & Vertex Group Classification
# ---------------------------------------------------------------------------

def _bisect_clean(
    bm: bmesh.types.BMesh,
    mw: Matrix,
    plane_co_world: Vector,
    plane_no_world: Vector,
    clear_inner: bool = False,
    clear_outer: bool = False,
    geom_filter_fn: Optional[Callable[[bmesh.types.BMFace], bool]] = None,
) -> None:
    """Slice ``bm`` along a world-space plane with automatic skin-weight interpolation."""
    inv = mw.inverted_safe()
    co_loc = inv @ plane_co_world
    no_raw = mw.to_3x3().transposed() @ plane_no_world
    if no_raw.length <= 1e-8:
        return
    no_loc = no_raw.normalized()

    if geom_filter_fn is None:
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
    else:
        fs = [f for f in bm.faces if geom_filter_fn(f)]
        if not fs:
            return
        es = list({e for f in fs for e in f.edges})
        vs = list({v for f in fs for v in f.verts})
        geom = vs + es + fs

    if geom:
        bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            dist=1e-5,
            plane_co=co_loc,
            plane_no=no_loc,
            clear_inner=clear_inner,
            clear_outer=clear_outer,
        )


def _cleanup_loose_bmesh(bm: bmesh.types.BMesh) -> None:
    """Remove any unused edges and isolated vertices left after planar cuts."""
    loose_edges = [e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
    loose_verts = [v for v in bm.verts if not v.link_faces]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")


_ARM_HAND_FOOT_HEAD_PREFIXES: Tuple[str, ...] = (
    "upperarm_",
    "lowerarm_",
    "hand_",
    "index_",
    "middle_",
    "ring_",
    "pinky_",
    "thumb_",
    "foot_",
    "ball_",
)

_DISTAL_ARM_FOOT_HEAD_PREFIXES: Tuple[str, ...] = (
    "lowerarm_",
    "hand_",
    "index_",
    "middle_",
    "ring_",
    "pinky_",
    "thumb_",
    "foot_",
    "ball_",
)


def _classify_basemesh_vertices(
    basemesh: bpy.types.Object,
) -> Tuple[Set[int], Set[int], Set[int], Set[int], Set[int]]:
    """Precompute vertex index sets on ``basemesh`` from skin weights.

    Returns:
      - ``arm_hand_verts``: vertices with dominant or >0.15 weight in any
        upperarm, lowerarm, hand, finger, foot, ball, or head group (used for
        pants, waist sash, and inner-body culling).
      - ``tunic_exclude_verts``: excludes ONLY lowerarm, hand, fingers, foot,
        ball, head (>0.12 or dominant), or pure lateral upperarm (>0.62) so
        clavicle & medial upperarm shoulder-cap quads remain intact for wide
        martial-arts gi shoulders!
      - ``shin_exclude_verts``: excludes foot/ball (dominant or >0.48) and
        upper-limb/head (>0.10).
      - ``forearm_l_verts``: vertices belonging to ``lowerarm_l`` zone (with
        padded wrist margin so ``bisect_plane`` slices cleanly at ``t=0.95``).
      - ``forearm_r_verts``: vertices belonging to ``lowerarm_r`` zone.
    """
    vg_names = {vg.index: vg.name.lower() for vg in basemesh.vertex_groups}

    arm_hand_gids: Set[int] = set()
    distal_tunic_gids: Set[int] = set()
    upperarm_gids: Set[int] = set()
    foot_ball_gids: Set[int] = set()
    upper_limb_head_gids: Set[int] = set()
    finger_gids: Set[int] = set()
    hand_gids: Set[int] = set()
    lowerarm_l_gids: Set[int] = set()
    lowerarm_r_gids: Set[int] = set()

    for gid, gname in vg_names.items():
        if gname == "head" or gname.startswith("head_") or gname.startswith(_ARM_HAND_FOOT_HEAD_PREFIXES):
            arm_hand_gids.add(gid)
        if gname == "head" or gname.startswith("head_") or gname.startswith(_DISTAL_ARM_FOOT_HEAD_PREFIXES):
            distal_tunic_gids.add(gid)
        if gname.startswith("upperarm_"):
            upperarm_gids.add(gid)
        if gname.startswith(("foot_", "ball_")):
            foot_ball_gids.add(gid)
        if gname == "head" or gname.startswith((
            "head_", "upperarm_", "lowerarm_", "hand_",
            "index_", "middle_", "ring_", "pinky_", "thumb_",
        )):
            upper_limb_head_gids.add(gid)
        if gname.startswith(("index_", "middle_", "ring_", "pinky_", "thumb_")):
            finger_gids.add(gid)
        if gname.startswith("hand_"):
            hand_gids.add(gid)
        if gname == "lowerarm_l" or (gname.startswith("lowerarm_twist") and gname.endswith("_l")):
            lowerarm_l_gids.add(gid)
        if gname == "lowerarm_r" or (gname.startswith("lowerarm_twist") and gname.endswith("_r")):
            lowerarm_r_gids.add(gid)

    arm_hand_verts: Set[int] = set()
    tunic_exclude_verts: Set[int] = set()
    shin_exclude_verts: Set[int] = set()
    forearm_l_verts: Set[int] = set()
    forearm_r_verts: Set[int] = set()

    for v in basemesh.data.vertices:
        dom_gid = -1
        dom_w = 0.0
        arm_hand_sum = 0.0
        distal_tunic_sum = 0.0
        upperarm_sum = 0.0
        foot_sum = 0.0
        upper_limb_sum = 0.0
        finger_sum = 0.0
        hand_sum = 0.0
        la_l_w = 0.0
        la_r_w = 0.0

        for g in v.groups:
            w = g.weight
            if w <= 1e-5:
                continue
            gid = g.group
            if w > dom_w:
                dom_w = w
                dom_gid = gid
            if gid in arm_hand_gids:
                arm_hand_sum += w
                if w > 0.15:
                    arm_hand_verts.add(v.index)
            if gid in distal_tunic_gids:
                distal_tunic_sum += w
            if gid in upperarm_gids:
                upperarm_sum += w
            if gid in foot_ball_gids:
                foot_sum += w
            if gid in upper_limb_head_gids:
                upper_limb_sum += w
            if gid in finger_gids:
                finger_sum += w
            if gid in hand_gids:
                hand_sum += w
            if gid in lowerarm_l_gids:
                la_l_w += w
            if gid in lowerarm_r_gids:
                la_r_w += w

        if dom_gid in arm_hand_gids or arm_hand_sum > 0.15:
            arm_hand_verts.add(v.index)

        if dom_gid in distal_tunic_gids or distal_tunic_sum > 0.12:
            tunic_exclude_verts.add(v.index)

        if foot_sum > 0.52 or upper_limb_sum > 0.10:
            shin_exclude_verts.add(v.index)

        # Generous wrist/elbow padding for forearm wraps; bisect_plane trims exact 0.45..0.95
        if la_l_w >= 0.16 and finger_sum < 0.03 and hand_sum < 0.72:
            forearm_l_verts.add(v.index)
        if la_r_w >= 0.16 and finger_sum < 0.03 and hand_sum < 0.72:
            forearm_r_verts.add(v.index)

    return (
        arm_hand_verts,
        tunic_exclude_verts,
        shin_exclude_verts,
        forearm_l_verts,
        forearm_r_verts,
    )


# ---------------------------------------------------------------------------
# 3. Shell Extraction Helper
# ---------------------------------------------------------------------------

def _extract_garment_shell(
    basemesh: bpy.types.Object,
    name: str,
    keep_poly_fn: Callable[[bmesh.types.BMFace, Matrix], bool],
    sculpt_vert_fn: Callable[[bmesh.types.BMesh, Matrix], None],
    thickness: float,
    mat: Union[bpy.types.Material, Sequence[bpy.types.Material]],
    rig: Optional[bpy.types.Object] = None,
    tailor_bm_fn: Optional[Callable[[bmesh.types.BMesh, Matrix], None]] = None,
) -> bpy.types.Object:
    """Copy ``basemesh``, coarse-filter, planar-bisect, sculpt, solidify, and assign materials."""
    old_obj = bpy.data.objects.get(name)
    if old_obj is not None:
        old_mesh = old_obj.data
        bpy.data.objects.remove(old_obj, do_unlink=True)
        if old_mesh is not None and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)

    obj = basemesh.copy()
    obj.data = basemesh.data.copy()
    obj.name = name
    obj.data.name = f"{name}Mesh"
    bpy.context.scene.collection.objects.link(obj)
    obj.hide_set(False)
    obj.hide_viewport = False
    obj.hide_render = False

    if obj.data.shape_keys is not None:
        obj.shape_key_clear()

    # Populate material slots BEFORE bm.to_mesh so material_index=1 is never wiped by clear()!
    obj.data.materials.clear()
    if isinstance(mat, bpy.types.Material):
        obj.data.materials.append(mat)
    else:
        for m_item in mat:
            obj.data.materials.append(m_item)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    # Ensure deform (skin weight) layer is active so bisect_plane interpolates weights
    bm.verts.layers.deform.verify()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    mw = obj.matrix_world.copy()

    faces_to_del = [f for f in bm.faces if not keep_poly_fn(f, mw)]
    if faces_to_del:
        bmesh.ops.delete(bm, geom=faces_to_del, context="FACES")
    _cleanup_loose_bmesh(bm)

    if tailor_bm_fn is not None:
        tailor_bm_fn(bm, mw)
        if bm.edges:
            bmesh.ops.dissolve_degenerate(bm, dist=0.0007, edges=list(bm.edges))
        _cleanup_loose_bmesh(bm)

    # Preserve outward winding from HeroBody, merge <2.5mm micro-edges, triangulate & unify normals
    bm.normal_update()
    sculpt_vert_fn(bm, mw)
    if bm.verts:
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.0025)
    _cleanup_loose_bmesh(bm)
    if bm.faces:
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        # Ensure open cylindrical shells always face radially outward per island
        unvisited = set(bm.faces)
        while unvisited:
            seed = next(iter(unvisited))
            unvisited.remove(seed)
            comp = [seed]
            stack = [seed]
            while stack:
                cur = stack.pop()
                for e in cur.edges:
                    for nb in e.link_faces:
                        if nb in unvisited:
                            unvisited.remove(nb)
                            comp.append(nb)
                            stack.append(nb)
            c_verts = list({v for f in comp for v in f.verts})
            if c_verts:
                centroid = sum((v.co for v in c_verts), Vector((0.0, 0.0, 0.0))) / len(c_verts)
                radial_dot = sum(
                    (
                        Vector((f.calc_center_median().x - centroid.x, f.calc_center_median().y - centroid.y, 0.0)).dot(
                            Vector((f.normal.x, f.normal.y, 0.0))
                        )
                    )
                    * f.calc_area()
                    for f in comp
                )
                if radial_dot < 0.0:
                    bmesh.ops.reverse_faces(bm, faces=comp)
    bm.normal_update()

    for f in bm.faces:
        f.smooth = True

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    # Ensure live Armature modifier targeting HeroRig
    target_rig = rig
    if target_rig is None:
        for m in obj.modifiers:
            if m.type == "ARMATURE" and m.object is not None:
                target_rig = m.object
                break

    for m in list(obj.modifiers):
        if m.type != "ARMATURE":
            obj.modifiers.remove(m)

    arm_mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    if arm_mod is None and target_rig is not None:
        arm_mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    if arm_mod is not None:
        if target_rig is not None:
            arm_mod.object = target_rig
        arm_mod.use_vertex_groups = True

    # Add SOLIDIFY only when thickness > 0.0 (use_even_offset=False prevents miter spikes)
    if thickness > 0.0:
        sol = obj.modifiers.new(name="GarmentSolidify", type="SOLIDIFY")
        sol.thickness = thickness
        sol.offset = 1.0
        sol.use_rim = True
        sol.use_even_offset = False

        try:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            while obj.modifiers.find(sol.name) > 0:
                bpy.ops.object.modifier_move_up(modifier=sol.name)
            bpy.ops.object.modifier_apply(modifier=sol.name)
        except Exception as exc:
            print(f"[YogiOutfit] Warning: kept live Solidify on {name} ({exc})")

    for poly in obj.data.polygons:
        poly.use_smooth = True

    return obj


def _assign_seamless_cylindrical_uvs(
    bm: bmesh.types.BMesh,
    mw: Matrix,
    uv_fn: Callable[[Vector], Tuple[float, float]],
) -> None:
    """Write seam-free procedural cloth UVs onto the active UV layer."""
    uv_layer = bm.loops.layers.uv.active
    if uv_layer is None:
        uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            wp = mw @ loop.vert.co
            u, v = uv_fn(wp)
            loop[uv_layer].uv = (u, v)


# ---------------------------------------------------------------------------
# 4. Main Outfit Builder & Strictly-Covered Inner Body Culling
# ---------------------------------------------------------------------------

def build_yogi_warrior_outfit(
    basemesh: bpy.types.Object,
    rig: bpy.types.Object,
) -> List[bpy.types.Object]:
    """Build the 5-piece Sri Lankan Dhyana Yogi & Angampora Warrior outfit."""
    if bpy.context.active_object is not None and bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    # Measure rest-pose anatomical landmarks from rig.pose.bones
    orig_pose_pos = rig.data.pose_position
    if orig_pose_pos != "REST":
        rig.data.pose_position = "REST"
        bpy.context.view_layer.update()

    mw = rig.matrix_world
    pbs = rig.pose.bones

    z_ankle = 0.5 * ((mw @ pbs["foot_l"].head).z + (mw @ pbs["foot_r"].head).z)
    z_knee = 0.5 * ((mw @ pbs["calf_l"].head).z + (mw @ pbs["calf_r"].head).z)
    z_pelvis = (mw @ pbs["pelvis"].head).z
    z_waist = (mw @ pbs["spine_01"].head).z
    z_chest = (mw @ pbs["spine_03"].head).z
    z_neck = (mw @ pbs["neck_01"].head).z
    z_sh = 0.5 * ((mw @ pbs["upperarm_l"].head).z + (mw @ pbs["upperarm_r"].head).z)
    x_sh = 0.5 * (
        abs((mw @ pbs["upperarm_l"].head).x)
        + abs((mw @ pbs["upperarm_r"].head).x)
    )
    arm_cut_x = x_sh * 0.90

    el_l = (mw @ pbs["lowerarm_l"].head).copy()
    wr_l = (mw @ pbs["lowerarm_l"].tail).copy()
    el_r = (mw @ pbs["lowerarm_r"].head).copy()
    wr_r = (mw @ pbs["lowerarm_r"].tail).copy()

    if orig_pose_pos != "REST":
        rig.data.pose_position = orig_pose_pos
        bpy.context.view_layer.update()

    (
        arm_hand_verts,
        tunic_exclude_verts,
        shin_exclude_verts,
        forearm_l_verts,
        forearm_r_verts,
    ) = _classify_basemesh_vertices(basemesh)

    # Procedural 1024x1024 woven cloth diffuse + 512x512 Non-Color tangent-space normal maps
    linen_norm_img = _make_woven_normal_image("YogiLinenNormal_Tex", size=512, wrap_stripes=False)
    wrap_norm_img = _make_woven_normal_image("YogiWrapNormal_Tex", size=512, wrap_stripes=True)

    pants_img = _make_woven_cloth_image(
        "YogiMartialPantsCloth_Tex",
        base_rgb=(0.14, 0.15, 0.18),
        weave_strength=1.45,
        drape_folds=True,
    )
    pants_mat = _make_cloth_material(
        "YogiMartialPants_Mat",
        pants_img,
        roughness=0.84,
        normal_img=linen_norm_img,
        normal_strength=0.32,
    )

    hemp_img = _make_woven_cloth_image(
        "YogiHempWrapCloth_Tex",
        base_rgb=(0.76, 0.71, 0.62),
        accent_rgb=(0.60, 0.54, 0.45),
        wrap_stripes=True,
        weave_strength=1.15,
    )
    shin_wraps_mat = _make_cloth_material(
        "YogiShinWraps_Mat",
        hemp_img,
        roughness=0.86,
        normal_img=wrap_norm_img,
        normal_strength=0.30,
    )
    forearm_wraps_mat = _make_cloth_material(
        "MartialForearmWraps_Mat",
        hemp_img,
        roughness=0.86,
        normal_img=wrap_norm_img,
        normal_strength=0.30,
    )

    tunic_img = _make_woven_cloth_image(
        "YogiMartialTunicCloth_Tex",
        base_rgb=(0.54, 0.20, 0.10),
        accent_rgb=(0.76, 0.50, 0.15),
        weave_strength=1.20,
    )
    tunic_mat = _make_cloth_material(
        "YogiMartialTunic_Mat",
        tunic_img,
        roughness=0.84,
        normal_img=linen_norm_img,
        normal_strength=0.28,
    )

    gold_trim_img = _make_woven_cloth_image(
        "YogiGoldLapelTrim_Tex",
        base_rgb=(0.78, 0.54, 0.17),
        accent_rgb=(0.58, 0.34, 0.09),
        weave_strength=1.25,
    )
    gold_trim_mat = _make_cloth_material(
        "YogiGoldLapelTrim_Mat",
        gold_trim_img,
        roughness=0.68,
        normal_img=linen_norm_img,
        normal_strength=0.26,
    )

    sash_img = _make_woven_cloth_image(
        "YogiWaistSashCloth_Tex",
        base_rgb=(0.76, 0.52, 0.16),
        accent_rgb=(0.48, 0.11, 0.08),
        trim_band=True,
        wrap_stripes=True,
        weave_strength=1.20,
    )
    sash_mat = _make_cloth_material(
        "YogiWaistSash_Mat",
        sash_img,
        roughness=0.68,
        normal_img=wrap_norm_img,
        normal_strength=0.28,
    )

    # -----------------------------------------------------------------------
    # Piece A — YogiMartialPants (Laser-Straight Hems + Crotch Saddle Fix)
    # -----------------------------------------------------------------------
    pants_z_lo = z_ankle + 0.155
    pants_z_hi = z_waist + 0.018

    def _keep_pants(f: bmesh.types.BMFace, m_world: Matrix) -> bool:
        for v in f.verts:
            if v.index in arm_hand_verts:
                return False
        c = m_world @ f.calc_center_median()
        # Keep generous vertical padding so bisect_plane slices intact quad rings
        if not ((pants_z_lo - 0.055) <= c.z <= (pants_z_hi + 0.055)):
            return False
        if abs(c.x) >= x_sh * 1.12:
            return False
        if c.z > (z_pelvis - 0.12) and abs(c.x) >= x_sh * 1.05:
            return False
        return True

    def _tailor_pants(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, pants_z_hi)),
            Vector((0.0, 0.0, 1.0)),
            clear_outer=True,
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, pants_z_lo)),
            Vector((0.0, 0.0, 1.0)),
            clear_inner=True,
        )

    def _sculpt_pants(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        m_inv = m_world.inverted_safe()
        n_mat = m_world.to_3x3().inverted_safe().transposed()
        span = max(0.05, pants_z_hi - pants_z_lo)
        crotch_z_line = z_pelvis - 0.15

        for v in bm.verts:
            wp = m_world @ v.co
            wn = n_mat @ v.normal
            if wn.length > 1e-4:
                wn.normalize()
            else:
                wn = Vector((0.0, -1.0, 0.0))

            t = max(0.0, min(1.0, (wp.z - pants_z_lo) / span))
            raw_bell = math.sin(math.pi * t)

            # Crotch saddle damping so zero grey crotch tab hangs below pelvis in Meditate
            if wp.z > crotch_z_line:
                crotch_damp = min(1.0, max(0.0, (abs(wp.x) - 0.025) / 0.055))
                bell = raw_bell * (0.2 + 0.8 * crotch_damp)
                z_sag = 0.0
            else:
                crotch_damp = 1.0
                bell = raw_bell
                sag_fade = min(1.0, (crotch_z_line - wp.z) / 0.05)
                z_sag = -0.004 * bell * sag_fade

            cx = (0.10 if wp.x >= 0.0 else -0.10) * (1.0 - 0.4 * t)
            theta = math.atan2(wp.y, wp.x - cx)

            # Snug ankle tuck in bottom 3.5 cm so YogiShinWraps (+7.8mm) sits 100% outside
            cuff_tuck = min(1.0, max(0.0, (wp.z - pants_z_lo) / 0.035))
            eff_bell = bell * cuff_tuck

            # Multi-frequency 3D martial fabric folds
            pleat = (
                0.0028 * eff_bell * math.cos(8.0 * theta)
                + 0.0014 * eff_bell * math.sin(wp.z * 55.0 + 3.0 * theta)
            )
            base_clear = (0.0032 + 0.0016 * cuff_tuck) * (0.45 + 0.55 * crotch_damp)
            out = base_clear + 0.0165 * eff_bell + pleat

            # Prevent downward perineum/crotch-saddle normals (wn.z ~ -1) from pushing down
            horiz_xy = math.hypot(wn.x, wn.y)
            if wp.z > crotch_z_line:
                z_n = max(0.0, wn.z * 0.18)
            else:
                z_n = max(-0.15 * horiz_xy, wn.z * 0.22)

            horiz_raw = Vector((wn.x, wn.y, z_n))
            if horiz_raw.length > 1e-3:
                horiz_n = horiz_raw.normalized()
            else:
                # Pure downward saddle apex: expand gently fore/aft instead of -Z
                horiz_n = Vector((0.0, -1.0 if wp.y <= 0.0 else 1.0, 0.0))
                out = min(out, 0.0028)

            orig_x = wp.x
            new_wp = wp + horiz_n * out + Vector((0.0, 0.0, z_sag))

            # Tuck central pelvic crotch saddle seam behind tunic skirt in Meditate
            if abs(orig_x) < 0.060 and (z_pelvis - 0.16) < wp.z < (z_pelvis + 0.02):
                x_factor = 1.0 - (abs(orig_x) / 0.060)
                z_lo_fade = min(1.0, max(0.0, (wp.z - (z_pelvis - 0.16)) / 0.022))
                z_hi_fade = min(1.0, max(0.0, ((z_pelvis + 0.02) - wp.z) / 0.020))
                new_wp.z += 0.026 * x_factor * min(z_lo_fade, z_hi_fade)

            # Prevent left/right inner thigh pleats from crossing midline x = 0
            if wp.z < (z_pelvis - 0.015):
                if orig_x > 0.0025 and new_wp.x < 0.0020:
                    new_wp.x = 0.0020
                elif orig_x < -0.0025 and new_wp.x > -0.0020:
                    new_wp.x = -0.0020
            v.co = m_inv @ new_wp

        def _pants_uv(wp: Vector) -> Tuple[float, float]:
            t = max(0.0, min(1.0, (wp.z - pants_z_lo) / span))
            cx = (0.10 if wp.x >= 0.0 else -0.10) * (1.0 - 0.4 * t)
            u = (abs(math.atan2(wp.y, wp.x - cx)) / math.pi) * 1.5
            v_coord = t * 2.2
            return (u, v_coord)

        _assign_seamless_cylindrical_uvs(bm, m_world, _pants_uv)

    pants_obj = _extract_garment_shell(
        basemesh,
        "YogiMartialPants",
        _keep_pants,
        _sculpt_pants,
        thickness=0.0,
        mat=pants_mat,
        rig=rig,
        tailor_bm_fn=_tailor_pants,
    )

    # -----------------------------------------------------------------------
    # Piece B — YogiShinWraps (Laser-Straight Cuffs at +0.038 .. +0.178)
    # -----------------------------------------------------------------------
    shin_z_lo = z_ankle + 0.038
    shin_z_hi = z_ankle + 0.178

    def _keep_shin_wraps(f: bmesh.types.BMFace, m_world: Matrix) -> bool:
        for v in f.verts:
            if v.index in shin_exclude_verts:
                return False
        c = m_world @ f.calc_center_median()
        return (shin_z_lo - 0.035) <= c.z <= (shin_z_hi + 0.045)

    def _tailor_shin_wraps(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, shin_z_lo)),
            Vector((0.0, 0.0, 1.0)),
            clear_inner=True,
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, shin_z_hi)),
            Vector((0.0, 0.0, 1.0)),
            clear_outer=True,
        )

    def _sculpt_shin_wraps(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        m_inv = m_world.inverted_safe()
        n_mat = m_world.to_3x3().inverted_safe().transposed()
        span = max(0.02, shin_z_hi - shin_z_lo)

        for v in bm.verts:
            wp = m_world @ v.co
            wn = n_mat @ v.normal
            if wn.length > 1e-4:
                wn.normalize()
            else:
                wn = Vector((0.0, -1.0, 0.0))
            ridge = 0.0009 * math.sin((wp.z - z_ankle) * 240.0)
            new_wp = wp + wn * (0.0078 + ridge)
            v.co = m_inv @ new_wp

        def _shin_uv(wp: Vector) -> Tuple[float, float]:
            cx = 0.09 if wp.x >= 0.0 else -0.09
            u = abs(math.atan2(wp.y, wp.x - cx)) / math.pi
            v_coord = max(0.0, min(1.0, (wp.z - shin_z_lo) / span))
            return (u, v_coord)

        _assign_seamless_cylindrical_uvs(bm, m_world, _shin_uv)

    shin_wraps_obj = _extract_garment_shell(
        basemesh,
        "YogiShinWraps",
        _keep_shin_wraps,
        _sculpt_shin_wraps,
        thickness=0.0020,
        mat=shin_wraps_mat,
        rig=rig,
        tailor_bm_fn=_tailor_shin_wraps,
    )

    # -----------------------------------------------------------------------
    # Piece C — YogiMartialTunic (Wide Shoulders + Bisected V-Neck + Gold Lapel)
    # -----------------------------------------------------------------------
    tunic_z_lo = z_pelvis - 0.055
    tunic_z_hi = z_neck - 0.004
    v_bot_z = z_chest - 0.015
    k_v = 0.068 / max(0.05, (z_neck - v_bot_z))
    lapel_w = 0.024
    hem_trim_z = z_pelvis - 0.031
    armpit_bot_z = min(z_chest - 0.055, z_sh - 0.095)

    def _keep_tunic(f: bmesh.types.BMFace, m_world: Matrix) -> bool:
        # Keep 100% of upperarm + shoulder quads intact so bisect_plane cuts zero-sawtooth armholes!
        for v in f.verts:
            if v.index in tunic_exclude_verts:
                return False
        c = m_world @ f.calc_center_median()
        if not ((tunic_z_lo - 0.055) <= c.z <= (tunic_z_hi + 0.045)):
            return False
        return True

    def _tailor_tunic(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        # 1. Bottom skirt hem & top collar opening (plus slight planar back-neck scoop)
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, tunic_z_lo)),
            Vector((0.0, 0.0, 1.0)),
            clear_inner=True,
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, tunic_z_hi)),
            Vector((0.0, 0.0, 1.0)),
            clear_outer=True,
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.04, z_neck - 0.016)),
            Vector((0.0, 0.22, 0.975)).normalized(),
            clear_outer=True,
            geom_filter_fn=lambda f: (m_world @ f.calc_center_median()).y > 0.01,
        )

        # 2. Laser-Smooth Sleeveless Martial-Arts Gi Armholes (zero sawtooth teeth!)
        arm_co_l = Vector((x_sh * 0.89, 0.0, z_chest + 0.03))
        arm_no_l = Vector((0.96, 0.0, -0.28)).normalized()
        arm_co_r = Vector((-x_sh * 0.89, 0.0, z_chest + 0.03))
        arm_no_r = Vector((-0.96, 0.0, -0.28)).normalized()
        under_co = Vector((0.0, 0.0, armpit_bot_z))
        under_no = Vector((0.0, 0.0, 1.0))

        # Bisect along both angled armhole planes and under-armpit gusset plane
        _bisect_clean(bm, m_world, arm_co_l, arm_no_l, clear_inner=False, clear_outer=False)
        _bisect_clean(bm, m_world, arm_co_r, arm_no_r, clear_inner=False, clear_outer=False)
        _bisect_clean(
            bm, m_world, under_co, under_no,
            clear_inner=False, clear_outer=False,
            geom_filter_fn=lambda f: abs((m_world @ f.calc_center_median()).x) > (x_sh * 0.70),
        )

        # Remove faces outside the bisected armhole planes above armpit_bot_z
        arm_open_faces = []
        for f in bm.faces:
            c = m_world @ f.calc_center_median()
            if c.z > (armpit_bot_z + 0.00015):
                if (c - arm_co_l).dot(arm_no_l) > 0.00015 or (c - arm_co_r).dot(arm_no_r) > 0.00015:
                    arm_open_faces.append(f)
            elif abs(c.x) > (x_sh * 0.90):
                # Sever detached hanging bicep tube below armpit well outside the ribcage
                arm_open_faces.append(f)
        if arm_open_faces:
            bmesh.ops.delete(bm, geom=arm_open_faces, context="FACES")

        # Keep ONLY the main connected torso island (drops any severed arm remnants cleanly)
        bm.faces.ensure_lookup_table()
        if bm.faces:
            unvisited = set(bm.faces)
            islands: List[List[bmesh.types.BMFace]] = []
            while unvisited:
                seed = next(iter(unvisited))
                unvisited.remove(seed)
                comp = [seed]
                stack = [seed]
                while stack:
                    cur = stack.pop()
                    for e in cur.edges:
                        for nb in e.link_faces:
                            if nb in unvisited:
                                unvisited.remove(nb)
                                comp.append(nb)
                                stack.append(nb)
                islands.append(comp)
            if len(islands) > 1:
                islands.sort(key=len, reverse=True)
                stray_faces = [f for comp in islands[1:] for f in comp]
                if stray_faces:
                    bmesh.ops.delete(bm, geom=stray_faces, context="FACES")

        # 3. Laser-Straight Front V-Neck Collar Planes (inner opening + outer 2.4cm gold lapel seam)
        def _front_v_zone(f: bmesh.types.BMFace) -> bool:
            c = m_world @ f.calc_center_median()
            return c.y < -0.01 and max((m_world @ v.co).z for v in f.verts) > (v_bot_z - 0.025)

        v_no_l = Vector((1.0, 0.0, -k_v)).normalized()
        v_no_r = Vector((-1.0, 0.0, -k_v)).normalized()

        # Inner V-neck cut lines
        _bisect_clean(
            bm, m_world,
            Vector((0.0, -0.08, v_bot_z)),
            v_no_l,
            clear_inner=False,
            clear_outer=False,
            geom_filter_fn=_front_v_zone,
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, -0.08, v_bot_z)),
            v_no_r,
            clear_inner=False,
            clear_outer=False,
            geom_filter_fn=_front_v_zone,
        )

        # Delete ONLY front faces strictly inside the bisected V-neck wedge
        v_open_faces = []
        for f in bm.faces:
            c = m_world @ f.calc_center_median()
            if (
                c.y < -0.020
                and c.z > (v_bot_z + 0.0002)
                and abs(c.x) < (k_v * (c.z - v_bot_z) - 0.00015)
            ):
                v_open_faces.append(f)
        if v_open_faces:
            bmesh.ops.delete(bm, geom=v_open_faces, context="FACES")

        # Outer 2.4 cm gold lapel seam lines + bottom gold skirt border seam line
        _bisect_clean(
            bm, m_world,
            Vector((lapel_w, -0.08, v_bot_z)),
            v_no_l,
            clear_inner=False,
            clear_outer=False,
            geom_filter_fn=_front_v_zone,
        )
        _bisect_clean(
            bm, m_world,
            Vector((-lapel_w, -0.08, v_bot_z)),
            v_no_r,
            clear_inner=False,
            clear_outer=False,
            geom_filter_fn=_front_v_zone,
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, -0.08, v_bot_z - 0.016)),
            Vector((0.0, 0.0, 1.0)),
            clear_inner=False,
            clear_outer=False,
            geom_filter_fn=lambda f: (
                (m_world @ f.calc_center_median()).y < -0.01
                and abs((m_world @ f.calc_center_median()).x) < (lapel_w + 0.02)
            ),
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, hem_trim_z)),
            Vector((0.0, 0.0, 1.0)),
            clear_inner=False,
            clear_outer=False,
        )
        # Dissolve tiny bisect sliver triangles along the lapel/hem seams before Solidify
        if bm.edges:
            bmesh.ops.dissolve_degenerate(bm, dist=0.0007, edges=list(bm.edges))

    def _sculpt_tunic(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        m_inv = m_world.inverted_safe()
        n_mat = m_world.to_3x3().inverted_safe().transposed()
        span = max(0.05, tunic_z_hi - tunic_z_lo)
        z_cinch = z_waist - 0.015
        z_flare_start = z_waist - 0.025

        # Assign material slot 1 (gold_trim_mat) to V-neck lapel border & bottom skirt border
        lapel_verts: Set[bmesh.types.BMVert] = set()
        for f in bm.faces:
            c = m_world @ f.calc_center_median()
            is_lapel = (
                c.y < -0.02
                and c.z > (v_bot_z - 0.0158)
                and abs(c.x) < (k_v * max(0.0, c.z - v_bot_z) + lapel_w - 0.00015)
            )
            is_hem_border = c.z < (hem_trim_z - 0.00015)
            if is_lapel or is_hem_border:
                f.material_index = 1
                if is_lapel:
                    for v in f.verts:
                        lapel_verts.add(v)
            else:
                f.material_index = 0

        for v in bm.verts:
            wp = m_world @ v.co
            wn = n_mat @ v.normal
            if wn.length > 1e-4:
                wn.normalize()
            else:
                wn = Vector((0.0, -1.0, 0.0))

            cross_fold = 0.0012 * math.sin(wp.x * 14.0 + wp.z * 18.0)

            # +10.5 mm torso/chest offset eliminates all pectoral tip poke-through!
            if wp.z >= z_cinch:
                base_out = 0.0105
            elif wp.z >= z_flare_start:
                base_out = 0.0105
            else:
                hem_t = max(0.0, min(1.0, (z_flare_start - wp.z) / max(0.04, z_flare_start - tunic_z_lo)))
                smooth_flare = hem_t * hem_t * (3.0 - 2.0 * hem_t)
                base_out = 0.0105 + 0.0110 * smooth_flare

            # Raised sewn martial-arts gi collar lapel (+1.8 mm extra along normal)
            lapel_lift = 0.0018 if v in lapel_verts else 0.0

            horiz_raw = Vector((wn.x, wn.y, wn.z * 0.35))
            disp_n = horiz_raw.normalized() if horiz_raw.length > 1e-4 else wn
            new_wp = wp + disp_n * (base_out + cross_fold) + wn * lapel_lift
            v.co = m_inv @ new_wp

        def _tunic_uv(wp: Vector) -> Tuple[float, float]:
            u = (abs(math.atan2(wp.y, wp.x)) / math.pi) * 1.4
            v_coord = max(0.0, min(1.0, (wp.z - tunic_z_lo) / span))
            return (u, v_coord)

        _assign_seamless_cylindrical_uvs(bm, m_world, _tunic_uv)

    tunic_obj = _extract_garment_shell(
        basemesh,
        "YogiMartialTunic",
        _keep_tunic,
        _sculpt_tunic,
        thickness=0.0,
        mat=[tunic_mat, gold_trim_mat],
        rig=rig,
        tailor_bm_fn=_tailor_tunic,
    )

    # Fallback check: only re-assign if Solidify did not preserve slot-1 faces
    if not any(p.material_index == 1 for p in tunic_obj.data.polygons):
        mw_tunic = tunic_obj.matrix_world.copy()
        for poly in tunic_obj.data.polygons:
            pc = mw_tunic @ poly.center
            is_lapel_poly = (
                pc.y < -0.02
                and pc.z > (v_bot_z - 0.016)
                and abs(pc.x) < (k_v * max(0.0, pc.z - v_bot_z) + lapel_w)
            )
            is_hem_poly = pc.z < hem_trim_z
            if is_lapel_poly or is_hem_poly:
                poly.material_index = 1

    # -----------------------------------------------------------------------
    # Piece D1 — YogiWaistSash (Laser-Straight Obi Edges at -0.052 .. +0.028)
    # -----------------------------------------------------------------------
    sash_z_lo = z_waist - 0.052
    sash_z_hi = z_waist + 0.028

    def _keep_sash(f: bmesh.types.BMFace, m_world: Matrix) -> bool:
        for v in f.verts:
            if v.index in arm_hand_verts:
                return False
        c = m_world @ f.calc_center_median()
        return (
            (sash_z_lo - 0.045) <= c.z <= (sash_z_hi + 0.045)
            and abs(c.x) < (arm_cut_x + 0.02)
        )

    def _tailor_sash(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, sash_z_lo)),
            Vector((0.0, 0.0, 1.0)),
            clear_inner=True,
        )
        _bisect_clean(
            bm, m_world,
            Vector((0.0, 0.0, sash_z_hi)),
            Vector((0.0, 0.0, 1.0)),
            clear_outer=True,
        )

    def _sculpt_sash(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        m_inv = m_world.inverted_safe()
        n_mat = m_world.to_3x3().inverted_safe().transposed()
        span = max(0.02, sash_z_hi - sash_z_lo)

        for v in bm.verts:
            wp = m_world @ v.co
            wn = n_mat @ v.normal
            if wn.length > 1e-4:
                wn.normalize()
            else:
                wn = Vector((0.0, -1.0, 0.0))

            fold = 0.0013 * math.sin((wp.z - z_waist) * 220.0)
            horiz_raw = Vector((wn.x, wn.y, wn.z * 0.2))
            horiz_n = horiz_raw.normalized() if horiz_raw.length > 1e-4 else Vector((0.0, -1.0, 0.0))
            new_wp = wp + horiz_n * (0.0175 + fold)
            v.co = m_inv @ new_wp

        def _sash_uv(wp: Vector) -> Tuple[float, float]:
            u = (abs(math.atan2(wp.y, wp.x)) / math.pi) * 1.6
            v_coord = max(0.0, min(1.0, (wp.z - sash_z_lo) / span))
            return (u, v_coord)

        _assign_seamless_cylindrical_uvs(bm, m_world, _sash_uv)

    sash_obj = _extract_garment_shell(
        basemesh,
        "YogiWaistSash",
        _keep_sash,
        _sculpt_sash,
        thickness=0.0025,
        mat=sash_mat,
        rig=rig,
        tailor_bm_fn=_tailor_sash,
    )

    # -----------------------------------------------------------------------
    # Piece D2 — MartialForearmWraps (Laser-Straight Perpendicular Cuffs 0.45..0.95)
    # -----------------------------------------------------------------------
    seg_l = wr_l - el_l
    seg_l_sq = max(1e-8, seg_l.length_squared)
    ax_l = seg_l.normalized() if seg_l.length > 1e-5 else Vector((1.0, 0.0, 0.0))

    seg_r = wr_r - el_r
    seg_r_sq = max(1e-8, seg_r.length_squared)
    ax_r = seg_r.normalized() if seg_r.length > 1e-5 else Vector((-1.0, 0.0, 0.0))

    def _keep_forearm_wraps(f: bmesh.types.BMFace, m_world: Matrix) -> bool:
        is_left = all(v.index in forearm_l_verts for v in f.verts)
        is_right = all(v.index in forearm_r_verts for v in f.verts)
        if not (is_left or is_right):
            return False

        c = m_world @ f.calc_center_median()
        if is_left:
            if c.x < 0.0:
                return False
            t = (c - el_l).dot(seg_l) / seg_l_sq
        else:
            if c.x > 0.0:
                return False
            t = (c - el_r).dot(seg_r) / seg_r_sq
        # Generous axial padding so bisect_plane cuts cleanly across full rings at 0.45 and 0.95
        return 0.32 <= t <= 1.04

    def _tailor_forearm_wraps(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        _bisect_clean(
            bm, m_world,
            el_l + seg_l * 0.45,
            ax_l,
            clear_inner=True,
            geom_filter_fn=lambda f: (m_world @ f.calc_center_median()).x >= 0.0,
        )
        _bisect_clean(
            bm, m_world,
            el_l + seg_l * 0.95,
            ax_l,
            clear_outer=True,
            geom_filter_fn=lambda f: (m_world @ f.calc_center_median()).x >= 0.0,
        )
        _bisect_clean(
            bm, m_world,
            el_r + seg_r * 0.45,
            ax_r,
            clear_inner=True,
            geom_filter_fn=lambda f: (m_world @ f.calc_center_median()).x < 0.0,
        )
        _bisect_clean(
            bm, m_world,
            el_r + seg_r * 0.95,
            ax_r,
            clear_outer=True,
            geom_filter_fn=lambda f: (m_world @ f.calc_center_median()).x < 0.0,
        )

    def _sculpt_forearm_wraps(bm: bmesh.types.BMesh, m_world: Matrix) -> None:
        m_inv = m_world.inverted_safe()
        n_mat = m_world.to_3x3().inverted_safe().transposed()

        up_ref = Vector((0.0, 0.0, 1.0)) if abs(ax_l.z) < 0.9 else Vector((0.0, 1.0, 0.0))
        tan_l1 = ax_l.cross(up_ref).normalized()
        tan_l2 = ax_l.cross(tan_l1).normalized()

        up_ref_r = Vector((0.0, 0.0, 1.0)) if abs(ax_r.z) < 0.9 else Vector((0.0, 1.0, 0.0))
        tan_r1 = ax_r.cross(up_ref_r).normalized()
        tan_r2 = ax_r.cross(tan_r1).normalized()

        for v in bm.verts:
            wp = m_world @ v.co
            wn = n_mat @ v.normal
            if wn.length > 1e-4:
                wn.normalize()
            else:
                wn = Vector((0.0, -1.0, 0.0))

            t_ax = (
                (wp - el_l).dot(ax_l)
                if wp.x >= 0.0
                else (wp - el_r).dot(ax_r)
            )
            ridge = 0.0007 * math.sin(t_ax * 260.0)
            new_wp = wp + wn * (0.0028 + ridge)
            v.co = m_inv @ new_wp

        def _forearm_uv(wp: Vector) -> Tuple[float, float]:
            if wp.x >= 0.0:
                rel = wp - el_l
                t = (rel.dot(seg_l) / seg_l_sq - 0.45) / 0.50
                rad = rel - seg_l * (rel.dot(seg_l) / seg_l_sq)
                u = abs(math.atan2(rad.dot(tan_l2), rad.dot(tan_l1))) / math.pi
            else:
                rel = wp - el_r
                t = (rel.dot(seg_r) / seg_r_sq - 0.45) / 0.50
                rad = rel - seg_r * (rel.dot(seg_r) / seg_r_sq)
                u = abs(math.atan2(rad.dot(tan_r2), rad.dot(tan_r1))) / math.pi
            return (u, max(0.0, min(1.0, t)))

        _assign_seamless_cylindrical_uvs(bm, m_world, _forearm_uv)

    forearm_wraps_obj = _extract_garment_shell(
        basemesh,
        "MartialForearmWraps",
        _keep_forearm_wraps,
        _sculpt_forearm_wraps,
        thickness=0.0018,
        mat=forearm_wraps_mat,
        rig=rig,
        tailor_bm_fn=_tailor_forearm_wraps,
    )

    # -----------------------------------------------------------------------
    # 5. Cull Strictly-Covered Inner Body Faces on basemesh (>=3.5cm margin)
    # -----------------------------------------------------------------------
    bm_body = bmesh.new()
    bm_body.from_mesh(basemesh.data)
    bm_body.verts.ensure_lookup_table()
    bm_body.edges.ensure_lookup_table()
    bm_body.faces.ensure_lookup_table()

    mw_body = basemesh.matrix_world.copy()
    lower_cull_lo = z_ankle + 0.080
    lower_cull_hi = z_waist + 0.005
    upper_torso_cull_hi = z_neck - 0.058
    front_abdomen_cull_hi = v_bot_z - 0.035
    torso_x_lim = max(0.05, x_sh * 0.78)

    culled_faces: List[bmesh.types.BMFace] = []
    for f in bm_body.faces:
        if any(v.index in arm_hand_verts for v in f.verts):
            continue
        c = mw_body @ f.calc_center_median()
        # Lower-body covered zone (safely >=4.2 cm above shin-wrap bottom cuff)
        if lower_cull_lo < c.z < lower_cull_hi:
            if all((mw_body @ v.co).z > (z_ankle + 0.073) for v in f.verts):
                culled_faces.append(f)
                continue
        # Torso & lateral pectoral/upper-back panels strictly behind YogiMartialTunic
        if lower_cull_hi <= c.z <= upper_torso_cull_hi and abs(c.x) < torso_x_lim:
            v_coords = [mw_body @ v.co for v in f.verts]
            if not all(
                vc.z <= (z_neck - 0.022) and abs(vc.x) < (x_sh * 0.81)
                for vc in v_coords
            ):
                continue
            # 1) Upper/mid back panel strictly behind tunic back
            if c.y > 0.01 and all(vc.y > -0.005 for vc in v_coords):
                culled_faces.append(f)
            # 2) Front abdomen strictly below V-neck apex (-3.5 cm margin)
            elif c.z < front_abdomen_cull_hi and all(vc.z <= (v_bot_z - 0.025) for vc in v_coords):
                culled_faces.append(f)
            # 3) Hidden lateral pectoral panels strictly outside V-neck (+5.2 cm collar parallax margin)
            elif abs(c.x) > (k_v * max(0.0, c.z - v_bot_z) + 0.052):
                if all(
                    abs(vc.x) > (k_v * max(0.0, vc.z - v_bot_z) + 0.040)
                    for vc in v_coords
                ):
                    culled_faces.append(f)

    culled_count = len(culled_faces)
    if culled_faces:
        bmesh.ops.delete(bm_body, geom=culled_faces, context="FACES")
        _cleanup_loose_bmesh(bm_body)

    bm_body.normal_update()
    bm_body.to_mesh(basemesh.data)
    bm_body.free()
    basemesh.data.update()

    garments: List[bpy.types.Object] = [
        pants_obj,
        shin_wraps_obj,
        tunic_obj,
        sash_obj,
        forearm_wraps_obj,
    ]
    summary = ", ".join(f"{g.name}({len(g.data.polygons)}f)" for g in garments)
    print(
        f"[YogiOutfit] Built 5-piece bisected outfit [{summary}]; "
        f"culled {culled_count} strictly-covered HeroBody faces "
        f"(z_ankle={z_ankle:.3f}, z_knee={z_knee:.3f}, z_waist={z_waist:.3f}, v_bot_z={v_bot_z:.3f})."
    )
    return garments
