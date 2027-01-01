"""Landmark-driven 3D face fitting + pixel-aligned portrait texture projection + eyelid blink shape keys
for the DHYANA Hero (MPFB2 base mesh, Blender 4.2).

Pipeline (called from scripts/blender/export_hero_preview_glb.py):
  1. measure_mesh_face(): semantic points on the MPFB head (eye canthi, nose tip/wings, lips, chin, jaw silhouette, ears)
  2. fit_head_to_portrait(): RBF-deform the head (and eyes/lashes/teeth/hair proxies) so the mesh facial features sit
     exactly where the MediaPipe landmarks of the Nano Banana front portrait are (similarity-scaled by eye distance)
  3. bake_portrait_texture(): project the front portrait (inside the MediaPipe face oval only) + side portrait (cheek /
     sideburn / jaw sides, ears excluded) onto the 2K skin UV map -> no double ears, no double mouth
  4. add_blink_shape_keys(): 'Blink' morph target on body + eyelashes (upper lid rotates down over the eyeball)
"""
import json
import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

OVAL_ORDER = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
              148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
JAW_LEFT = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377]   # subject left  (+X), ear level -> chin
JAW_RIGHT = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148]   # subject right (-X), ear level -> chin
CHEEK_SAMPLES = [50, 280, 205, 425, 118, 347]


def smoothstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def np_smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def load_landmarks(path):
    with open(path, "r") as fh:
        d = json.load(fh)
    return d if d.get("ok") else None


def world_verts(obj):
    n = len(obj.data.vertices)
    co = np.zeros(n * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    mw = np.array(obj.matrix_world)
    return co @ mw[:3, :3].T + mw[:3, 3]


def set_world_verts(obj, W):
    mw_inv = np.array(obj.matrix_world.inverted())
    loc = W @ mw_inv[:3, :3].T + mw_inv[:3, 3]
    obj.data.vertices.foreach_set("co", loc.astype(np.float64).ravel())
    obj.data.update()


def material_vertex_set(obj, keyword):
    idx = next((i for i, m in enumerate(obj.data.materials) if m and keyword in m.name.lower()), None)
    out = set()
    if idx is None:
        return out
    for p in obj.data.polygons:
        if p.material_index == idx:
            out.update(p.vertices)
    return out


def eye_spheres(eyes_obj):
    """Return [(center, radius)] for left (+X) and right (-X) eyeballs (center estimated from front-most point)."""
    W = world_verts(eyes_obj)
    out = []
    for sg in (1.0, -1.0):
        P = W[W[:, 0] * sg > 0]
        r = 0.5 * (P[:, 0].max() - P[:, 0].min())
        c = Vector((0.5 * (P[:, 0].max() + P[:, 0].min()), P[:, 1].min() + r, 0.5 * (P[:, 2].max() + P[:, 2].min())))
        out.append((c, r))
    return out


def build_bvh(obj):
    W = world_verts(obj)
    return BVHTree.FromPolygons([tuple(v) for v in W], [tuple(p.vertices) for p in obj.data.polygons]), W


def measure_mesh_face(body, eyes_obj):
    bvh, W = build_bvh(body)
    X, Y, Z = W[:, 0], W[:, 1], W[:, 2]
    ear_v = material_vertex_set(body, "ears")
    lip_v = material_vertex_set(body, "lips")
    not_ear = np.ones(len(W), dtype=bool)
    if ear_v:
        not_ear[list(ear_v)] = False

    eyes = eye_spheres(eyes_obj)
    m = {"bvh": bvh, "W": W, "eyes": eyes}
    for (c, r), tag, sg in ((eyes[0], "l", 1.0), (eyes[1], "r", -1.0)):
        d = W - np.array(c)
        dist = np.linalg.norm(d, axis=1)
        marg = (dist < r + 0.0032) & (d[:, 1] < -0.25 * r) & (X * sg > 0)
        idx = np.where(marg)[0]
        if len(idx) < 4:
            raise RuntimeError(f"Could not find eyelid margin on side {tag}")
        ax_ = np.abs(X[idx])
        m[f"{tag}_in"] = Vector(W[idx[np.argmin(ax_)]])
        m[f"{tag}_out"] = Vector(W[idx[np.argmax(ax_)]])
        centre_band = idx[np.abs(X[idx] - c.x) < 0.0035]
        m[f"{tag}_up_z"] = float(Z[centre_band].max()) if len(centre_band) else c.z + 0.5 * r
        m[f"{tag}_lo_z"] = float(Z[centre_band].min()) if len(centre_band) else c.z - 0.5 * r

    z_c = 0.5 * (eyes[0][0].z + eyes[1][0].z)
    mid = np.abs(X) < 0.004
    nose_band = mid & (Z < z_c - 0.01) & (Z > z_c - 0.09)
    i_nose = np.where(nose_band)[0][np.argmin(Y[nose_band])]
    m["nose_tip"] = Vector(W[i_nose])

    lip_idx = np.array(sorted(lip_v)) if lip_v else np.where(mid & (Z < m["nose_tip"].z - 0.02) & (Z > m["nose_tip"].z - 0.06))[0]
    lip_mid = lip_idx[np.abs(X[lip_idx]) < 0.004]
    m["lip_top"] = Vector(W[lip_mid[np.argmax(Z[lip_mid])]])
    m["lip_bot"] = Vector(W[lip_mid[np.argmin(Z[lip_mid])]])
    m["mouth_l"] = Vector(W[lip_idx[np.argmax(X[lip_idx])]])
    m["mouth_r"] = Vector(W[lip_idx[np.argmin(X[lip_idx])]])

    def front_hit(x, z):
        hit = bvh.ray_cast(Vector((x, -0.6, z)), Vector((0.0, 1.0, 0.0)), 1.2)
        return hit[0]

    nt, lt = m["nose_tip"], m["lip_top"]
    m["subnasale"] = front_hit(0.0, nt.z - 0.45 * (nt.z - lt.z)) or Vector((0.0, nt.y + 0.02, nt.z - 0.01))
    z_alar = nt.z - 0.30 * (nt.z - lt.z)
    for tag, sg in (("l", 1.0), ("r", -1.0)):
        band = (np.abs(Z - z_alar) < 0.0045) & (X * sg > 0.006) & (np.abs(X) < 0.024) & (Y < nt.y + 0.020)
        ids = np.where(band)[0]
        m[f"alar_{tag}"] = Vector(W[ids[np.argmax(np.abs(X[ids]))]]) if len(ids) else Vector((sg * 0.018, nt.y + 0.015, z_alar))

    # Frontal chin contour (where a front ray stops hitting the chin and jumps back onto the neck)
    prev, chin = None, None
    z = m["lip_bot"].z - 0.004
    while z > m["lip_bot"].z - 0.14:
        h = front_hit(0.0, z)
        if h is None:
            break
        if prev is not None and h.y - prev.y > 0.010:
            chin = prev
            break
        prev = h
        z -= 0.0007
    m["chin"] = chin or prev

    # Ears: centroid & front edge (tragus) at ear mid height
    ear_pts = W[list(ear_v)] if ear_v else None
    m["ear_mid_z"] = float(0.5 * (ear_pts[:, 2].min() + ear_pts[:, 2].max())) if ear_pts is not None else z_c - 0.02
    band = ear_pts[np.abs(ear_pts[:, 2] - m["ear_mid_z"]) < 0.008] if ear_pts is not None else None
    m["tragus_y"] = float(band[:, 1].min()) if band is not None and len(band) else -0.068
    m["ear_l_c"] = Vector(ear_pts[ear_pts[:, 0] > 0].mean(axis=0)) if ear_pts is not None else None
    m["ear_r_c"] = Vector(ear_pts[ear_pts[:, 0] < 0].mean(axis=0)) if ear_pts is not None else None

    def silhouette(zq, sg):
        band = not_ear & (np.abs(Z - zq) < 0.0035) & (X * sg > 0) & (Y < -0.028)
        ids = np.where(band)[0]
        if not len(ids):
            return None
        return Vector(W[ids[np.argmax(np.abs(X[ids]))]])

    m["silhouette"] = silhouette
    m["z_c"] = z_c
    m["not_ear"] = not_ear
    m["ear_v"] = ear_v
    return m


def _arc_params(pts2d):
    d = [0.0]
    for a, b in zip(pts2d[:-1], pts2d[1:]):
        d.append(d[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    tot = d[-1] if d[-1] > 1e-9 else 1.0
    return [x / tot for x in d]


def _interp_curve(curve, params, t):
    for i in range(1, len(params)):
        if params[i] >= t:
            a, b = curve[i - 1], curve[i]
            span = max(1e-9, params[i] - params[i - 1])
            f = (t - params[i - 1]) / span
            return a.lerp(b, f)
    return curve[-1]


def rbf_solve(C, D):
    N = len(C)
    Phi = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))
    P = np.hstack([np.ones((N, 1)), C])
    A = np.zeros((N + 4, N + 4))
    A[:N, :N] = Phi + np.eye(N) * 1e-7
    A[:N, N:] = P
    A[N:, :N] = P.T
    B = np.zeros((N + 4, 3))
    B[:N] = D
    sol = np.linalg.solve(A, B)
    return sol[:N], sol[N:]


def rbf_eval(Pts, C, Wt, Aff):
    out = np.zeros((len(Pts), 3))
    for s in range(0, len(Pts), 4096):
        ch = Pts[s:s + 4096]
        d = np.sqrt(((ch[:, None, :] - C[None, :, :]) ** 2).sum(-1))
        out[s:s + 4096] = d @ Wt + Aff[0] + ch @ Aff[1:]
    return out


def fit_head_to_portrait(body, eyes_obj, proxy_objs, front, side=None):
    F = front["points"]
    m = measure_mesh_face(body, eyes_obj)
    (cl, _rl), (cr, _rr) = m["eyes"]

    u_r = 0.5 * (F[33][0] + F[133][0])
    u_l = 0.5 * (F[362][0] + F[263][0])
    u_c = 0.5 * (u_r + u_l)
    v_c = 0.25 * (F[33][1] + F[133][1] + F[362][1] + F[263][1])
    s = (cl.x - cr.x) / (u_l - u_r)
    z_c = m["z_c"]

    def tgt(i, src, keep_y=True, x_zero=False):
        u, v = F[i][0], F[i][1]
        x = 0.0 if x_zero else (u - u_c) * s
        return Vector((x, src.y if keep_y else src.y, z_c - (v - v_c) * s))

    controls = []  # (src, target)
    for tag_l, i in (("l_in", 362), ("l_out", 263), ("r_in", 133), ("r_out", 33)):
        controls.append((m[tag_l], tgt(i, m[tag_l])))
    for key, i in (("mouth_l", 291), ("mouth_r", 61), ("alar_l", 327), ("alar_r", 98)):
        controls.append((m[key], tgt(i, m[key])))
    for key, i in (("lip_top", 0), ("lip_bot", 17), ("subnasale", 2), ("chin", 152)):
        controls.append((m[key], tgt(i, m[key], x_zero=True)))

    # Nose tip: x/z from the front portrait, depth (protrusion) 50/50 blend of mesh and side portrait
    nose_t = tgt(1, m["nose_tip"], x_zero=True)
    info = {"s": s, "u_c": u_c, "v_c": v_c, "z_c": z_c}
    if side is not None:
        S = side["points"]
        v_eye_s = 0.5 * (S[33][1] + S[133][1])
        z_mouth_t = z_c - (F[61][1] - v_c) * s
        s2 = (z_c - z_mouth_t) / max(1e-4, (S[61][1] - v_eye_s))
        prot_photo = (S[1][0] - S[33][0]) * s2
        prot_mesh = m["r_out"].y - m["nose_tip"].y
        nose_t.y = m["r_out"].y - (0.5 * prot_mesh + 0.5 * prot_photo)
        info.update({"s2": s2, "v_eye_s": v_eye_s, "prot_photo": prot_photo, "prot_mesh": prot_mesh})
    controls.append((m["nose_tip"], nose_t))

    # Jaw / face-oval silhouette pairing by normalized arc length (ear level -> chin)
    chin_src, chin_tgt = m["chin"], controls[11][1]
    for sg, jaw_ids, ear_c in ((1.0, JAW_LEFT, m["ear_l_c"]), (-1.0, JAW_RIGHT, m["ear_r_c"])):
        photo_curve = [Vector(((F[i][0] - u_c) * s, 0.0, z_c - (F[i][1] - v_c) * s)) for i in jaw_ids] + [chin_tgt]
        p_par = _arc_params([(p.x, p.z) for p in photo_curve])
        z_top = m["ear_mid_z"]
        mesh_curve = []
        steps = 48
        for k in range(steps):
            zq = z_top + (chin_src.z + 0.004 - z_top) * k / (steps - 1)
            sp = m["silhouette"](zq, sg)
            if sp is not None:
                mesh_curve.append(sp)
        mesh_curve.append(chin_src)
        m_par = _arc_params([(p.x, p.z) for p in mesh_curve])
        for j in range(len(jaw_ids)):
            t = p_par[j]
            src = _interp_curve(mesh_curve, m_par, t)
            tg = photo_curve[j].copy()
            tg.y = src.y
            controls.append((src, tg))

    C_src = np.array([list(c[0]) for c in controls])
    D = np.array([list(c[1] - c[0]) for c in controls])

    # Zero-displacement anchors: ears, skull top/back, neck ring, forehead
    W = m["W"]
    rng = np.random.default_rng(7)
    anchors = []
    if m["ear_v"]:
        ear_ids = np.array(sorted(m["ear_v"]))
        anchors += list(W[rng.choice(ear_ids, size=min(24, len(ear_ids)), replace=False)])
    head = W[:, 2] > z_c - 0.20
    top = np.where(head & (W[:, 2] > z_c + 0.065))[0]
    back = np.where(head & (W[:, 1] > -0.005) & (W[:, 2] > m["chin"].z - 0.02))[0]
    neck = np.where((W[:, 2] > m["chin"].z - 0.085) & (W[:, 2] < m["chin"].z - 0.06) & (np.abs(W[:, 0]) < 0.09))[0]
    for ids, k in ((top, 40), (back, 40), (neck, 30)):
        if len(ids):
            anchors += list(W[rng.choice(ids, size=min(k, len(ids)), replace=False)])
    anchors = np.array(anchors)
    if len(anchors):
        dmin = np.sqrt(((anchors[:, None, :] - C_src[None, :, :]) ** 2).sum(-1)).min(axis=1)
        anchors = anchors[dmin > 0.02]
    C_all = np.vstack([C_src, anchors]) if len(anchors) else C_src
    D_all = np.vstack([D, np.zeros((len(anchors), 3))]) if len(anchors) else D
    Wt, Aff = rbf_solve(C_all, D_all)

    z_neck0 = m["chin"].z - 0.075

    def mask(P):
        return ((1.0 - np_smoothstep(-0.03, 0.02, P[:, 1]))
                * np_smoothstep(z_neck0, z_neck0 + 0.03, P[:, 2])
                * (1.0 - np_smoothstep(z_c + 0.05, z_c + 0.095, P[:, 2])))

    for obj in [body] + [o for o in proxy_objs if o is not None]:
        P = world_verts(obj)
        disp = rbf_eval(P, C_all, Wt, Aff) * mask(P)[:, None]
        set_world_verts(obj, P + disp)

    res = rbf_eval(C_src, C_all, Wt, Aff) * mask(C_src)[:, None] - D
    print(f"[FaceFit] s={s:.4f} m/unit, controls={len(C_src)}, anchors={len(anchors)}, "
          f"max residual={np.abs(res).max() * 1000:.2f} mm, mean |disp|={np.linalg.norm(D, axis=1).mean() * 1000:.1f} mm, "
          f"max |disp|={np.linalg.norm(D, axis=1).max() * 1000:.1f} mm")
    for (src, tg), name in zip(controls[:13], ["l_in", "l_out", "r_in", "r_out", "mouth_l", "mouth_r", "alar_l", "alar_r",
                                               "lip_top", "lip_bot", "subnasale", "chin", "nose_tip"]):
        dd = tg - src
        print(f"   {name:9s} dx={dd.x * 1000:+6.1f} dy={dd.y * 1000:+6.1f} dz={dd.z * 1000:+6.1f} mm")
    if "prot_photo" in info:
        print(f"   nose protrusion mesh={info['prot_mesh'] * 1000:.1f} mm photo={info['prot_photo'] * 1000:.1f} mm")

    # Post-fit landmarks for texture projection
    m2 = measure_mesh_face(body, eyes_obj)
    info.update({
        "nose_tip_y": m2["nose_tip"].y,
        "tragus_y": m2["tragus_y"],
        "chin_z": m2["chin"].z,
        "chin_y": m2["chin"].y,
        "ear_mid_z": m2["ear_mid_z"],
        "eye_out_y": 0.5 * (m2["l_out"].y + m2["r_out"].y),
    })
    return info


# ----------------------------------------------------------------------------------------------------------------
# Texture projection
# ----------------------------------------------------------------------------------------------------------------

def _load_image_px(path):
    img = bpy.data.images.load(path, check_existing=True)
    w, h = img.size
    return list(img.pixels[:]), w, h


def _sample(buf, bw, bh, u, v_top):
    v = 1.0 - v_top
    if u < 0.002 or u > 0.998 or v < 0.002 or v > 0.998:
        return None
    fx, fy = u * (bw - 1), v * (bh - 1)
    x0, y0 = int(fx), int(fy)
    x1, y1 = min(bw - 1, x0 + 1), min(bh - 1, y0 + 1)
    tx, ty = fx - x0, fy - y0
    i00, i10, i01, i11 = (y0 * bw + x0) * 4, (y0 * bw + x1) * 4, (y1 * bw + x0) * 4, (y1 * bw + x1) * 4
    return tuple(
        (buf[i00 + c] * (1 - tx) + buf[i10 + c] * tx) * (1 - ty) + (buf[i01 + c] * (1 - tx) + buf[i11 + c] * tx) * ty
        for c in range(3))


def _oval_mask_grid(front, n=256, fade_out=0.022, fade_in=0.014):
    F = front["points"]
    poly = [(F[i][0], F[i][1]) for i in OVAL_ORDER]
    us = [p[0] for p in poly]
    vs = [p[1] for p in poly]
    umin, umax, vmin, vmax = min(us) - 0.05, max(us) + 0.05, min(vs) - 0.05, max(vs) + 0.05
    grid = [[0.0] * n for _ in range(n)]
    edges = list(zip(poly, poly[1:] + poly[:1]))
    for gy in range(n):
        v = (gy + 0.5) / n
        if v < vmin or v > vmax:
            continue
        for gx in range(n):
            u = (gx + 0.5) / n
            if u < umin or u > umax:
                continue
            inside = False
            dmin = 9.0
            for (ax, ay), (bx, by) in edges:
                if (ay > v) != (by > v):
                    xint = ax + (v - ay) * (bx - ax) / (by - ay)
                    if u < xint:
                        inside = not inside
                ex, ey = bx - ax, by - ay
                l2 = ex * ex + ey * ey
                t = max(0.0, min(1.0, ((u - ax) * ex + (v - ay) * ey) / l2)) if l2 > 0 else 0.0
                d = math.hypot(u - (ax + t * ex), v - (ay + t * ey))
                dmin = min(dmin, d)
            sd = dmin if inside else -dmin
            grid[gy][gx] = smoothstep(-fade_out, fade_in, sd)
    return grid, n


def _grid_lookup(grid, n, u, v):
    gx, gy = int(u * n), int(v * n)
    if gx < 0 or gy < 0 or gx >= n or gy >= n:
        return 0.0
    return grid[gy][gx]


def _oval_bottom_table(front, n=256):
    """For each u bin: the lowest (max v) point of the face oval = jaw/chin contour in the portrait."""
    F = front["points"]
    poly = [(F[i][0], F[i][1]) for i in OVAL_ORDER]
    edges = list(zip(poly, poly[1:] + poly[:1]))
    table = [None] * n
    for i in range(n):
        u = (i + 0.5) / n
        best = None
        for (ax, ay), (bx, by) in edges:
            if (ax - u) * (bx - u) <= 0 and ax != bx:
                v = ay + (u - ax) * (by - ay) / (bx - ax)
                best = v if best is None else max(best, v)
        table[i] = best
    return table


def bake_portrait_texture(body, base_img, info, front, front_path, side=None, side_path=None):
    """Return a new packed image = base skin (colour-matched to the portrait) + projected portrait face."""
    img = base_img.copy()
    img.name = "HeroPortraitSkin_2K"
    w, h = img.size
    px = list(img.pixels[:])
    fpx, fw, fh = _load_image_px(front_path)
    spx, sw, sh = _load_image_px(side_path) if side_path else (None, 0, 0)
    F = front["points"]
    S = side["points"] if side else None
    s, u_c, v_c, z_c = info["s"], info["u_c"], info["v_c"], info["z_c"]
    uv_layer = body.data.uv_layers.active
    bvh, W = build_bvh(body)
    verts = body.data.vertices
    ear_v = material_vertex_set(body, "ears")

    # 1. Colour-match the whole base skin to the portrait cheeks (so neck / hands / body blend seamlessly)
    cp, cb = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    nsamp = 0
    for i in CHEEK_SAMPLES:
        u, v = F[i][0], F[i][1]
        pc = _sample(fpx, fw, fh, u, v)
        hit = bvh.ray_cast(Vector(((u - u_c) * s, -0.6, z_c - (v - v_c) * s)), Vector((0, 1, 0)), 1.2)
        if pc is None or hit[2] is None:
            continue
        poly = body.data.polygons[hit[2]]
        uvs = [uv_layer.data[li].uv for li in poly.loop_indices]
        uu = sum(q.x for q in uvs) / len(uvs)
        vv = sum(q.y for q in uvs) / len(uvs)
        bc = _sample(px, w, h, uu, 1.0 - vv)
        if bc is None:
            continue
        for c in range(3):
            cp[c] += pc[c]
            cb[c] += bc[c]
        nsamp += 1
    gains = [max(0.25, min(1.8, cp[c] / max(1e-4, cb[c]))) if nsamp else 1.0 for c in range(3)]
    print(f"[Portrait] skin gains R={gains[0]:.3f} G={gains[1]:.3f} B={gains[2]:.3f} (samples={nsamp})")
    for i in range(0, len(px), 4):
        px[i] = min(1.0, px[i] * gains[0])
        px[i + 1] = min(1.0, px[i + 1] * gains[1])
        px[i + 2] = min(1.0, px[i + 2] * gains[2])

    # 2. Projection setup
    base_px = list(px)
    done_alpha = [0.0] * (w * h)
    grid, gn = _oval_mask_grid(front, fade_out=0.010, fade_in=0.014)
    svbot = _oval_bottom_table(side) if S is not None else None
    vbot_tab = _oval_bottom_table(front)
    y_nose, y_tr = info["nose_tip_y"], info["tragus_y"]
    y_eye_out = info["eye_out_y"] if "eye_out_y" in info else (y_nose + 0.028)
    chin_z = info["chin_z"]
    chin_y = info["chin_y"] if "chin_y" in info else -0.09
    v_fh_clamp = F[10][1] + 0.015
    side_ok = S is not None
    if side_ok:
        s2, v_eye_s = info["s2"], info["v_eye_s"]
        u_nose_s, u_tr_s = S[1][0], S[234][0]
        # S[46] / S[33] are outer brow / outer eye in the 68-deg side photo; temple/sideburn starts strictly behind them
        u_temple_s = min(S[33][0], S[46][0], S[263][0] if len(S) > 263 else 1.0) - 0.022
        u_temple_s = max(u_tr_s + 0.05, u_temple_s)
        du_dy_back = (u_tr_s - u_temple_s) / max(0.015, (y_tr - y_eye_out))
        du_dy_front = (u_temple_s - u_nose_s) / max(0.010, (y_eye_out - y_nose))

    z_lo, z_hi = chin_z - 0.07, z_c + 0.12
    painted = 0
    for poly in body.data.polygons:
        pcn = poly.center
        if pcn.z < z_lo or pcn.z > z_hi or pcn.y > 0.06 or abs(pcn.x) > 0.16:
            continue
        li = poly.loop_indices
        vs = poly.vertices
        for k in range(1, len(li) - 1):
            tri = (0, k, k + 1)
            uvt = [uv_layer.data[li[j]].uv for j in tri]
            if max(uvt[0].x, uvt[1].x, uvt[2].x) < 0.63:
                continue
            pts = [W[vs[j]] for j in tri]
            nrm = [verts[vs[j]].normal for j in tri]
            x0, y0 = uvt[0].x * (w - 1), uvt[0].y * (h - 1)
            x1, y1 = uvt[1].x * (w - 1), uvt[1].y * (h - 1)
            x2, y2 = uvt[2].x * (w - 1), uvt[2].y * (h - 1)
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-9:
                continue
            inv = 1.0 / den
            for py in range(max(0, int(min(y0, y1, y2))), min(h - 1, int(max(y0, y1, y2)) + 1) + 1):
                for pxx in range(max(0, int(min(x0, x1, x2))), min(w - 1, int(max(x0, x1, x2)) + 1) + 1):
                    a = ((y1 - y2) * (pxx - x2) + (x2 - x1) * (py - y2)) * inv
                    b = ((y2 - y0) * (pxx - x2) + (x0 - x2) * (py - y2)) * inv
                    c = 1.0 - a - b
                    if a < -0.006 or b < -0.006 or c < -0.006:
                        continue
                    tidx = py * w + pxx
                    wx = a * pts[0][0] + b * pts[1][0] + c * pts[2][0]
                    wy = a * pts[0][1] + b * pts[1][1] + c * pts[2][1]
                    wz = a * pts[0][2] + b * pts[1][2] + c * pts[2][2]
                    nx = a * nrm[0].x + b * nrm[1].x + c * nrm[2].x
                    ny = a * nrm[0].y + b * nrm[1].y + c * nrm[2].y
                    nz = a * nrm[0].z + b * nrm[1].z + c * nrm[2].z

                    # Front projection, gated by MediaPipe face oval + smooth upper-forehead continuation under hairline
                    uf = u_c + wx / s
                    vf = v_c - (wz - z_c) / s
                    rf = _grid_lookup(grid, gn, uf, vf)
                    vf_samp = vf
                    if wz > z_c + 0.025 and wy < y_tr - 0.010:
                        rf_fh = (smoothstep(z_c + 0.025, z_c + 0.045, wz)
                                 * (1.0 - smoothstep(z_c + 0.082, z_c + 0.102, wz))
                                 * (1.0 - smoothstep(0.048, 0.068, abs(wx))))
                        if rf_fh > rf:
                            rf = rf_fh
                        if vf_samp < v_fh_clamp:
                            vf_samp = min(v_c - 0.02, v_fh_clamp + (v_fh_clamp - vf_samp) * 0.72)
                    wf = rf * smoothstep(0.05, 0.55, -ny)
                    cf = _sample(fpx, fw, fh, uf, vf_samp) if rf > 0.002 else None
                    if cf is None:
                        wf = rf = 0.0

                    # Side projection: strictly behind outer eye corner on upper cheek/temple (kills ghost temple eye),
                    # connecting sideburn & lateral jaw beard while blocking jaw-overhang rays from hitting the neck.
                    ws, cs, rs = 0.0, None, 0.0
                    if side_ok:
                        y_start = (y_eye_out + 0.004) if wz > (z_c - 0.026) else (y_eye_out - 0.012)
                        reg = (smoothstep(y_start, y_start + 0.014, wy)
                               * (1.0 - smoothstep(y_tr - 0.003, y_tr + 0.005, wy))
                               * smoothstep(chin_z - 0.008, chin_z + 0.014, wz)
                               * (1.0 - smoothstep(z_c + 0.025, z_c + 0.050, wz)))
                        if reg > 0.002:
                            sg_x = 1.0 if wx >= 0.0 else -1.0
                            sh_hit = bvh.ray_cast(Vector((sg_x * 0.25, wy, wz)), Vector((-sg_x, 0.0, 0.0)), 0.30)
                            occluded = sh_hit[0] is not None and abs(sh_hit[0].x) > abs(wx) + 0.0035
                            if not occluded:
                                if wy >= y_eye_out:
                                    us_ = u_temple_s + (wy - y_eye_out) * du_dy_back
                                else:
                                    us_ = u_nose_s + (wy - y_nose) * du_dy_front
                                vs_ = v_eye_s - (wz - z_c) / s2
                                sbi = int(us_ * len(svbot))
                                sv_lim = svbot[sbi] if 0 <= sbi < len(svbot) and svbot[sbi] is not None else S[234][1] + 0.05
                                rs = reg * (1.0 - smoothstep(sv_lim - 0.012, sv_lim - 0.002, vs_))
                                cs = _sample(spx, sw, sh, us_, vs_) if rs > 0.002 else None
                                ws = rs * smoothstep(0.25, 0.80, abs(nx)) * smoothstep(-0.50, -0.12, nz)
                        if cs is None:
                            ws = rs = 0.0

                    # Under-jaw beard extension: strictly on downward-facing submental shelf (never vertical neck!)
                    wu, cu, ru = 0.0, None, 0.0
                    bi = int(uf * len(vbot_tab))
                    vb = vbot_tab[bi] if 0 <= bi < len(vbot_tab) else None
                    if vb is not None and wy < y_tr - 0.018 and nz < -0.15:
                        z_cont = z_c - (vb - v_c) * s
                        below = z_cont - wz
                        y_lim = chin_y + 0.032 + 0.16 * abs(wx)
                        if below > -0.014:
                            down_gate = 1.0 - smoothstep(-0.45, -0.18, nz)
                            fade = ((1.0 - smoothstep(0.003, 0.014, below))
                                    * (1.0 - smoothstep(y_lim - 0.010, y_lim + 0.004, wy))
                                    * down_gate)
                            wu = fade if below > 0.0 else fade * max(0.0, 1.0 - wf - ws)
                            if wu > 0.002:
                                cu = _sample(fpx, fw, fh, uf, min(vf, vb - 0.018))
                            if cu is None:
                                wu = 0.0
                            ru = wu

                    tot = wf + ws + wu
                    if tot < 0.004:
                        continue
                    alpha = min(1.0, tot * 1.35)
                    if alpha <= done_alpha[tidx]:
                        continue
                    done_alpha[tidx] = alpha
                    col = [((cf[q] * wf if cf else 0.0) + (cs[q] * ws if cs else 0.0)
                            + (cu[q] * wu if cu else 0.0)) / tot for q in range(3)]
                    pi = tidx * 4
                    px[pi] = base_px[pi] * (1.0 - alpha) + col[0] * alpha
                    px[pi + 1] = base_px[pi + 1] * (1.0 - alpha) + col[1] * alpha
                    px[pi + 2] = base_px[pi + 2] * (1.0 - alpha) + col[2] * alpha
                    painted += 1
    img.pixels[:] = px
    img.pack()
    print(f"[Portrait] projected texels={painted}")
    return img


# ----------------------------------------------------------------------------------------------------------------
# Eyelid blink
# ----------------------------------------------------------------------------------------------------------------

def measure_eye_aperture(body, eyes_obj):
    """Measure the REAL visible eye opening: cast front rays through each eyeball's vertical centre line and find the
    contiguous z-range where the eyeball is not covered by eyelid skin. Returns [(c, r, zu, zl)] in metres (relative)."""
    bvh, _W = build_bvh(body)
    out = []
    for c, r in eye_spheres(eyes_obj):
        vis = []
        steps = 120
        for k in range(steps + 1):
            dz = -r * 0.95 + 1.9 * r * k / steps
            ye = c.y - math.sqrt(max(0.0, r * r - dz * dz))
            hit = bvh.ray_cast(Vector((c.x, -0.6, c.z + dz)), Vector((0.0, 1.0, 0.0)), 1.2)
            vis.append((dz, hit[0] is None or hit[0].y > ye - 0.0004))
        # contiguous visible run closest to the centre
        mid = min(range(len(vis)), key=lambda i: abs(vis[i][0]))
        if not vis[mid][1]:
            cand = [i for i, v in enumerate(vis) if v[1]]
            if not cand:
                out.append((c, r, 0.35 * r, -0.35 * r))
                continue
            mid = min(cand, key=lambda i: abs(vis[i][0]))
        lo = hi = mid
        while lo > 0 and vis[lo - 1][1]:
            lo -= 1
        while hi < len(vis) - 1 and vis[hi + 1][1]:
            hi += 1
        out.append((c, r, vis[hi][0], vis[lo][0]))
    return out


def _lid_rotate(W, params, is_lashes):
    """Rotate eyelid verts about each eyeball's horizontal axis. params: [(c, r, a_up, a_lo)] (radians, + closes)."""
    out = W.copy()
    moved = 0
    for i in range(len(W)):
        p = Vector(W[i])
        for c, r, a_up, a_lo in params:
            d = p - c
            if abs(d.x) > r * 1.45 or d.y > 0.15 * r:
                continue
            dist = d.length
            if dist > r + (0.022 if is_lashes else 0.0095):
                continue
            zr = d.z / r
            w_x = 1.0 - smoothstep(0.80, 1.40, abs(d.x) / r)
            w_d = 1.0 if is_lashes else 1.0 - smoothstep(r + 0.0035, r + 0.0095, dist)
            if zr > -0.10:
                ang = a_up * (1.0 - smoothstep(0.75, 1.45, zr)) * w_x * w_d
            else:
                ang = -a_lo * smoothstep(-1.35, -0.65, zr) * w_x * w_d
            if abs(ang) < 1e-4:
                continue
            cs, sn = math.cos(ang), math.sin(ang)
            nd = Vector((d.x, d.y * cs - d.z * sn, d.y * sn + d.z * cs))
            if not is_lashes:
                min_len = min(dist, r + 0.0008)
                if nd.length < min_len:
                    nd = nd.normalized() * min_len
            out[i] = list(c + nd)
            moved += 1
            break
    return out, moved


def _asin(x):
    return math.asin(max(-0.99, min(0.99, x)))


def fit_eyelid_aperture(body, lashes_obj, eyes_obj, front, info):
    """Open/close the mesh eyelids so the visible eye opening matches the portrait's eyelids (kills 'ghost eyes')."""
    F = front["points"]
    s, v_c, z_c = info["s"], info["v_c"], info["z_c"]
    ap0 = measure_eye_aperture(body, eyes_obj)
    if eyes_obj is not None and len(ap0) == 2:
        ew = world_verts(eyes_obj)
        for c, _r, _zu, _zl in ap0:
            cv = np.array([c.x, c.y, c.z])
            mask_e = ((ew[:, 0] > 0) == (c.x > 0))
            ew[mask_e] = cv + (ew[mask_e] - cv) * 1.045
        set_world_verts(eyes_obj, ew)
    ap = measure_eye_aperture(body, eyes_obj)
    params = []
    for (c, r, zu, zl), (i_up, i_lo) in zip(ap, ((386, 374), (159, 145))):  # [0] = left (+X), [1] = right (-X)
        zu_t = (z_c - (F[i_up][1] - v_c) * s) - c.z - 0.00075
        zl_t = (z_c - (F[i_lo][1] - v_c) * s) - c.z + 0.00035
        a_up = max(-0.35, min(0.6, _asin(zu / r) - _asin(zu_t / r)))
        a_lo = max(-0.3, min(0.5, _asin(zl_t / r) - _asin(zl / r)))
        params.append((c, r, a_up, a_lo))
        print(f"[Aperture] eye x={c.x:+.4f}: mesh open z=[{zl * 1000:+.1f},{zu * 1000:+.1f}]mm -> portrait "
              f"[{zl_t * 1000:+.1f},{zu_t * 1000:+.1f}]mm (rot_up={math.degrees(a_up):+.1f} rot_lo={math.degrees(a_lo):+.1f})")
    for obj, lash in ((body, False), (lashes_obj, True)):
        if obj is None:
            continue
        W = world_verts(obj)
        newW, moved = _lid_rotate(W, params, lash)
        set_world_verts(obj, newW)
        print(f"[Aperture] {obj.name}: adjusted {moved} verts")
    ap2 = measure_eye_aperture(body, eyes_obj)
    for c, r, zu, zl in ap2:
        print(f"[Aperture] result eye x={c.x:+.4f}: open z=[{zl * 1000:+.1f},{zu * 1000:+.1f}]mm")


def add_blink_shape_keys(body, lashes_obj, eyes_obj):
    lid_params = []
    for c, r, zu, zl in measure_eye_aperture(body, eyes_obj):
        zm = zl + 0.30 * (zu - zl)
        a_up = _asin(zu / r) - _asin(zm / r) + math.radians(4.0)
        a_lo = _asin(zm / r) - _asin(zl / r) + math.radians(1.0)
        lid_params.append((c, r, a_up, a_lo))
        print(f"[Blink] eye x={c.x:+.4f} r={r * 1000:.1f}mm open z=[{zl * 1000:+.1f},{zu * 1000:+.1f}]mm "
              f"rot_up={math.degrees(a_up):.1f} rot_lo={math.degrees(a_lo):.1f}")

    for obj, lash in ((body, False), (lashes_obj, True)):
        if obj is None:
            continue
        if obj.data.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        sk = obj.shape_key_add(name="Blink", from_mix=False)
        W = world_verts(obj)
        newW, moved = _lid_rotate(W, lid_params, lash)
        inv = np.array(obj.matrix_world.inverted())
        loc = newW @ inv[:3, :3].T + inv[:3, 3]
        sk.data.foreach_set("co", loc.astype(np.float64).ravel())
        print(f"[Blink] {obj.name}: moved {moved} verts")


def _legacy_add_blink_shape_keys(body, lashes_obj, eyes_obj):
    eyes = eye_spheres(eyes_obj)
    Wb = world_verts(body)
    lid_params = []
    for c, r in eyes:
        d = Wb - np.array(c)
        dist = np.linalg.norm(d, axis=1)
        band = (dist < r + 0.0032) & (d[:, 1] < -0.25 * r) & (np.abs(d[:, 0]) < 0.0035)
        zs = d[band, 2] / r
        zu = float(zs.max()) if band.any() else 0.5
        zl = float(zs.min()) if band.any() else -0.5
        zm = zl + 0.32 * (zu - zl)
        a_up = math.asin(max(-0.99, min(0.99, zu))) - math.asin(max(-0.99, min(0.99, zm))) + math.radians(3.0)
        a_lo = math.asin(max(-0.99, min(0.99, zm))) - math.asin(max(-0.99, min(0.99, zl)))
        lid_params.append((c, r, a_up, a_lo))
        print(f"[Blink] eye x={c.x:+.4f} r={r * 1000:.1f}mm upper={zu:+.2f} lower={zl:+.2f} "
              f"rot_up={math.degrees(a_up):.1f} rot_lo={math.degrees(a_lo):.1f}")

    def shape(obj, is_lashes):
        if obj is None:
            return
        if obj.data.shape_keys is None:
            obj.shape_key_add(name="Basis", from_mix=False)
        sk = obj.shape_key_add(name="Blink", from_mix=False)
        W = world_verts(obj)
        inv = obj.matrix_world.inverted()
        moved = 0
        for i in range(len(W)):
            p = Vector(W[i])
            for c, r, a_up, a_lo in lid_params:
                d = p - c
                if abs(d.x) > r * 1.45 or d.y > 0.15 * r:
                    continue
                dist = d.length
                reach = r + (0.022 if is_lashes else 0.0095)
                if dist > reach:
                    continue
                zr = d.z / r
                w_x = 1.0 - smoothstep(0.80, 1.40, abs(d.x) / r)
                w_d = 1.0 if is_lashes else 1.0 - smoothstep(r + 0.0035, r + 0.0095, dist)
                if zr > -0.10:
                    ang = a_up * (1.0 - smoothstep(0.75, 1.45, zr)) * w_x * w_d
                else:
                    ang = -a_lo * smoothstep(-1.35, -0.65, zr) * w_x * w_d
                if abs(ang) < 1e-4:
                    continue
                cs, sn = math.cos(ang), math.sin(ang)
                nd = Vector((d.x, d.y * cs - d.z * sn, d.y * sn + d.z * cs))
                if not is_lashes:
                    min_len = min(dist, r + 0.0008)
                    if nd.length < min_len:
                        nd = nd.normalized() * min_len
                sk.data[i].co = inv @ (c + nd)
                moved += 1
                break
        print(f"[Blink] {obj.name}: moved {moved} verts")

    shape(body, False)
    shape(lashes_obj, True)
