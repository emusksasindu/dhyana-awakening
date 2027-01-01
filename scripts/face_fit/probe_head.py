"""Probe MPFB2 HeroBody facial semantics (lips / ears material polygons, eye centers) after mask + subsurf."""
import importlib.util
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("exp", os.path.join(HERE, "..", "blender", "export_hero_preview_glb.py"))
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)

from bl_ext.blender_org.mpfb.services.humanservice import HumanService  # noqa: E402

exp.clear_scene()
macro = {"gender": 1.0, "age": 0.48, "muscle": 0.88, "weight": 0.36, "height": 0.66, "proportions": 0.72,
         "cupsize": 0.0, "firmness": 0.5, "race": {"african": 0.28, "asian": 0.44, "caucasian": 0.28}}
body = HumanService.create_human(mask_helpers=True, detailed_helpers=True, extra_vertex_groups=True,
                                 feet_on_ground=True, scale=0.1, macro_detail_dict=macro)
exp.apply_facial_morphs(body)
HumanService.set_character_skin(exp.find_exact_asset("skins", "young_asian_male", ".mhmat"), body, skin_type="MAKESKIN")
rig = HumanService.add_builtin_rig(body, "game_engine", import_weights=True)
eyes = HumanService.add_mhclo_asset(exp.find_exact_asset("eyes", "low-poly", ".mhclo"), body, asset_type="Eyes",
                                    subdiv_levels=0, material_type="MAKESKIN", set_up_rigging=True)
exp.apply_all_mask_modifiers(body)

print("MATERIAL SLOTS:", [(i, m.name if m else None) for i, m in enumerate(body.data.materials)])
verts = body.data.vertices
for i, m in enumerate(body.data.materials):
    polys = [p for p in body.data.polygons if p.material_index == i]
    if not polys:
        continue
    vs = {vi for p in polys for vi in p.vertices}
    xs = [verts[v].co.x for v in vs]; ys = [verts[v].co.y for v in vs]; zs = [verts[v].co.z for v in vs]
    print(f"  slot {i} {m.name if m else None}: polys={len(polys)} x=[{min(xs):+.4f},{max(xs):+.4f}] "
          f"y=[{min(ys):+.4f},{max(ys):+.4f}] z=[{min(zs):.4f},{max(zs):.4f}]")

ev = [eyes.matrix_world @ v.co for v in eyes.data.vertices]
for side, sgn in (("L(+x)", 1), ("R(-x)", -1)):
    pts = [v for v in ev if v.x * sgn > 0]
    c = sum(pts, Vector()) / len(pts)
    print(f"EYE {side}: center=({c.x:+.4f},{c.y:+.4f},{c.z:.4f}) x=[{min(p.x for p in pts):+.4f},{max(p.x for p in pts):+.4f}] "
          f"z=[{min(p.z for p in pts):.4f},{max(p.z for p in pts):.4f}] ymin={min(p.y for p in pts):+.4f}")

head = [v.co for v in verts if v.co.z > 1.60]
nose = min((v for v in head if abs(v.x) < 0.01), key=lambda v: v.y)
print(f"NOSE TIP: ({nose.x:+.4f},{nose.y:+.4f},{nose.z:.4f})")
front_mid = [v for v in head if abs(v.x) < 0.006 and v.y < -0.04]
chin = min((v for v in front_mid if v.z < nose.z - 0.05), key=lambda v: v.z + 0.5 * v.y)
print(f"CHIN: ({chin.x:+.4f},{chin.y:+.4f},{chin.z:.4f})  HEAD TOP z={max(v.z for v in head):.4f}")
print("PROBE_DONE")
