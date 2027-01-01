use std::collections::BTreeMap;
use std::time::Instant;

use glam::{Mat4, Quat, Vec3};
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::glb::GlbFile;

struct PrimTask {
    mesh_name: String,
    prim_idx: usize,
    mode: u64,
    pos_acc: Option<usize>,
    uv_acc: Option<usize>,
    idx_acc: Option<usize>,
}

struct PrimAuditResult {
    vertices: usize,
    triangles: usize,
    nan_inf_coords: usize,
    uv_out_of_range: usize,
    spike_triangles: usize,
    errors: Vec<String>,
    warnings: Vec<String>,
}

struct NormalTexTask {
    img_idx: usize,
    mat_names: Vec<String>,
    skin_normal_scale: Option<f64>,
}

struct NormalTexResult {
    skin_normal_rms: Option<f64>,
    errors: Vec<String>,
    warnings: Vec<String>,
}

pub fn run_audit(glb: &GlbFile) -> serde_json::Value {
    let t_total = Instant::now();
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // =========================================================================
    // 1. Parallel Mesh & Miter-Spike Audit (rayon)
    // =========================================================================
    let t_mesh = Instant::now();
    let mut prim_tasks: Vec<PrimTask> = Vec::new();
    let num_meshes = glb
        .json
        .get("meshes")
        .and_then(|m| m.as_array())
        .map(|meshes| {
            for (m_idx, mesh) in meshes.iter().enumerate() {
                let mesh_name = mesh
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("mesh_{}", m_idx));
                if let Some(prims) = mesh.get("primitives").and_then(|p| p.as_array()) {
                    for (p_idx, prim) in prims.iter().enumerate() {
                        let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
                        let attrs = prim.get("attributes");
                        let pos_acc = attrs
                            .and_then(|a| a.get("POSITION"))
                            .and_then(|v| v.as_u64())
                            .map(|i| i as usize);
                        let uv_acc = attrs
                            .and_then(|a| a.get("TEXCOORD_0"))
                            .and_then(|v| v.as_u64())
                            .map(|i| i as usize);
                        let idx_acc = prim
                            .get("indices")
                            .and_then(|v| v.as_u64())
                            .map(|i| i as usize);
                        prim_tasks.push(PrimTask {
                            mesh_name: mesh_name.clone(),
                            prim_idx: p_idx,
                            mode,
                            pos_acc,
                            uv_acc,
                            idx_acc,
                        });
                    }
                }
            }
            meshes.len()
        })
        .unwrap_or(0);

    let total_primitives = prim_tasks.len();
    let prim_results: Vec<PrimAuditResult> = prim_tasks
        .par_iter()
        .map(|task| audit_primitive(glb, task))
        .collect();

    let mut total_vertices = 0usize;
    let mut total_triangles = 0usize;
    let mut total_nan_inf = 0usize;
    let mut total_uv_oob = 0usize;
    let mut total_spikes = 0usize;

    for res in prim_results {
        total_vertices += res.vertices;
        total_triangles += res.triangles;
        total_nan_inf += res.nan_inf_coords;
        total_uv_oob += res.uv_out_of_range;
        total_spikes += res.spike_triangles;
        errors.extend(res.errors);
        warnings.extend(res.warnings);
    }
    let mesh_audit_ms = t_mesh.elapsed().as_secs_f64() * 1000.0;

    // =========================================================================
    // 2. Parallel PBR & Tangent Normal-Map Audit (rayon)
    // =========================================================================
    let t_pbr = Instant::now();
    let mut normal_img_to_mats: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    let mut skin_img_scales: BTreeMap<usize, f64> = BTreeMap::new();
    let mut body_skin_mat_found = false;
    let mut all_body_skin_have_normal = true;
    let mut num_materials = 0usize;

    if let Some(materials) = glb.json.get("materials").and_then(|m| m.as_array()) {
        num_materials = materials.len();
        for (mat_idx, mat) in materials.iter().enumerate() {
            let mat_name = mat
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("material_{}", mat_idx));
            let lower = mat_name.to_ascii_lowercase();

            let normal_tex_idx = mat
                .get("normalTexture")
                .and_then(|nt| nt.get("index"))
                .and_then(|v| v.as_u64())
                .map(|i| i as usize);
            let normal_tex_scale = mat
                .get("normalTexture")
                .and_then(|nt| nt.get("scale"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);

            let is_hero_or_base = mat_name == "HeroBody_PBR" || mat_name == "base";
            if is_hero_or_base {
                body_skin_mat_found = true;
                if normal_tex_idx.is_none() {
                    all_body_skin_have_normal = false;
                    errors.push(format!(
                        "Skin/body material '{}' is missing tangent-space normalTexture",
                        mat_name
                    ));
                }
            }

            if let Some(tex_idx) = normal_tex_idx {
                if let Some(img_idx) = glb
                    .json
                    .get("textures")
                    .and_then(|t| t.get(tex_idx))
                    .and_then(|t| t.get("source"))
                    .and_then(|v| v.as_u64())
                    .map(|i| i as usize)
                {
                    normal_img_to_mats
                        .entry(img_idx)
                        .or_default()
                        .push(mat_name.clone());
                    if is_hero_or_base {
                        skin_img_scales
                            .entry(img_idx)
                            .and_modify(|s| *s = s.max(normal_tex_scale))
                            .or_insert(normal_tex_scale);
                    }
                } else {
                    errors.push(format!(
                        "Material '{}' normalTexture {} references missing image source",
                        mat_name, tex_idx
                    ));
                }
            }

            // Check cloth/skin metallicFactor > 0.1 without metallicRoughnessTexture
            let is_explicit_metal = lower.contains("metal")
                || lower.contains("gold")
                || lower.contains("silver")
                || lower.contains("steel")
                || lower.contains("iron")
                || lower.contains("bronze")
                || lower.contains("brass")
                || lower.contains("chrome")
                || lower.contains("blade");

            if !is_explicit_metal {
                let pbr = mat.get("pbrMetallicRoughness");
                let has_mr_tex = pbr
                    .and_then(|p| p.get("metallicRoughnessTexture"))
                    .is_some();
                if !has_mr_tex {
                    let metallic_factor = pbr
                        .and_then(|p| p.get("metallicFactor"))
                        .and_then(|v| v.as_f64())
                        .unwrap_or(1.0);
                    if metallic_factor > 0.1 {
                        errors.push(format!(
                            "Non-metallic material '{}' has metallicFactor {:.3} (> 0.1) without metallicRoughnessTexture",
                            mat_name, metallic_factor
                        ));
                    }
                }
            }
        }
    }

    let has_skin_micro_normal = if body_skin_mat_found {
        all_body_skin_have_normal
    } else {
        !normal_img_to_mats.is_empty()
    };

    let normal_tasks: Vec<NormalTexTask> = normal_img_to_mats
        .into_iter()
        .map(|(img_idx, mat_names)| NormalTexTask {
            img_idx,
            mat_names,
            skin_normal_scale: skin_img_scales.get(&img_idx).copied(),
        })
        .collect();

    let normal_results: Vec<NormalTexResult> = normal_tasks
        .par_iter()
        .map(|task| audit_normal_texture(glb, task))
        .collect();

    let normal_textures_checked = normal_results.len();
    let mut skin_normal_rms = 0.0f64;
    for res in normal_results {
        if let Some(rms) = res.skin_normal_rms {
            if rms > skin_normal_rms {
                skin_normal_rms = rms;
            }
        }
        errors.extend(res.errors);
        warnings.extend(res.warnings);
    }
    let pbr_texture_ms = t_pbr.elapsed().as_secs_f64() * 1000.0;

    // =========================================================================
    // 3. Full-Clip FK, Foot-Ground, Quaternion Continuity & Hair-Motion Audit
    // =========================================================================
    let t_fk = Instant::now();
    let num_nodes = glb
        .json
        .get("nodes")
        .and_then(|n| n.as_array())
        .map(|a| a.len())
        .unwrap_or(0);

    let mut node_names: Vec<String> = Vec::with_capacity(num_nodes);
    let mut rest_t: Vec<Vec3> = Vec::with_capacity(num_nodes);
    let mut rest_r: Vec<Quat> = Vec::with_capacity(num_nodes);
    let mut rest_s: Vec<Vec3> = Vec::with_capacity(num_nodes);
    let mut hair_nodes: Vec<usize> = Vec::new();

    for i in 0..num_nodes {
        let name = glb
            .json
            .get("nodes")
            .and_then(|n| n.get(i))
            .and_then(|n| n.get("name"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("node_{}", i));
        if name.to_ascii_lowercase().starts_with("hair_") {
            hair_nodes.push(i);
        }
        node_names.push(name);
        let (t, r, s) = glb.node_local_transform(i);
        rest_t.push(t);
        rest_r.push(r);
        rest_s.push(s);
    }

    let parents = glb.parent_map();
    let topo_order = build_topological_order(num_nodes, &parents);
    let rest_world = glb.compute_rest_world_matrices();

    let foot_l_idx = find_node_ci(&node_names, "foot_l");
    let foot_r_idx = find_node_ci(&node_names, "foot_r");

    let mut total_quat_flips = 0usize;
    let mut total_angular_jumps = 0usize;
    let mut hair_motion_deg_by_clip = serde_json::Map::new();
    let mut num_animations = 0usize;

    if let Some(anims) = glb.json.get("animations").and_then(|a| a.as_array()) {
        num_animations = anims.len();
        for (anim_idx, anim) in anims.iter().enumerate() {
            let clip_name = anim
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("anim_{}", anim_idx));
            let clip_lower = clip_name.to_ascii_lowercase();

            let samplers = anim.get("samplers").and_then(|s| s.as_array());
            let channels = anim.get("channels").and_then(|c| c.as_array());

            let mut clip_min_t = f32::INFINITY;
            let mut clip_max_t = f32::NEG_INFINITY;
            let mut max_hair_angle_deg = 0.0f32;

            if let (Some(samplers), Some(channels)) = (samplers, channels) {
                for ch in channels {
                    let Some(sampler_idx) = ch
                        .get("sampler")
                        .and_then(|v| v.as_u64())
                        .map(|i| i as usize)
                    else {
                        continue;
                    };
                    let Some(sampler) = samplers.get(sampler_idx) else {
                        continue;
                    };
                    let Some(target) = ch.get("target") else {
                        continue;
                    };
                    let Some(node_idx) = target
                        .get("node")
                        .and_then(|v| v.as_u64())
                        .map(|i| i as usize)
                    else {
                        continue;
                    };
                    if node_idx >= num_nodes {
                        continue;
                    }
                    let path = target.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    let interp = sampler
                        .get("interpolation")
                        .and_then(|v| v.as_str())
                        .unwrap_or("LINEAR");

                    if let Some(in_acc) = sampler
                        .get("input")
                        .and_then(|v| v.as_u64())
                        .map(|i| i as usize)
                    {
                        let times = glb.read_scalar_f32(in_acc);
                        for &t in &times {
                            if t.is_finite() {
                                clip_min_t = clip_min_t.min(t);
                                clip_max_t = clip_max_t.max(t);
                            }
                        }
                    }

                    if path == "rotation" {
                        let Some(out_acc) = sampler
                            .get("output")
                            .and_then(|v| v.as_u64())
                            .map(|i| i as usize)
                        else {
                            continue;
                        };
                        let raw_quats = glb.read_vec4_f32(out_acc);
                        let quats = extract_keyframe_quats(&raw_quats, interp);

                        // Check quaternion continuity & violent single-frame jumps
                        let mut ch_flips = 0usize;
                        let mut worst_jump_deg = 0.0f32;
                        let mut worst_jump_frame = 0usize;
                        let mut ch_jumps = 0usize;

                        for k in 0..quats.len().saturating_sub(1) {
                            let dot = quats[k].dot(quats[k + 1]);
                            if dot < 0.0 {
                                ch_flips += 1;
                            }
                            let angle_deg =
                                (2.0 * dot.abs().clamp(0.0, 1.0).acos()).to_degrees();
                            if angle_deg > 75.0 {
                                ch_jumps += 1;
                                if angle_deg > worst_jump_deg {
                                    worst_jump_deg = angle_deg;
                                    worst_jump_frame = k;
                                }
                            }
                        }

                        if ch_flips > 0 {
                            total_quat_flips += ch_flips;
                            errors.push(format!(
                                "Clip '{}' bone '{}': {} antipodal quaternion hemisphere flip(s) (dot < 0)",
                                clip_name, node_names[node_idx], ch_flips
                            ));
                        }
                        if ch_jumps > 0 {
                            total_angular_jumps += ch_jumps;
                            errors.push(format!(
                                "Clip '{}' bone '{}': {} violent single-frame angular jump(s) (worst {:.1} deg at frame {}->{})",
                                clip_name,
                                node_names[node_idx],
                                ch_jumps,
                                worst_jump_deg,
                                worst_jump_frame,
                                worst_jump_frame + 1
                            ));
                        }

                        // Measure hair dynamic angular range from rest
                        if hair_nodes.contains(&node_idx) {
                            let q_rest = rest_r[node_idx];
                            for &q in &quats {
                                let deg =
                                    (2.0 * q_rest.dot(q).abs().clamp(0.0, 1.0).acos()).to_degrees();
                                if deg > max_hair_angle_deg {
                                    max_hair_angle_deg = deg;
                                }
                            }
                        }
                    }
                }

                // Foot-ground inclination audit on frame 0 and mid-frame of Idle
                if clip_lower == "idle" || clip_lower.starts_with("idle") {
                    let t0 = if clip_min_t.is_finite() {
                        clip_min_t
                    } else {
                        0.0
                    };
                    let t_mid = if clip_min_t.is_finite() && clip_max_t >= clip_min_t {
                        0.5 * (clip_min_t + clip_max_t)
                    } else {
                        0.0
                    };

                    let world_f0 = evaluate_fk_at_time(
                        glb,
                        samplers,
                        channels,
                        t0,
                        &rest_t,
                        &rest_r,
                        &rest_s,
                        &parents,
                        &topo_order,
                    );
                    let world_mid = evaluate_fk_at_time(
                        glb,
                        samplers,
                        channels,
                        t_mid,
                        &rest_t,
                        &rest_r,
                        &rest_s,
                        &parents,
                        &topo_order,
                    );

                    for (foot_label, maybe_idx) in [("foot_l", foot_l_idx), ("foot_r", foot_r_idx)]
                    {
                        if let Some(f_idx) = maybe_idx {
                            let diff_f0 =
                                foot_inclination_diff_deg(rest_world[f_idx], world_f0[f_idx]);
                            let diff_mid =
                                foot_inclination_diff_deg(rest_world[f_idx], world_mid[f_idx]);
                            let worst_diff = diff_f0.max(diff_mid);
                            if worst_diff > 8.0 {
                                errors.push(format!(
                                    "Clip '{}' bone '{}' foot-ground inclination deviates {:.2} deg from flat rest pose (limit 8.0 deg; f0={:.2} deg, mid={:.2} deg)",
                                    clip_name, foot_label, worst_diff, diff_f0, diff_mid
                                ));
                            }
                        }
                    }
                }
            }

            hair_motion_deg_by_clip.insert(clip_name.clone(), json!(round2(max_hair_angle_deg as f64)));

            if !hair_nodes.is_empty() {
                let is_high_energy = clip_lower.contains("run")
                    || clip_lower.contains("sprint")
                    || clip_lower.contains("attack")
                    || clip_lower.contains("combat")
                    || clip_lower.contains("slash")
                    || clip_lower.contains("strike")
                    || clip_lower.contains("combo")
                    || clip_lower.contains("dodge")
                    || clip_lower.contains("jump");
                let required_deg = if is_high_energy { 5.0f32 } else { 1.5f32 };
                if max_hair_angle_deg <= required_deg {
                    errors.push(format!(
                        "Clip '{}' hair spring-bone peak dynamic motion is {:.2} deg (expected > {:.1} deg)",
                        clip_name, max_hair_angle_deg, required_deg
                    ));
                }
            }
        }
    }

    let fk_anim_ms = t_fk.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    json!({
        "passed": errors.is_empty(),
        "timings_ms": {
            "mesh_audit_ms": round2(mesh_audit_ms),
            "pbr_texture_ms": round2(pbr_texture_ms),
            "fk_anim_ms": round2(fk_anim_ms),
            "total_ms": round2(total_ms),
        },
        "stats": {
            "nodes": num_nodes,
            "meshes": num_meshes,
            "primitives": total_primitives,
            "vertices": total_vertices,
            "triangles": total_triangles,
            "nan_inf_coords": total_nan_inf,
            "uv_out_of_range": total_uv_oob,
            "spike_sliver_triangles": total_spikes,
            "materials": num_materials,
            "normal_textures_checked": normal_textures_checked,
            "has_skin_micro_normal": has_skin_micro_normal,
            "skin_normal_rms": round4(skin_normal_rms),
            "animations": num_animations,
            "hair_bones": hair_nodes.len(),
            "quat_hemisphere_flips": total_quat_flips,
            "violent_frame_jumps": total_angular_jumps,
        },
        "hair_motion_deg_by_clip": Value::Object(hair_motion_deg_by_clip),
        "errors": errors,
        "warnings": warnings,
    })
}

pub fn print_audit_summary(report: &serde_json::Value) {
    let passed = report
        .get("passed")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let status = if passed { "PASSED" } else { "FAILED" };

    let timings = report.get("timings_ms");
    let mesh_ms = timings
        .and_then(|t| t.get("mesh_audit_ms"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let pbr_ms = timings
        .and_then(|t| t.get("pbr_texture_ms"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let fk_ms = timings
        .and_then(|t| t.get("fk_anim_ms"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let total_ms = timings
        .and_then(|t| t.get("total_ms"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    println!("=== Dhyana-Forge 3D Character Audit [{}] ===", status);
    println!(
        "Timings: total={:.2} ms (mesh={:.2} ms | pbr={:.2} ms | fk_anim={:.2} ms)",
        total_ms, mesh_ms, pbr_ms, fk_ms
    );

    if let Some(stats) = report.get("stats") {
        println!(
            "Geometry: {} meshes ({} prims), {} verts, {} tris, {} spikes, {} NaN/Inf",
            stats.get("meshes").and_then(|v| v.as_u64()).unwrap_or(0),
            stats.get("primitives").and_then(|v| v.as_u64()).unwrap_or(0),
            stats.get("vertices").and_then(|v| v.as_u64()).unwrap_or(0),
            stats.get("triangles").and_then(|v| v.as_u64()).unwrap_or(0),
            stats
                .get("spike_sliver_triangles")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            stats
                .get("nan_inf_coords")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        );
        println!(
            "Materials & Rig: {} mats ({} normal maps checked, skin_micro_normal={}, skin_normal_rms={:.4}), {} nodes, {} hair bones, {} clips",
            stats.get("materials").and_then(|v| v.as_u64()).unwrap_or(0),
            stats
                .get("normal_textures_checked")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            stats
                .get("has_skin_micro_normal")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            stats
                .get("skin_normal_rms")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0),
            stats.get("nodes").and_then(|v| v.as_u64()).unwrap_or(0),
            stats
                .get("hair_bones")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            stats
                .get("animations")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        );
    }

    if let Some(hair_map) = report
        .get("hair_motion_deg_by_clip")
        .and_then(|v| v.as_object())
    {
        if !hair_map.is_empty() {
            let parts: Vec<String> = hair_map
                .iter()
                .map(|(k, v)| format!("{}={:.2} deg", k, v.as_f64().unwrap_or(0.0)))
                .collect();
            println!("Hair Peak Dynamic Range: {}", parts.join(", "));
        }
    }

    if let Some(warnings) = report.get("warnings").and_then(|v| v.as_array()) {
        if !warnings.is_empty() {
            println!("Warnings ({}):", warnings.len());
            for w in warnings {
                if let Some(s) = w.as_str() {
                    println!("  [WARN] {}", s);
                }
            }
        }
    }

    if let Some(errors) = report.get("errors").and_then(|v| v.as_array()) {
        if !errors.is_empty() {
            println!("Errors ({}):", errors.len());
            for e in errors {
                if let Some(s) = e.as_str() {
                    println!("  [ERR]  {}", s);
                }
            }
        }
    }
}

fn audit_primitive(glb: &GlbFile, task: &PrimTask) -> PrimAuditResult {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    let Some(pos_acc) = task.pos_acc else {
        warnings.push(format!(
            "Mesh '{}' prim {} has no POSITION attribute",
            task.mesh_name, task.prim_idx
        ));
        return PrimAuditResult {
            vertices: 0,
            triangles: 0,
            nan_inf_coords: 0,
            uv_out_of_range: 0,
            spike_triangles: 0,
            errors,
            warnings,
        };
    };

    let positions = glb.read_vec3_f32(pos_acc);
    let vertices = positions.len();
    let mut nan_inf_coords = 0usize;

    for p in &positions {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            nan_inf_coords += 1;
        }
    }
    if nan_inf_coords > 0 {
        errors.push(format!(
            "Mesh '{}' prim {}: {} vertex position(s) contain NaN/Inf",
            task.mesh_name, task.prim_idx, nan_inf_coords
        ));
    }

    let mut uv_out_of_range = 0usize;
    if let Some(uv_acc) = task.uv_acc {
        let uvs = glb.read_vec2_f32(uv_acc);
        let mut uv_nan = 0usize;
        for uv in &uvs {
            if !uv[0].is_finite() || !uv[1].is_finite() {
                uv_nan += 1;
            } else if uv[0] < -4.0 || uv[0] > 5.0 || uv[1] < -4.0 || uv[1] > 5.0 {
                uv_out_of_range += 1;
            }
        }
        if uv_nan > 0 {
            errors.push(format!(
                "Mesh '{}' prim {}: {} UV(s) contain NaN/Inf",
                task.mesh_name, task.prim_idx, uv_nan
            ));
        }
        if uv_out_of_range > 0 {
            warnings.push(format!(
                "Mesh '{}' prim {}: {} UV coordinate(s) outside [-4, 5] range",
                task.mesh_name, task.prim_idx, uv_out_of_range
            ));
        }
    }

    if task.mode != 4 || positions.is_empty() {
        return PrimAuditResult {
            vertices,
            triangles: 0,
            nan_inf_coords,
            uv_out_of_range,
            spike_triangles: 0,
            errors,
            warnings,
        };
    }

    let indices: Vec<u32> = if let Some(idx_acc) = task.idx_acc {
        glb.read_indices_u32(idx_acc)
    } else {
        (0..positions.len() as u32).collect()
    };

    let triangles = indices.len() / 3;
    let mut tri_minmax: Vec<(f32, f32)> = Vec::with_capacity(triangles);
    let mut all_edges: Vec<f32> = Vec::with_capacity(triangles * 3);
    let mut oob_indices = 0usize;

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertices || i1 >= vertices || i2 >= vertices {
            oob_indices += 1;
            continue;
        }
        let p0 = Vec3::from(positions[i0]);
        let p1 = Vec3::from(positions[i1]);
        let p2 = Vec3::from(positions[i2]);
        if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
            continue;
        }
        let e0 = (p1 - p0).length();
        let e1 = (p2 - p1).length();
        let e2 = (p0 - p2).length();
        let min_e = e0.min(e1).min(e2);
        let max_e = e0.max(e1).max(e2);
        all_edges.push(e0);
        all_edges.push(e1);
        all_edges.push(e2);
        tri_minmax.push((min_e, max_e));
    }

    if oob_indices > 0 {
        errors.push(format!(
            "Mesh '{}' prim {}: {} triangle(s) have out-of-bounds vertex indices",
            task.mesh_name, task.prim_idx, oob_indices
        ));
    }

    let mut spike_triangles = 0usize;
    if !all_edges.is_empty() {
        all_edges.sort_unstable_by(|a, b| a.total_cmp(b));
        let med_e = all_edges[all_edges.len() / 2];
        let edge_limit = (med_e * 5.2).max(0.038);
        let mut worst_max_e = 0.0f32;
        let mut worst_ratio = 0.0f32;

        for &(min_e, max_e) in &tri_minmax {
            let ratio = max_e / min_e.max(1e-6);
            if max_e > edge_limit && ratio > 10.0 {
                spike_triangles += 1;
                if max_e > worst_max_e {
                    worst_max_e = max_e;
                }
                if ratio > worst_ratio {
                    worst_ratio = ratio;
                }
            }
        }

        if spike_triangles > 0 {
            errors.push(format!(
                "Mesh '{}' prim {}: {} spike/sliver triangle(s) detected (med_edge={:.4}, limit={:.4}, worst_edge={:.4}, worst_aspect={:.1})",
                task.mesh_name,
                task.prim_idx,
                spike_triangles,
                med_e,
                edge_limit,
                worst_max_e,
                worst_ratio
            ));
        }
    }

    PrimAuditResult {
        vertices,
        triangles,
        nan_inf_coords,
        uv_out_of_range,
        spike_triangles,
        errors,
        warnings,
    }
}

fn audit_normal_texture(glb: &GlbFile, task: &NormalTexTask) -> NormalTexResult {
    let mut errors = Vec::new();
    let warnings = Vec::new();
    let mats_desc = task.mat_names.join(", ");

    let Some(bytes) = glb.extract_image_bytes(task.img_idx) else {
        errors.push(format!(
            "Normal map image {} (used by {}) could not be extracted from BIN chunk",
            task.img_idx, mats_desc
        ));
        return NormalTexResult {
            skin_normal_rms: None,
            errors,
            warnings,
        };
    };

    let Ok(decoded) = image::load_from_memory(&bytes) else {
        errors.push(format!(
            "Normal map image {} (used by {}) failed PNG/JPEG decode",
            task.img_idx, mats_desc
        ));
        return NormalTexResult {
            skin_normal_rms: None,
            errors,
            warnings,
        };
    };

    let mut sq_lut = [0.0f64; 256];
    if task.skin_normal_scale.is_some() {
        for (i, slot) in sq_lut.iter_mut().enumerate() {
            let v = ((i as f64 / 255.0) - 0.5) * 2.0;
            *slot = v * v;
        }
    }

    let rgb = decoded.to_rgb8();
    let raw = rgb.as_raw();
    let num_pixels = (raw.len() / 3).max(1);
    let mut sum_r = 0u64;
    let mut sum_g = 0u64;
    let mut sum_b = 0u64;
    let mut sum_lat_sq = 0.0f64;

    if task.skin_normal_scale.is_some() {
        for px in raw.chunks_exact(3) {
            sum_r += px[0] as u64;
            sum_g += px[1] as u64;
            sum_b += px[2] as u64;
            sum_lat_sq += sq_lut[px[0] as usize] + sq_lut[px[1] as usize];
        }
    } else {
        for px in raw.chunks_exact(3) {
            sum_r += px[0] as u64;
            sum_g += px[1] as u64;
            sum_b += px[2] as u64;
        }
    }

    let denom = (num_pixels as f64) * 255.0;
    let mean_r = (sum_r as f64) / denom;
    let mean_g = (sum_g as f64) / denom;
    let mean_b = (sum_b as f64) / denom;

    if mean_b < 0.75 || (mean_r - 0.5).abs() > 0.15 || (mean_g - 0.5).abs() > 0.15 {
        errors.push(format!(
            "Invalid tangent-space normalTexture image {} on [{}]: mean RGB=({:.3}, {:.3}, {:.3}) (expected R~0.50+-0.15, G~0.50+-0.15, B>=0.75)",
            task.img_idx, mats_desc, mean_r, mean_g, mean_b
        ));
    }

    let skin_normal_rms = task.skin_normal_scale.map(|normal_scale| {
        let rms = (sum_lat_sq / (num_pixels as f64)).sqrt() * normal_scale;
        if rms > 0.035 {
            errors.push(format!(
                "Skin normalTexture RMS roughness too high ({:.4} > 0.035) — causes pitted/cratered skin rash artifacts",
                rms
            ));
        }
        rms
    });

    NormalTexResult {
        skin_normal_rms,
        errors,
        warnings,
    }
}

fn extract_keyframe_quats(raw_quats: &[[f32; 4]], interp: &str) -> Vec<Quat> {
    if raw_quats.is_empty() {
        return Vec::new();
    }
    let to_quat = |v: &[f32; 4]| {
        let q = Quat::from_xyzw(v[0], v[1], v[2], v[3]);
        if q.length_squared() > 1e-12 {
            q.normalize()
        } else {
            Quat::IDENTITY
        }
    };

    if interp == "CUBICSPLINE" && raw_quats.len() >= 3 {
        let keys = raw_quats.len() / 3;
        let mut out = Vec::with_capacity(keys);
        for k in 0..keys {
            out.push(to_quat(&raw_quats[k * 3 + 1]));
        }
        out
    } else {
        raw_quats.iter().map(to_quat).collect()
    }
}

fn build_topological_order(num_nodes: usize, parents: &[Option<usize>]) -> Vec<usize> {
    let mut visited = vec![false; num_nodes];
    let mut order = Vec::with_capacity(num_nodes);

    fn visit(
        idx: usize,
        parents: &[Option<usize>],
        visited: &mut [bool],
        order: &mut Vec<usize>,
    ) {
        if visited[idx] {
            return;
        }
        visited[idx] = true;
        if let Some(p) = parents[idx] {
            if p < parents.len() && !visited[p] {
                visit(p, parents, visited, order);
            }
        }
        order.push(idx);
    }

    for i in 0..num_nodes {
        visit(i, parents, &mut visited, &mut order);
    }
    order
}

#[allow(clippy::too_many_arguments)]
fn evaluate_fk_at_time(
    glb: &GlbFile,
    samplers: &[Value],
    channels: &[Value],
    time: f32,
    rest_t: &[Vec3],
    rest_r: &[Quat],
    rest_s: &[Vec3],
    parents: &[Option<usize>],
    topo_order: &[usize],
) -> Vec<Mat4> {
    let n = rest_t.len();
    let mut local_t = rest_t.to_vec();
    let mut local_r = rest_r.to_vec();
    let mut local_s = rest_s.to_vec();

    for ch in channels {
        let Some(sampler_idx) = ch
            .get("sampler")
            .and_then(|v| v.as_u64())
            .map(|i| i as usize)
        else {
            continue;
        };
        let Some(sampler) = samplers.get(sampler_idx) else {
            continue;
        };
        let Some(target) = ch.get("target") else {
            continue;
        };
        let Some(node_idx) = target
            .get("node")
            .and_then(|v| v.as_u64())
            .map(|i| i as usize)
        else {
            continue;
        };
        if node_idx >= n {
            continue;
        }

        let path = target.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let interp = sampler
            .get("interpolation")
            .and_then(|v| v.as_str())
            .unwrap_or("LINEAR");

        let (Some(in_acc), Some(out_acc)) = (
            sampler
                .get("input")
                .and_then(|v| v.as_u64())
                .map(|i| i as usize),
            sampler
                .get("output")
                .and_then(|v| v.as_u64())
                .map(|i| i as usize),
        ) else {
            continue;
        };

        let times = glb.read_scalar_f32(in_acc);
        if times.is_empty() {
            continue;
        }

        let (k0, k1, mut alpha) = find_time_span(&times, time);
        if interp == "STEP" {
            alpha = 0.0;
        }

        match path {
            "translation" => {
                let raw = glb.read_vec3_f32(out_acc);
                let (i0, i1) = if interp == "CUBICSPLINE" {
                    (k0 * 3 + 1, k1 * 3 + 1)
                } else {
                    (k0, k1)
                };
                if i0 < raw.len() && i1 < raw.len() {
                    local_t[node_idx] = Vec3::from(raw[i0]).lerp(Vec3::from(raw[i1]), alpha);
                }
            }
            "scale" => {
                let raw = glb.read_vec3_f32(out_acc);
                let (i0, i1) = if interp == "CUBICSPLINE" {
                    (k0 * 3 + 1, k1 * 3 + 1)
                } else {
                    (k0, k1)
                };
                if i0 < raw.len() && i1 < raw.len() {
                    local_s[node_idx] = Vec3::from(raw[i0]).lerp(Vec3::from(raw[i1]), alpha);
                }
            }
            "rotation" => {
                let raw = glb.read_vec4_f32(out_acc);
                let quats = extract_keyframe_quats(&raw, interp);
                if k0 < quats.len() && k1 < quats.len() {
                    let q0 = quats[k0];
                    let mut q1 = quats[k1];
                    if q0.dot(q1) < 0.0 {
                        q1 = Quat::from_xyzw(-q1.x, -q1.y, -q1.z, -q1.w);
                    }
                    local_r[node_idx] = q0.slerp(q1, alpha).normalize();
                }
            }
            _ => {}
        }
    }

    let mut world = vec![Mat4::IDENTITY; n];
    for &idx in topo_order {
        let local = Mat4::from_scale_rotation_translation(local_s[idx], local_r[idx], local_t[idx]);
        world[idx] = match parents[idx] {
            Some(p) => world[p] * local,
            None => local,
        };
    }
    world
}

fn find_time_span(times: &[f32], t: f32) -> (usize, usize, f32) {
    if times.len() <= 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    let last = times.len() - 1;
    if t >= times[last] {
        return (last, last, 0.0);
    }
    let k1 = times.partition_point(|&ts| ts < t).clamp(1, last);
    let k0 = k1 - 1;
    let dt = (times[k1] - times[k0]).max(1e-6);
    let alpha = ((t - times[k0]) / dt).clamp(0.0, 1.0);
    (k0, k1, alpha)
}

fn foot_inclination_diff_deg(rest_mat: Mat4, anim_mat: Mat4) -> f32 {
    let rest_y = rest_mat.transform_vector3(Vec3::Y).normalize_or_zero();
    let axis = if rest_y.length_squared() > 0.5 && rest_y.y.abs() < 0.98 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let rest_dir = rest_mat.transform_vector3(axis).normalize_or_zero();
    let anim_dir = anim_mat.transform_vector3(axis).normalize_or_zero();
    let rest_incl = (-rest_dir.y).clamp(-1.0, 1.0).asin().to_degrees();
    let anim_incl = (-anim_dir.y).clamp(-1.0, 1.0).asin().to_degrees();
    (anim_incl - rest_incl).abs()
}

fn find_node_ci(names: &[String], target: &str) -> Option<usize> {
    names
        .iter()
        .position(|n| n.eq_ignore_ascii_case(target))
}

#[inline]
fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

#[inline]
fn round4(val: f64) -> f64 {
    (val * 10000.0).round() / 10000.0
}
