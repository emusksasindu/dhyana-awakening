use std::time::Instant;

use glam::{Mat4, Vec2, Vec3};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::ImageEncoder;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::glb::GlbFile;

#[derive(Clone, Copy, Default)]
struct TexelAttr {
    pos: [f32; 3],
    nrm: [f32; 3],
    valid: u8,
}

#[inline(always)]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-8 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline(always)]
fn hash3_u32(ix: i32, iy: i32, iz: i32) -> u32 {
    let hx = (ix as u32).wrapping_mul(0x9e37_79b1);
    let hy = (iy as u32).wrapping_mul(0x85eb_ca77);
    let hz = (iz as u32).wrapping_mul(0xc2b2_ae3d);
    hash_u32(hx ^ hy ^ hz)
}

#[inline(always)]
fn hash3_f32(ix: i32, iy: i32, iz: i32) -> f32 {
    (hash3_u32(ix, iy, iz) & 0x00ff_ffff) as f32 * (1.0 / 16_777_215.0)
}

/// Fast deterministic 3D smooth value noise in `[-1.0, 1.0]`.
#[inline(always)]
fn noise3(p: Vec3) -> f32 {
    let ix = p.x.floor() as i32;
    let iy = p.y.floor() as i32;
    let iz = p.z.floor() as i32;

    let fx = p.x - ix as f32;
    let fy = p.y - iy as f32;
    let fz = p.z - iz as f32;

    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let c000 = hash3_f32(ix, iy, iz);
    let c100 = hash3_f32(ix + 1, iy, iz);
    let c010 = hash3_f32(ix, iy + 1, iz);
    let c110 = hash3_f32(ix + 1, iy + 1, iz);
    let c001 = hash3_f32(ix, iy, iz + 1);
    let c101 = hash3_f32(ix + 1, iy, iz + 1);
    let c011 = hash3_f32(ix, iy + 1, iz + 1);
    let c111 = hash3_f32(ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;

    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;

    (y0 + (y1 - y0) * uz) * 2.0 - 1.0
}

/// 3-octave deterministic 3D FBM in approximately `[-1.0, 1.0]`.
#[inline(always)]
fn fbm3(p: Vec3) -> f32 {
    let n0 = noise3(p);
    let n1 = noise3(p * 2.03 + Vec3::new(17.3, -31.7, 11.9));
    let n2 = noise3(p * 4.07 + Vec3::new(-23.1, 13.5, 29.4));
    0.57 * n0 + 0.29 * n1 + 0.14 * n2
}

#[inline(always)]
fn segment_proj(p: Vec3, a: Vec3, b: Vec3) -> (f32, f32, Vec3) {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 < 1e-8 {
        return (0.0, (p - a).length(), Vec3::Y);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    let closest = a + ab * t;
    let dist = (p - closest).length();
    let dir = ab * (1.0 / len2.sqrt());
    (t, dist, dir)
}

fn encode_png_fast_rgba(pixels: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((w * h * 2) as usize);
    let encoder =
        PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::NoFilter);
    encoder
        .write_image(pixels, w, h, image::ColorType::Rgba8.into())
        .map_err(|e| format!("Fast PNG RGBA encode failed: {e}"))?;
    Ok(out)
}

fn encode_png_fast_rgb(pixels: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((w * h * 2) as usize);
    let encoder =
        PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::NoFilter);
    encoder
        .write_image(pixels, w, h, image::ColorType::Rgb8.into())
        .map_err(|e| format!("Fast PNG RGB encode failed: {e}"))?;
    Ok(out)
}

struct BodyMeshTarget {
    mesh_name: String,
    mat_idx: usize,
    img_idx: usize,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
}

fn find_body_mesh(glb: &GlbFile, rest_world: &[Mat4]) -> Result<BodyMeshTarget, String> {
    let meshes = glb
        .json
        .get("meshes")
        .and_then(Value::as_array)
        .ok_or_else(|| "GLB has no meshes array".to_string())?;

    let empty_vec = Vec::new();
    let materials = glb
        .json
        .get("materials")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);
    let textures = glb
        .json
        .get("textures")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);
    let nodes = glb
        .json
        .get("nodes")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);

    let mut mesh_world = vec![Mat4::IDENTITY; meshes.len()];
    for (ni, node) in nodes.iter().enumerate() {
        if let Some(mi) = node.get("mesh").and_then(Value::as_u64) {
            let mi = mi as usize;
            if mi < mesh_world.len() && ni < rest_world.len() {
                mesh_world[mi] = rest_world[ni];
            }
        }
    }

    let mut chosen: Option<(usize, usize, usize, String)> = None;
    for (mi, mesh) in meshes.iter().enumerate() {
        let mname = mesh.get("name").and_then(Value::as_str).unwrap_or("");
        let mname_low = mname.to_lowercase();
        let mesh_match = mname == "base"
            || mname == "HeroBody"
            || mname_low.contains("herobody")
            || mname_low.starts_with("base");

        if let Some(prims) = mesh.get("primitives").and_then(Value::as_array) {
            for (pi, prim) in prims.iter().enumerate() {
                let Some(mat_idx) = prim.get("material").and_then(Value::as_u64) else {
                    continue;
                };
                let mat_idx = mat_idx as usize;
                let mat_name = materials
                    .get(mat_idx)
                    .and_then(|m| m.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let mat_match = mat_name == "HeroBody_PBR"
                    || mat_name.to_lowercase().contains("herobody")
                    || mat_name.to_lowercase().contains("body");

                if mesh_match || mat_match {
                    chosen = Some((mi, pi, mat_idx, mname.to_string()));
                    break;
                }
            }
        }
        if chosen.is_some() {
            break;
        }
    }

    let (mi, pi, mat_idx, mesh_name) =
        chosen.ok_or_else(|| "Could not locate HeroBody / base mesh primitive".to_string())?;

    let tex_idx = materials
        .get(mat_idx)
        .and_then(|m| m.get("pbrMetallicRoughness"))
        .and_then(|pbr| pbr.get("baseColorTexture"))
        .and_then(|bct| bct.get("index"))
        .and_then(Value::as_u64)
        .ok_or_else(|| "HeroBody material has no baseColorTexture".to_string())?
        as usize;

    let img_idx = textures
        .get(tex_idx)
        .and_then(|t| t.get("source"))
        .and_then(Value::as_u64)
        .ok_or_else(|| "HeroBody baseColorTexture has no image source".to_string())?
        as usize;

    let prim = &meshes[mi]["primitives"][pi];
    let attrs = prim
        .get("attributes")
        .ok_or_else(|| "HeroBody primitive missing attributes".to_string())?;

    let pos_acc = attrs
        .get("POSITION")
        .and_then(Value::as_u64)
        .ok_or_else(|| "HeroBody primitive missing POSITION".to_string())?
        as usize;
    let uv_acc = attrs
        .get("TEXCOORD_0")
        .and_then(Value::as_u64)
        .ok_or_else(|| "HeroBody primitive missing TEXCOORD_0".to_string())?
        as usize;

    let raw_pos = glb.read_vec3_f32(pos_acc);
    let raw_uv = glb.read_vec2_f32(uv_acc);
    if raw_pos.is_empty() || raw_uv.len() != raw_pos.len() {
        return Err("HeroBody POSITION / TEXCOORD_0 counts invalid or mismatched".to_string());
    }

    let world_m = mesh_world[mi];
    let positions: Vec<Vec3> = raw_pos
        .iter()
        .map(|&p| world_m.transform_point3(Vec3::from(p)))
        .collect();
    let uvs: Vec<Vec2> = raw_uv.iter().map(|&uv| Vec2::from(uv)).collect();

    let indices: Vec<u32> = if let Some(idx_acc) = prim.get("indices").and_then(Value::as_u64) {
        glb.read_indices_u32(idx_acc as usize)
    } else {
        (0..positions.len() as u32).collect()
    };

    let normals: Vec<Vec3> = if let Some(nrm_acc) = attrs.get("NORMAL").and_then(Value::as_u64) {
        let raw_nrm = glb.read_vec3_f32(nrm_acc as usize);
        if raw_nrm.len() == positions.len() {
            raw_nrm
                .iter()
                .map(|&n| world_m.transform_vector3(Vec3::from(n)).normalize_or_zero())
                .collect()
        } else {
            compute_vertex_normals(&positions, &indices)
        }
    } else {
        compute_vertex_normals(&positions, &indices)
    };

    Ok(BodyMeshTarget {
        mesh_name,
        mat_idx,
        img_idx,
        positions,
        normals,
        uvs,
        indices,
    })
}

fn compute_vertex_normals(positions: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
            let fnrm = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
            acc[i0] += fnrm;
            acc[i1] += fnrm;
            acc[i2] += fnrm;
        }
    }
    acc.into_iter().map(Vec3::normalize_or_zero).collect()
}

fn rasterize_uv_to_world(
    w: u32,
    h: u32,
    positions: &[Vec3],
    normals: &[Vec3],
    uvs: &[Vec2],
    indices: &[u32],
) -> Vec<TexelAttr> {
    let mut attrs = vec![TexelAttr::default(); (w * h) as usize];
    let wf = (w - 1) as f32;
    let hf = (h - 1) as f32;
    let n_verts = positions.len();

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
            continue;
        }

        let mut uv0 = uvs[i0];
        let mut uv1 = uvs[i1];
        let mut uv2 = uvs[i2];

        // Handle UDIM/tiled offsets cleanly if all 3 vertices share an integer UV tile
        let tile_u = uv0.x.min(uv1.x).min(uv2.x).floor();
        let tile_v = uv0.y.min(uv1.y).min(uv2.y).floor();
        if tile_u != 0.0 || tile_v != 0.0 {
            let shift = Vec2::new(tile_u, tile_v);
            uv0 -= shift;
            uv1 -= shift;
            uv2 -= shift;
        }

        let s0 = Vec2::new(uv0.x * wf, uv0.y * hf);
        let s1 = Vec2::new(uv1.x * wf, uv1.y * hf);
        let s2 = Vec2::new(uv2.x * wf, uv2.y * hf);

        let denom = (s1.y - s2.y) * (s0.x - s2.x) + (s2.x - s1.x) * (s0.y - s2.y);
        if denom.abs() < 1e-6 {
            continue;
        }
        let inv_denom = 1.0 / denom;

        let min_x = s0.x.min(s1.x).min(s2.x).floor().max(0.0) as i32;
        let max_x = s0.x.max(s1.x).max(s2.x).ceil().min(wf) as i32;
        let min_y = s0.y.min(s1.y).min(s2.y).floor().max(0.0) as i32;
        let max_y = s0.y.max(s1.y).max(s2.y).ceil().min(hf) as i32;

        if min_x > max_x || min_y > max_y {
            continue;
        }

        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let n0 = normals[i0];
        let n1 = normals[i1];
        let n2 = normals[i2];

        for py in min_y..=max_y {
            let fy = py as f32;
            let row_off = (py as usize) * (w as usize);
            for px in min_x..=max_x {
                let fx = px as f32;
                let w0 = ((s1.y - s2.y) * (fx - s2.x) + (s2.x - s1.x) * (fy - s2.y)) * inv_denom;
                let w1 = ((s2.y - s0.y) * (fx - s2.x) + (s0.x - s2.x) * (fy - s2.y)) * inv_denom;
                let w2 = 1.0 - w0 - w1;

                if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                    let cw0 = w0.max(0.0);
                    let cw1 = w1.max(0.0);
                    let cw2 = w2.max(0.0);
                    let sum = (cw0 + cw1 + cw2).max(1e-6);
                    let (b0, b1, b2) = (cw0 / sum, cw1 / sum, cw2 / sum);

                    let pos = p0 * b0 + p1 * b1 + p2 * b2;
                    let nrm = (n0 * b0 + n1 * b1 + n2 * b2).normalize_or_zero();
                    attrs[row_off + (px as usize)] = TexelAttr {
                        pos: pos.to_array(),
                        nrm: nrm.to_array(),
                        valid: 1,
                    };
                }
            }
        }
    }

    // 6-pixel zero-clone frontier UV-island border dilation so bilinear/mipmap filtering
    // at culled garment borders never samples an un-dilated gutter pixel
    let wu = w as usize;
    let hu = h as usize;
    let mut frontier: Vec<usize> = (0..hu)
        .into_par_iter()
        .flat_map_iter(|y| {
            let row_off = y * wu;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(hu - 1);
            let attrs_ref = &attrs;
            (0..wu).filter_map(move |x| {
                let idx = row_off + x;
                if attrs_ref[idx].valid != 0 {
                    return None;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(wu - 1);
                for ny in y0..=y1 {
                    let noff = ny * wu;
                    for nx in x0..=x1 {
                        if attrs_ref[noff + nx].valid == 1 {
                            return Some(idx);
                        }
                    }
                }
                None
            })
        })
        .collect();

    let mut updates: Vec<(usize, TexelAttr)> = Vec::with_capacity(frontier.len());
    let mut next_frontier: Vec<usize> = Vec::with_capacity(frontier.len());

    for ring in 0..6 {
        updates.clear();
        for &idx in &frontier {
            let y = idx / wu;
            let x = idx % wu;
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(hu - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(wu - 1);
            let mut p_sum = Vec3::ZERO;
            let mut n_sum = Vec3::ZERO;
            let mut cnt = 0_u32;
            for ny in y0..=y1 {
                let noff = ny * wu;
                for nx in x0..=x1 {
                    let nb = &attrs[noff + nx];
                    if nb.valid == 1 {
                        p_sum += Vec3::from(nb.pos);
                        n_sum += Vec3::from(nb.nrm);
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                updates.push((
                    idx,
                    TexelAttr {
                        pos: (p_sum / (cnt as f32)).to_array(),
                        nrm: n_sum.normalize_or_zero().to_array(),
                        valid: 1,
                    },
                ));
            }
        }
        for &(idx, val) in &updates {
            attrs[idx] = val;
        }
        if ring < 5 {
            next_frontier.clear();
            for &(idx, _) in &updates {
                let y = idx / wu;
                let x = idx % wu;
                let y0 = y.saturating_sub(1);
                let y1 = (y + 1).min(hu - 1);
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(wu - 1);
                for ny in y0..=y1 {
                    let noff = ny * wu;
                    for nx in x0..=x1 {
                        let nidx = noff + nx;
                        if attrs[nidx].valid == 0 {
                            attrs[nidx].valid = 2; // queued marker
                            next_frontier.push(nidx);
                        }
                    }
                }
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
        }
    }

    attrs
}

/// Synthesize a crisp 512x512 anisotropic keratin hair-card RGBA texture + 512x512 strand tangent normal PNG.
fn synthesize_layered_hair_textures() -> Result<(Vec<u8>, Vec<u8>), String> {
    const W: usize = 512;
    const H: usize = 512;

    let mut rgba = vec![0_u8; W * H * 4];
    let mut heights = vec![0.0_f32; W * H];

    rgba.par_chunks_mut(W * 4)
        .zip(heights.par_chunks_mut(W))
        .enumerate()
        .for_each(|(y, (row_rgba, row_h))| {
            let v = (y as f32) / ((H - 1) as f32); // 0 = root, 1 = tip
            for x in 0..W {
                let u = (x as f32) / ((W - 1) as f32); // 0..1 across lock width

                // Subtle organic wave along lock length
                let wave = 0.014 * (v * 9.5).sin()
                    + 0.007 * noise3(Vec3::new(u * 6.0, v * 5.0, 2.7));
                let uw = (u + wave).clamp(0.0, 1.0);

                // Multi-scale clump & fine keratin fiber structure across lock width
                let macro_clump = 0.5 + 0.5 * noise3(Vec3::new(uw * 14.0, v * 1.6, 1.1));
                let med_clump = 0.5 + 0.5 * noise3(Vec3::new(uw * 44.0, v * 2.8, 5.4));
                let fine_strand = 0.5 + 0.5 * noise3(Vec3::new(uw * 165.0, v * 6.5, 9.8));
                let ultra_fiber = 0.5 + 0.5 * ((uw * 420.0 + med_clump * 3.2).sin());

                let fiber = (0.28 * macro_clump
                    + 0.30 * med_clump
                    + 0.27 * fine_strand
                    + 0.15 * ultra_fiber)
                    .clamp(0.0, 1.0);

                // Tapered soft feathered side silhouette alpha + feathered root-to-tip individual hair wisps
                let side_taper =
                    smoothstep(0.0, 0.20, u) * (1.0 - smoothstep(0.80, 1.0, u));
                let root_soft = smoothstep(0.0, 0.08, v);
                let wisp_reach =
                    0.66 + 0.32 * (0.55 * macro_clump + 0.30 * med_clump + 0.15 * fine_strand);
                let tip_alpha = if v <= 0.64 {
                    1.0
                } else {
                    1.0 - smoothstep(wisp_reach - 0.14, wisp_reach, v)
                };
                let strand_soft = smoothstep(0.10, 0.52, fine_strand * 0.60 + med_clump * 0.40);
                let alpha =
                    (side_taper * root_soft * tip_alpha * (0.58 + 0.42 * strand_soft) * 0.94)
                        .clamp(0.0, 1.0);

                // Deep natural Sri Lankan jet-espresso black strand RGB (0.016..0.042, matching scalp cap)
                let root_ao = 0.80 + 0.20 * smoothstep(0.0, 0.20, v);
                let sheen = (-((v - 0.44) * 3.0).powi(2)).exp() * 0.14;
                let tone = (fiber * root_ao + sheen * fine_strand).clamp(0.0, 1.0);

                let r = 0.018 + (0.042 - 0.018) * tone;
                let g = 0.017 + (0.037 - 0.017) * tone;
                let b = 0.016 + (0.034 - 0.016) * tone;

                row_rgba[x * 4] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                row_rgba[x * 4 + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                row_rgba[x * 4 + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
                row_rgba[x * 4 + 3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;

                row_h[x] = 0.55 * fine_strand + 0.28 * med_clump + 0.17 * ultra_fiber;
            }
        });

    let mut norm_rgb = vec![0_u8; W * H * 3];
    norm_rgb
        .par_chunks_mut(W * 3)
        .enumerate()
        .for_each(|(y, row_n)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(H - 1);
            for x in 0..W {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(W - 1);
                let dh_du = heights[y * W + xp] - heights[y * W + xm];
                let dh_dv = heights[yp * W + x] - heights[ym * W + x];

                let n = Vec3::new(-dh_du * 1.45, -dh_dv * 0.55, 1.0).normalize();
                row_n[x * 3] = ((0.5 + 0.5 * n.x) * 255.0).round().clamp(0.0, 255.0) as u8;
                row_n[x * 3 + 1] = ((0.5 + 0.5 * n.y) * 255.0).round().clamp(0.0, 255.0) as u8;
                row_n[x * 3 + 2] = ((0.5 + 0.5 * n.z) * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        });

    let (albedo_res, norm_res) = rayon::join(
        || encode_png_fast_rgba(&rgba, W as u32, H as u32),
        || encode_png_fast_rgb(&norm_rgb, W as u32, H as u32),
    );

    Ok((albedo_res?, norm_res?))
}

pub fn run_skin_craft(glb: &mut GlbFile) -> Result<Value, String> {
    let t0 = Instant::now();

    // 1. Compute rest world transforms & locate key anatomical landmarks
    let rest_world = glb.compute_rest_world_matrices();
    let bone_pos = |name: &str| -> Option<Vec3> {
        glb.node_index_by_name(name)
            .and_then(|i| rest_world.get(i))
            .map(|m| m.w_axis.truncate())
    };

    let p_head = bone_pos("head").unwrap_or(Vec3::new(0.0, 1.56, 0.02));
    let p_neck = bone_pos("neck_01")
        .or_else(|| bone_pos("neck"))
        .unwrap_or(Vec3::new(0.0, 1.44, 0.0));
    let p_chest = bone_pos("spine_03")
        .or_else(|| bone_pos("chest"))
        .unwrap_or(Vec3::new(0.0, 1.28, 0.01));

    let p_uarm_l = bone_pos("upperarm_l").unwrap_or(Vec3::new(0.18, 1.38, -0.01));
    let p_farm_l = bone_pos("lowerarm_l").unwrap_or(Vec3::new(0.38, 1.20, 0.0));
    let p_hand_l = bone_pos("hand_l").unwrap_or(Vec3::new(0.56, 1.02, 0.03));

    let p_uarm_r = bone_pos("upperarm_r").unwrap_or(Vec3::new(-0.18, 1.38, -0.01));
    let p_farm_r = bone_pos("lowerarm_r").unwrap_or(Vec3::new(-0.38, 1.20, 0.0));
    let p_hand_r = bone_pos("hand_r").unwrap_or(Vec3::new(-0.56, 1.02, 0.03));

    let body = find_body_mesh(glb, &rest_world)?;
    let orig_bytes = glb
        .extract_image_bytes(body.img_idx)
        .ok_or_else(|| format!("Failed to extract HeroBody image {}", body.img_idx))?;

    let base_rgba = image::load_from_memory(&orig_bytes)
        .map_err(|e| format!("Failed to decode HeroBody baseColor texture: {e}"))?
        .to_rgba8();
    let (w, h) = base_rgba.dimensions();
    let wu = w as usize;
    let hu = h as usize;
    let src_raw = base_rgba.as_raw();

    // 2. Rasterize UV -> 3D world position & normal per texel
    let attrs = rasterize_uv_to_world(
        w,
        h,
        &body.positions,
        &body.normals,
        &body.uvs,
        &body.indices,
    );

    // 3. Sample Nano Banana facial skin reference statistics on true malar cheek (excluding pink lip/ear mucosa)
    let mut face_sum = Vec3::ZERO;
    let mut face_contrast_sum = 0.0_f32;
    let mut face_count = 0_u32;

    let mut body_skin_sum = Vec3::ZERO;
    let mut body_skin_count = 0_u32;

    for y in (1..hu.saturating_sub(1)).step_by(2) {
        let row_off = y * wu;
        for x in (1..wu.saturating_sub(1)).step_by(2) {
            let idx = row_off + x;
            let a = &attrs[idx];
            if a.valid != 1 {
                continue;
            }
            let pos = Vec3::from(a.pos);
            let px4 = idx * 4;
            let r = src_raw[px4] as f32 * (1.0 / 255.0);
            let g = src_raw[px4 + 1] as f32 * (1.0 / 255.0);
            let b = src_raw[px4 + 2] as f32 * (1.0 / 255.0);
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

            // True malar cheek zone: avoid pink vermilion lip mucosa by requiring warm golden ratio (g >= b && r - g < 0.23)
            if pos.y > p_head.y + 0.004
                && pos.y < p_head.y + 0.058
                && pos.z > p_head.z + 0.052
                && pos.x.abs() > 0.024
                && pos.x.abs() < 0.056
                && luma > 0.28
                && luma < 0.76
                && g >= b
                && (r - g) < 0.23
            {
                face_sum += Vec3::new(r, g, b);
                let l_right = 0.2126 * (src_raw[px4 + 4] as f32 / 255.0)
                    + 0.7152 * (src_raw[px4 + 5] as f32 / 255.0)
                    + 0.0722 * (src_raw[px4 + 6] as f32 / 255.0);
                face_contrast_sum += (luma - l_right).abs();
                face_count += 1;
            } else if pos.y > p_chest.y - 0.03
                && pos.y < p_neck.y - 0.03
                && pos.z > 0.04
                && pos.x.abs() < 0.085
                && luma > 0.20
                && luma < 0.85
            {
                body_skin_sum += Vec3::new(r, g, b);
                body_skin_count += 1;
            }
        }
    }

    let face_mean = if face_count >= 24 {
        face_sum / (face_count as f32)
    } else if body_skin_count >= 24 {
        body_skin_sum / (body_skin_count as f32)
    } else {
        Vec3::new(0.63, 0.45, 0.32)
    };
    let face_micro_contrast = if face_count >= 24 {
        face_contrast_sum / (face_count as f32)
    } else {
        0.020
    };
    let body_mean = if body_skin_count >= 24 {
        body_skin_sum / (body_skin_count as f32)
    } else {
        face_mean
    };
    let body_mean_luma = (0.2126 * body_mean.x + 0.7152 * body_mean.y + 0.0722 * body_mean.z)
        .max(0.12);
    let face_mean_luma = (0.2126 * face_mean.x + 0.7152 * face_mean.y + 0.0722 * face_mean.z)
        .max(0.12);

    // 4. Parallel rayon per-row synthesis of upgraded 2K skin albedo + height field
    let mut out_albedo = vec![0_u8; wu * hu * 4];
    let mut height_field = vec![0.0_f32; wu * hu];

    out_albedo
        .par_chunks_mut(wu * 4)
        .zip(height_field.par_chunks_mut(wu))
        .enumerate()
        .for_each(|(y, (row_rgba, row_h))| {
            let row_off = y * wu;
            for x in 0..wu {
                let idx = row_off + x;
                let px4 = idx * 4;
                let r0 = src_raw[px4] as f32 * (1.0 / 255.0);
                let g0 = src_raw[px4 + 1] as f32 * (1.0 / 255.0);
                let b0 = src_raw[px4 + 2] as f32 * (1.0 / 255.0);
                let a0 = src_raw[px4 + 3];

                let attr = &attrs[idx];
                if attr.valid == 0 {
                    row_rgba[x * 4] = src_raw[px4];
                    row_rgba[x * 4 + 1] = src_raw[px4 + 1];
                    row_rgba[x * 4 + 2] = src_raw[px4 + 2];
                    row_rgba[x * 4 + 3] = a0;
                    row_h[x] = 0.0;
                    continue;
                }

                let pos = Vec3::from(attr.pos);
                let nrm = Vec3::from(attr.nrm);

                // Face protection mask: 1.0 on front projected face, 2.2 cm smooth feather across jaw/ear/neck
                let fy = smoothstep(p_head.y - 0.065 - 0.022, p_head.y - 0.065, pos.y)
                    * (1.0 - smoothstep(p_head.y + 0.115, p_head.y + 0.145, pos.y));
                let fz = smoothstep(p_head.z + 0.015 - 0.022, p_head.z + 0.015, pos.z);
                let fx = 1.0 - smoothstep(0.082, 0.082 + 0.022, pos.x.abs());
                let face_keep = (fy * fz * fx).clamp(0.0, 1.0);
                let blend = 1.0 - face_keep;

                // Broad, Nyquist-safe 2.2–2.8 cm organic anatomical satin undulation (15x below Nyquist: ZERO dots/pits!)
                let broad_satin_h = noise3(pos * 35.0) * 0.08;

                if blend <= 1e-4 {
                    row_rgba[x * 4] = src_raw[px4];
                    row_rgba[x * 4 + 1] = src_raw[px4 + 1];
                    row_rgba[x * 4 + 2] = src_raw[px4 + 2];
                    row_rgba[x * 4 + 3] = a0;
                    row_h[x] = broad_satin_h * 0.35;
                    continue;
                }

                let mut rgb = Vec3::new(r0, g0, b0);
                let mut orig_luma = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0;

                // Heal dark MakeHuman base-texture smudge on side-neck below the ear/jaw angle
                if pos.y > p_neck.y - 0.04
                    && pos.y < p_head.y - 0.032
                    && pos.z < p_head.z + 0.025
                    && pos.x.abs() > 0.035
                    && orig_luma < body_mean_luma * 0.86
                {
                    let neck_heal_zone = smoothstep(p_neck.y - 0.04, p_neck.y - 0.022, pos.y)
                        * (1.0 - smoothstep(p_head.y - 0.046, p_head.y - 0.032, pos.y))
                        * (1.0 - smoothstep(p_head.z + 0.008, p_head.z + 0.025, pos.z))
                        * smoothstep(0.035, 0.046, pos.x.abs());
                    let deficit = ((body_mean_luma * 0.86 - orig_luma) / (body_mean_luma * 0.30))
                        .clamp(0.0, 1.0);
                    let heal_t = (neck_heal_zone * smoothstep(0.0, 1.0, deficit) * blend)
                        .clamp(0.0, 1.0);
                    rgb = rgb.lerp(body_mean * 0.96, heal_t);
                    orig_luma = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
                }

                // Protect non-skin dark pixels if any share the body atlas
                let skin_likelihood =
                    smoothstep(0.11, 0.22, orig_luma) * smoothstep(-0.02, 0.035, rgb.x - rgb.z);
                let eff_blend = blend * skin_likelihood;

                // A. Preserve base_rgb's warm golden-brown hue (fit_face.py cheek anchor) with <= 4.5% gentle warmth harmonization
                let local_shade = (orig_luma / body_mean_luma).clamp(0.65, 1.35);
                let golden_anchor = face_mean
                    * (0.35 + 0.65 * local_shade)
                    * (body_mean_luma / face_mean_luma).clamp(0.92, 1.06);
                rgb = rgb.lerp(golden_anchor, 0.045 * eff_blend);

                // Warm bronze AO tint helper (deepens golden-amber shadow warmth without greying or pink-shifting)
                let apply_bronze_ao = |c: Vec3, ao: f32| -> Vec3 {
                    let s = ao.clamp(0.0, 0.25);
                    Vec3::new(c.x * (1.0 - 0.82 * s), c.y * (1.0 - 0.96 * s), c.z * (1.0 - 1.12 * s))
                };

                // Ear concha / antihelix warm golden-amber AO & subtle cartilage warmth
                if pos.y > p_head.y - 0.025
                    && pos.y < p_head.y + 0.085
                    && pos.x.abs() > 0.082
                    && pos.x.abs() < 0.130
                {
                    let ear_w = smoothstep(0.082, 0.094, pos.x.abs())
                        * (1.0 - smoothstep(0.115, 0.130, pos.x.abs()))
                        * smoothstep(p_head.y - 0.025, p_head.y - 0.005, pos.y)
                        * (1.0 - smoothstep(p_head.y + 0.065, p_head.y + 0.085, pos.y));
                    let concha_bowl = (-(((pos.x.abs() - 0.096) / 0.009).powi(2))
                        - (((pos.y - (p_head.y + 0.022)) / 0.018).powi(2)))
                    .exp();
                    rgb = apply_bronze_ao(rgb, 0.055 * concha_bowl * ear_w * eff_blend);
                    rgb += Vec3::new(0.012, 0.006, -0.002) * (ear_w * eff_blend);
                }

                // Sternocleidomastoid V-tendons & clavicular/suprasternal hollow around p_neck
                if pos.y > p_neck.y - 0.090 && pos.y < p_neck.y + 0.065 && pos.z > -0.01 {
                    let ny = (pos.y - p_neck.y) / 0.065;
                    let suprasternal_hollow = (-((pos.x / 0.018).powi(2))
                        - (((pos.y - (p_neck.y - 0.046)) / 0.020).powi(2)))
                    .exp()
                        * smoothstep(0.02, 0.065, pos.z);
                    let scm_x = 0.018 + 0.028 * (ny + 0.65).clamp(0.0, 1.4);
                    let scm_v_tendon = (-(((pos.x.abs() - scm_x) / 0.010).powi(2))).exp()
                        * (1.0 - ny.abs().min(1.0))
                        * smoothstep(0.01, 0.055, pos.z);
                    rgb = apply_bronze_ao(
                        rgb,
                        (0.052 * suprasternal_hollow + 0.026 * scm_v_tendon) * eff_blend,
                    );
                }

                // Crisp central sternal cleavage shadow at |x| < 0.018 in the open V-neck & lower pectoral contour
                if pos.z > 0.035 && pos.y > p_chest.y - 0.09 && pos.y < p_neck.y - 0.025 {
                    let sternum_cleavage = (-((pos.x / 0.014).powi(2))).exp()
                        * smoothstep(p_chest.y - 0.04, p_chest.y + 0.01, pos.y)
                        * (1.0 - smoothstep(p_neck.y - 0.055, p_neck.y - 0.028, pos.y))
                        * smoothstep(0.04, 0.08, pos.z);
                    let pec_crease_y = p_chest.y - 0.052 + 0.12 * (pos.x.abs() - 0.055).powi(2);
                    let pec_fold = (-(((pos.y - pec_crease_y) / 0.014).powi(2))).exp()
                        * smoothstep(0.016, 0.038, pos.x.abs())
                        * (1.0 - smoothstep(0.095, 0.130, pos.x.abs()))
                        * smoothstep(0.04, 0.08, pos.z);
                    rgb = apply_bronze_ao(
                        rgb,
                        (0.050 * sternum_cleavage + 0.038 * pec_fold) * eff_blend,
                    );
                }

                // Smooth deltoid-bicep & forearm brachioradialis athletic contour (100% clean, hair-free arms & hands)
                let (ua, fa, ha) = if pos.x >= 0.0 {
                    (p_uarm_l, p_farm_l, p_hand_l)
                } else {
                    (p_uarm_r, p_farm_r, p_hand_r)
                };
                let (t_upper, d_upper, _) = segment_proj(pos, ua, fa);
                if d_upper < 0.085 && t_upper > 0.06 && t_upper < 0.94 {
                    let deltoid_bicep_groove = (-((nrm.z.abs() - 0.24).powi(2) / 0.055)).exp()
                        * (t_upper * std::f32::consts::PI).sin();
                    rgb = apply_bronze_ao(rgb, 0.028 * deltoid_bicep_groove * eff_blend);
                }
                let (t_fore, d_fore, _) = segment_proj(pos, fa, ha);
                if d_fore < 0.065 && t_fore > 0.06 && t_fore < 0.88 {
                    let brachioradialis = (-((nrm.z - 0.28).powi(2) / 0.05)).exp()
                        * smoothstep(0.06, 0.22, t_fore)
                        * (1.0 - smoothstep(0.62, 0.86, t_fore));
                    rgb = apply_bronze_ao(rgb, 0.022 * brachioradialis * eff_blend);
                }

                // B. Silky-smooth low-frequency 2.2 cm organic skin warmth (ZERO high-frequency cellular pores or pitting!)
                let smooth_lowfreq_variation = noise3(pos * 45.0);
                let micro_mod = 1.0 + 0.008 * smooth_lowfreq_variation * eff_blend;
                rgb *= micro_mod;

                // C. Band-limited, soft, natural light chest hair strictly inside the open V-neck (ZERO normal pitting, ZERO forearm hair)
                if pos.z > 0.035
                    && pos.y > p_chest.y - 0.055
                    && pos.y < p_neck.y - 0.032
                    && pos.x.abs() > 0.0015
                    && pos.x.abs() < 0.085
                {
                    let ax = pos.x.abs();
                    let z_fade = smoothstep(0.035, 0.068, pos.z) * smoothstep(0.18, 0.52, nrm.z);
                    let y_top_fade = 1.0 - smoothstep(p_neck.y - 0.048, p_neck.y - 0.032, pos.y);
                    let y_bot_fade = smoothstep(p_chest.y - 0.055, p_chest.y - 0.020, pos.y);

                    let medial_pec_x =
                        smoothstep(0.002, 0.016, ax) * (1.0 - smoothstep(0.052, 0.085, ax));
                    let sternal_bridge =
                        smoothstep(0.0015, 0.006, ax) * (-((ax / 0.016).powi(2))).exp() * 0.52;
                    let x_env = (medial_pec_x + sternal_bridge).min(1.0);

                    let chest_env = (z_fade * y_top_fade * y_bot_fade * x_env).clamp(0.0, 1.0);

                    if chest_env > 1e-3 {
                        let theta = 0.24 + 0.30 * smoothstep(0.006, 0.055, ax);
                        let (st, ct) = theta.sin_cos();
                        let curl = fbm3(pos * 55.0) * 0.0032;
                        let dy = pos.y - (p_chest.y + 0.022);

                        let u_along = ax * st - dy * ct + curl;
                        let v_across = ax * ct + dy * st + curl * 1.35;

                        // Nyquist-safe 2.4 mm soft wisps (v_across * 420.0, u_along * 55.0 — zero Moiré dots!)
                        let across_wave = noise3(Vec3::new(
                            u_along * 55.0,
                            v_across * 420.0,
                            pos.z * 110.0,
                        ));
                        let wisp_taper = 0.5
                            + 0.5
                                * noise3(Vec3::new(
                                    u_along * 38.0 + 7.3,
                                    v_across * 135.0,
                                    pos.z * 75.0,
                                ));
                        let follicle_clump = 0.76 + 0.24 * (0.5 + 0.5 * noise3(pos * 65.0));
                        let strand_signal =
                            (0.5 + 0.5 * across_wave) * (0.58 + 0.42 * wisp_taper) * follicle_clump;

                        if strand_signal > 0.54 {
                            let strand_mask = smoothstep(0.54, 0.75, strand_signal);
                            let opacity =
                                (0.28 * chest_env * strand_mask * eff_blend).clamp(0.0, 0.28);
                            let soft_chest_hair =
                                Vec3::new(rgb.x * 0.28, rgb.y * 0.24, rgb.z * 0.20);
                            rgb = rgb.lerp(soft_chest_hair, opacity);
                        }
                    }
                }

                // Pure broad satin height (hair_height = 0.0, zero high-frequency pore cells -> zero craters!)
                let skin_h = broad_satin_h * (face_keep * 0.35 + eff_blend);

                row_rgba[x * 4] = (rgb.x.clamp(0.0, 1.0) * 255.0).round() as u8;
                row_rgba[x * 4 + 1] = (rgb.y.clamp(0.0, 1.0) * 255.0).round() as u8;
                row_rgba[x * 4 + 2] = (rgb.z.clamp(0.0, 1.0) * 255.0).round() as u8;
                row_rgba[x * 4 + 3] = a0;
                row_h[x] = skin_h;
            }
        });

    // Silky-smooth satin tangent-space 2K normal map synthesis (mean_normal_b > 0.9994, ZERO craters)
    let mut out_normal = vec![0_u8; wu * hu * 3];
    let normal_strength = 0.10_f32;

    let blue_sum: u64 = out_normal
        .par_chunks_mut(wu * 3)
        .enumerate()
        .map(|(y, row_n)| {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(hu - 1);
            let mut row_b_sum = 0_u64;

            for x in 0..wu {
                let idx = y * wu + x;
                if attrs[idx].valid == 0 {
                    row_n[x * 3] = 128;
                    row_n[x * 3 + 1] = 128;
                    row_n[x * 3 + 2] = 255;
                    row_b_sum += 255;
                    continue;
                }

                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(wu - 1);

                let hc = height_field[idx];
                let hl = if attrs[y * wu + xm].valid != 0 {
                    height_field[y * wu + xm]
                } else {
                    hc
                };
                let hr = if attrs[y * wu + xp].valid != 0 {
                    height_field[y * wu + xp]
                } else {
                    hc
                };
                let hu_v = if attrs[ym * wu + x].valid != 0 {
                    height_field[ym * wu + x]
                } else {
                    hc
                };
                let hd_v = if attrs[yp * wu + x].valid != 0 {
                    height_field[yp * wu + x]
                } else {
                    hc
                };

                let dx = (hr - hl) * normal_strength;
                let dy = (hd_v - hu_v) * normal_strength;
                let n = Vec3::new(-dx, -dy, 1.0).normalize();

                let nr = ((0.5 + 0.5 * n.x) * 255.0).round().clamp(0.0, 255.0) as u8;
                let ng = ((0.5 + 0.5 * n.y) * 255.0).round().clamp(0.0, 255.0) as u8;
                let nb = ((0.5 + 0.5 * n.z) * 255.0).round().clamp(0.0, 255.0) as u8;

                row_n[x * 3] = nr;
                row_n[x * 3 + 1] = ng;
                row_n[x * 3 + 2] = nb;
                row_b_sum += nb as u64;
            }
            row_b_sum
        })
        .sum();

    let mean_normal_b = (blue_sum as f64) / ((wu * hu) as f64 * 255.0);

    // Concurrent fast PNG encoding for 2K skin albedo & 2K skin micro-normal
    let (skin_albedo_res, skin_norm_res) = rayon::join(
        || encode_png_fast_rgba(&out_albedo, w, h),
        || encode_png_fast_rgb(&out_normal, w, h),
    );
    let skin_albedo_png = skin_albedo_res?;
    let skin_normal_png = skin_norm_res?;

    glb.replace_image_bytes(body.img_idx, skin_albedo_png, "image/png");
    let norm_tex_idx = glb.append_image_and_texture("HeroSkinMicroNormal_2K", skin_normal_png);

    if let Some(mats) = glb.json.get_mut("materials").and_then(Value::as_array_mut) {
        if let Some(body_mat) = mats.get_mut(body.mat_idx) {
            body_mat["normalTexture"] = json!({
                "index": norm_tex_idx,
                "scale": 0.10
            });
            if !body_mat
                .get("pbrMetallicRoughness")
                .map_or(false, Value::is_object)
            {
                body_mat["pbrMetallicRoughness"] = json!({});
            }
            body_mat["pbrMetallicRoughness"]["roughnessFactor"] = json!(0.45);
        }
    }

    // 5. High-realism layered hair strand albedo+alpha & strand normal map (`HeroLayeredStrands`)
    let layered_hair_mat_indices: Vec<usize> = glb
        .json
        .get("materials")
        .and_then(Value::as_array)
        .map(|mats| {
            mats.iter()
                .enumerate()
                .filter_map(|(i, m)| {
                    let name = m.get("name").and_then(Value::as_str).unwrap_or("");
                    if name.contains("HeroLayeredStrands") {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let mut layered_hair_upgraded = false;
    if !layered_hair_mat_indices.is_empty() {
        let (hair_albedo_png, hair_norm_png) = synthesize_layered_hair_textures()?;
        let hair_albedo_tex =
            glb.append_image_and_texture("HeroLayeredStrands_Albedo_512", hair_albedo_png);
        let hair_norm_tex =
            glb.append_image_and_texture("HeroLayeredStrands_Normal_512", hair_norm_png);

        if let Some(mats) = glb.json.get_mut("materials").and_then(Value::as_array_mut) {
            for mi in layered_hair_mat_indices {
                if let Some(mat) = mats.get_mut(mi) {
                    if !mat.get("pbrMetallicRoughness").map_or(false, Value::is_object) {
                        mat["pbrMetallicRoughness"] = json!({});
                    }
                    mat["pbrMetallicRoughness"]["baseColorTexture"] = json!({
                        "index": hair_albedo_tex
                    });
                    mat["pbrMetallicRoughness"]["baseColorFactor"] = json!([1.0, 1.0, 1.0, 1.0]);
                    mat["pbrMetallicRoughness"]["roughnessFactor"] = json!(0.62);
                    mat["pbrMetallicRoughness"]["metallicFactor"] = json!(0.0);
                    mat["normalTexture"] = json!({
                        "index": hair_norm_tex,
                        "scale": 0.25
                    });
                    if let Some(obj) = mat.as_object_mut() {
                        obj.remove("alphaCutoff");
                    }
                    mat["alphaMode"] = json!("BLEND");
                    mat["doubleSided"] = json!(true);
                }
            }
        }
        layered_hair_upgraded = true;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(json!({
        "body_mesh": body.mesh_name,
        "resolution": [w, h],
        "face_reference_samples": face_count,
        "face_reference_rgb": [face_mean.x, face_mean.y, face_mean.z],
        "face_micro_contrast": face_micro_contrast,
        "skin_normal_texture_index": norm_tex_idx,
        "skin_normal_mean_b": mean_normal_b,
        "layered_hair_upgraded": layered_hair_upgraded,
        "elapsed_ms": elapsed_ms
    }))
}
