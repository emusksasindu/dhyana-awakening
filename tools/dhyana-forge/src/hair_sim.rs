use std::f32::consts::TAU;
use std::time::Instant;

use glam::{EulerRot, Mat4, Quat, Vec3};
use serde_json::{json, Map, Value};

use crate::glb::GlbFile;

#[derive(Clone)]
struct Vec3Track {
    times: Vec<f32>,
    values: Vec<Vec3>,
    cubic: bool,
    step: bool,
}

impl Vec3Track {
    fn sample(&self, t: f32) -> Vec3 {
        let n = self.times.len();
        if n == 0 || self.values.is_empty() {
            return Vec3::ZERO;
        }
        let val_at = |i: usize| -> Vec3 {
            if self.cubic {
                self.values[i * 3 + 1]
            } else {
                self.values[i]
            }
        };
        if n == 1 || t <= self.times[0] {
            return val_at(0);
        }
        if t >= self.times[n - 1] {
            return val_at(n - 1);
        }
        let idx = self.times.partition_point(|&tk| tk <= t);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(n - 1);
        if self.step || i0 == i1 {
            return val_at(i0);
        }
        let dt = (self.times[i1] - self.times[i0]).max(1e-6);
        let alpha = ((t - self.times[i0]) / dt).clamp(0.0, 1.0);
        val_at(i0).lerp(val_at(i1), alpha)
    }
}

#[derive(Clone)]
struct QuatTrack {
    times: Vec<f32>,
    values: Vec<Quat>,
    cubic: bool,
    step: bool,
}

impl QuatTrack {
    fn sample(&self, t: f32) -> Quat {
        let n = self.times.len();
        if n == 0 || self.values.is_empty() {
            return Quat::IDENTITY;
        }
        let val_at = |i: usize| -> Quat {
            if self.cubic {
                self.values[i * 3 + 1]
            } else {
                self.values[i]
            }
        };
        if n == 1 || t <= self.times[0] {
            return val_at(0);
        }
        if t >= self.times[n - 1] {
            return val_at(n - 1);
        }
        let idx = self.times.partition_point(|&tk| tk <= t);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(n - 1);
        if self.step || i0 == i1 {
            return val_at(i0);
        }
        let dt = (self.times[i1] - self.times[i0]).max(1e-6);
        let alpha = ((t - self.times[i0]) / dt).clamp(0.0, 1.0);
        let q0 = val_at(i0);
        let mut q1 = val_at(i1);
        if q0.dot(q1) < 0.0 {
            q1 = -q1;
        }
        q0.slerp(q1, alpha).normalize()
    }
}

struct HairBoneSpec {
    node_idx: usize,
    rest_rot: Quat,
    omega_0: f32,
    zeta: f32,
    inertia_gain: f32,
    ang_gain: f32,
    breeze_amp: (f32, f32),
    bone_order: usize,
}

#[inline(always)]
fn breeze_harmonics(t: f32, duration: f32, bi: usize, amp: (f32, f32)) -> (f32, f32, f32) {
    let bf = bi as f32;
    let w1 = TAU * t / duration;
    let w2 = TAU * 2.0 * t / duration;

    let pitch = amp.0
        * ((w1 + 0.72 + bf * 1.15).sin() + 0.5 * (w2 + 1.94 + bf * 0.83).sin())
        + 0.016; // gentle outward float above brow
    let roll =
        amp.1 * ((w1 + 2.13 + bf * 1.37).sin() + 0.5 * (w2 + 0.41 + bf * 1.09).sin());
    let yaw = (amp.1 * 0.55) * (w1 + 1.31 + bf * 0.95).sin();
    (pitch, yaw, roll)
}

/// Asymmetric soft-knee skull collision clamp:
/// lifts outward freely up to `+0.38 rad` (`+22°`), compresses inward at most `-0.07 rad` (`-4°`).
#[inline(always)]
fn clamp_skull_pitch(pitch_x: f32, vel_x: &mut f32) -> f32 {
    const MIN_INWARD: f32 = -0.07;
    const MAX_OUTWARD: f32 = 0.38;

    if pitch_x < -0.035 {
        // Smooth cushion compression approaching -0.07 rad
        let excess = (-0.035 - pitch_x) / 0.035;
        let clamped = (-0.035 - 0.035 * excess.tanh()).max(MIN_INWARD);
        if clamped <= -0.066 && *vel_x < 0.0 {
            *vel_x *= -0.22;
        }
        clamped
    } else if pitch_x > 0.28 {
        let excess = (pitch_x - 0.28) / 0.10;
        let clamped = (0.28 + 0.10 * excess.tanh()).min(MAX_OUTWARD);
        if clamped >= 0.372 && *vel_x > 0.0 {
            *vel_x *= -0.15;
        }
        clamped
    } else {
        pitch_x
    }
}

pub fn run_hair_sim(glb: &mut GlbFile) -> Result<Value, String> {
    let t0 = Instant::now();

    // 1. Locate `head` and all `hair_*` spring bones
    let Some(head_idx) = glb.node_index_by_name("head") else {
        return Ok(json!({
            "simulated_bones": 0,
            "clips_updated": 0,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
        }));
    };

    let parents = glb.parent_map();
    let hair_nodes: Vec<(usize, String)> = glb
        .json
        .get("nodes")
        .and_then(Value::as_array)
        .map(|nodes| {
            nodes
                .iter()
                .enumerate()
                .filter_map(|(idx, node)| {
                    let name = node.get("name").and_then(Value::as_str)?;
                    if !name.starts_with("hair_") {
                        return None;
                    }
                    // Verify node is parented under `head` (directly or via sub-chain)
                    let mut cur = parents.get(idx).copied().flatten();
                    let mut under_head = false;
                    let mut guard = 0;
                    while let Some(p) = cur {
                        if p == head_idx {
                            under_head = true;
                            break;
                        }
                        cur = parents.get(p).copied().flatten();
                        guard += 1;
                        if guard > nodes.len() {
                            break;
                        }
                    }
                    if under_head {
                        Some((idx, name.to_string()))
                    } else {
                        None
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    if hair_nodes.is_empty() {
        return Ok(json!({
            "simulated_bones": 0,
            "clips_updated": 0,
            "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0
        }));
    }

    // 2. Precompute ancestor chain from root down to `head_idx` and rest local TRS
    let mut head_chain = Vec::new();
    let mut cur = Some(head_idx);
    let mut guard = 0;
    while let Some(n_idx) = cur {
        head_chain.push(n_idx);
        cur = parents.get(n_idx).copied().flatten();
        guard += 1;
        if guard > parents.len() + 1 {
            break;
        }
    }
    head_chain.reverse();

    let chain_rest: Vec<(usize, Vec3, Quat, Vec3)> = head_chain
        .iter()
        .map(|&ni| {
            let (t, r, s) = glb.node_local_transform(ni);
            (ni, t, r.normalize(), s)
        })
        .collect();

    // 3. Assign distinct natural physical properties per hair bone
    let hair_specs: Vec<HairBoneSpec> = hair_nodes
        .iter()
        .enumerate()
        .map(|(bi, (node_idx, _name))| {
            let (_t, rest_r, _s) = glb.node_local_transform(*node_idx);
            let bf = bi as f32;
            HairBoneSpec {
                node_idx: *node_idx,
                rest_rot: rest_r.normalize(),
                omega_0: 13.5 + 1.6 * bf,
                zeta: 0.34 + 0.03 * bf,
                inertia_gain: 0.055,
                ang_gain: 0.16,
                breeze_amp: (0.055, 0.040),
                bone_order: bi,
            }
        })
        .collect();

    let num_anims = glb
        .json
        .get("animations")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);

    let mut clips_updated = 0_usize;
    let mut peak_deflection_deg_per_clip = Map::new();

    // 4. Simulate 60Hz+ sub-stepped spring-damper physics across every animation clip
    for anim_idx in 0..num_anims {
        let (clip_name, duration, is_loop, t_tracks, r_tracks, s_tracks) = {
            let anim = &glb.json["animations"][anim_idx];
            let clip_name = anim
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("Clip_{anim_idx}"));

            let name_low = clip_name.to_lowercase();
            let is_loop = name_low.contains("idle")
                || name_low.contains("run")
                || name_low.contains("meditate")
                || name_low.contains("walk")
                || name_low.contains("loop");

            let empty_arr = Vec::new();
            let samplers = anim
                .get("samplers")
                .and_then(Value::as_array)
                .unwrap_or(&empty_arr);
            let channels = anim
                .get("channels")
                .and_then(Value::as_array)
                .unwrap_or(&empty_arr);

            let mut max_time = 0.0_f32;
            for samp in samplers {
                if let Some(in_acc) = samp.get("input").and_then(Value::as_u64) {
                    for &tk in &glb.read_scalar_f32(in_acc as usize) {
                        if tk > max_time {
                            max_time = tk;
                        }
                    }
                }
            }
            let duration = if max_time > 0.05 { max_time } else { 1.5 };

            let mut t_tracks: Vec<Option<Vec3Track>> = vec![None; chain_rest.len()];
            let mut r_tracks: Vec<Option<QuatTrack>> = vec![None; chain_rest.len()];
            let mut s_tracks: Vec<Option<Vec3Track>> = vec![None; chain_rest.len()];

            for ch in channels {
                let Some(samp_idx) = ch.get("sampler").and_then(Value::as_u64) else {
                    continue;
                };
                let Some(target) = ch.get("target") else {
                    continue;
                };
                let Some(target_node) = target.get("node").and_then(Value::as_u64) else {
                    continue;
                };
                let Some(path) = target.get("path").and_then(Value::as_str) else {
                    continue;
                };

                let target_node = target_node as usize;
                let Some(chain_pos) = chain_rest.iter().position(|(ni, _, _, _)| *ni == target_node)
                else {
                    continue;
                };
                let Some(samp) = samplers.get(samp_idx as usize) else {
                    continue;
                };
                let Some(in_acc) = samp.get("input").and_then(Value::as_u64) else {
                    continue;
                };
                let Some(out_acc) = samp.get("output").and_then(Value::as_u64) else {
                    continue;
                };

                let interp = samp
                    .get("interpolation")
                    .and_then(Value::as_str)
                    .unwrap_or("LINEAR");
                let cubic = interp == "CUBICSPLINE";
                let step = interp == "STEP";

                let times = glb.read_scalar_f32(in_acc as usize);
                if times.is_empty() {
                    continue;
                }

                match path {
                    "translation" => {
                        let raw = glb.read_vec3_f32(out_acc as usize);
                        let expected = if cubic { times.len() * 3 } else { times.len() };
                        if raw.len() >= expected {
                            t_tracks[chain_pos] = Some(Vec3Track {
                                times,
                                values: raw.into_iter().map(Vec3::from).collect(),
                                cubic,
                                step,
                            });
                        }
                    }
                    "rotation" => {
                        let raw = glb.read_vec4_f32(out_acc as usize);
                        let expected = if cubic { times.len() * 3 } else { times.len() };
                        if raw.len() >= expected {
                            r_tracks[chain_pos] = Some(QuatTrack {
                                times,
                                values: raw
                                    .into_iter()
                                    .map(|v| Quat::from_array(v).normalize())
                                    .collect(),
                                cubic,
                                step,
                            });
                        }
                    }
                    "scale" => {
                        let raw = glb.read_vec3_f32(out_acc as usize);
                        let expected = if cubic { times.len() * 3 } else { times.len() };
                        if raw.len() >= expected {
                            s_tracks[chain_pos] = Some(Vec3Track {
                                times,
                                values: raw.into_iter().map(Vec3::from).collect(),
                                cubic,
                                step,
                            });
                        }
                    }
                    _ => {}
                }
            }

            (clip_name, duration, is_loop, t_tracks, r_tracks, s_tracks)
        };

        let n_steps = ((duration * 30.0).round() as usize).clamp(16, 90);
        let dt = duration / ((n_steps - 1) as f32);
        let times: Vec<f32> = (0..n_steps)
            .map(|k| duration * (k as f32) / ((n_steps - 1) as f32))
            .collect();

        // Evaluate head world position & world rotation at each sample timestamp
        let mut p_head = Vec::with_capacity(n_steps);
        let mut q_head = Vec::with_capacity(n_steps);

        for &tk in &times {
            let mut world_m = Mat4::IDENTITY;
            for (ci, &(_ni, rest_t, rest_r, rest_s)) in chain_rest.iter().enumerate() {
                let loc_t = t_tracks[ci].as_ref().map_or(rest_t, |tr| tr.sample(tk));
                let loc_r = r_tracks[ci].as_ref().map_or(rest_r, |tr| tr.sample(tk));
                let loc_s = s_tracks[ci].as_ref().map_or(rest_s, |tr| tr.sample(tk));
                world_m *= Mat4::from_scale_rotation_translation(loc_s, loc_r, loc_t);
            }
            let (_ws, wr, wt) = world_m.to_scale_rotation_translation();
            p_head.push(wt);
            q_head.push(wr.normalize());
        }

        // Compute head world linear acceleration (clamped [-32, 32] m/s^2) & head local angular acceleration
        let period_len = n_steps - 1;
        let mut a_head_local = vec![Vec3::ZERO; n_steps];
        let mut alpha_head_local = vec![Vec3::ZERO; n_steps];

        for k in 0..n_steps {
            let (prev, cur_i, next) = if is_loop {
                let km = k % period_len;
                (
                    (km + period_len - 1) % period_len,
                    km,
                    (km + 1) % period_len,
                )
            } else {
                (k.saturating_sub(1), k, (k + 1).min(n_steps - 1))
            };

            let a_world = ((p_head[next] - 2.0 * p_head[cur_i] + p_head[prev]) / (dt * dt))
                .clamp(Vec3::splat(-32.0), Vec3::splat(32.0));
            a_head_local[k] = q_head[cur_i].inverse() * a_world;

            let mut dq_prev = q_head[prev].inverse() * q_head[cur_i];
            if dq_prev.w < 0.0 {
                dq_prev = -dq_prev;
            }
            let mut dq_next = q_head[cur_i].inverse() * q_head[next];
            if dq_next.w < 0.0 {
                dq_next = -dq_next;
            }
            let omega_prev = dq_prev.to_scaled_axis() / dt;
            let omega_next = dq_next.to_scaled_axis() / dt;
            alpha_head_local[k] = ((omega_next - omega_prev) / dt)
                .clamp(Vec3::splat(-65.0), Vec3::splat(65.0));
        }

        let time_acc = glb.append_f32_accessor(&times, "SCALAR", true);
        let mut clip_peak_deg = 0.0_f32;

        for spec in &hair_specs {
            let mut pitch_x = 0.015_f32;
            let mut yaw_y = 0.0_f32;
            let mut roll_z = 0.0_f32;
            let mut vel_x = 0.0_f32;
            let mut vel_y = 0.0_f32;
            let mut vel_z = 0.0_f32;

            let sub_steps = 4_usize;
            let sub_dt = dt / (sub_steps as f32);
            let total_passes = if is_loop { 4 } else { 1 };
            let sim_frames = if is_loop { period_len } else { n_steps };

            let mut recorded_quats = vec![spec.rest_rot; n_steps];

            for pass in 0..total_passes {
                let record = pass + 1 == total_passes;
                let mut prev_q = spec.rest_rot;

                for k in 0..sim_frames {
                    if record {
                        let deflect_rad = (pitch_x * pitch_x
                            + (yaw_y * 0.35).powi(2)
                            + roll_z * roll_z)
                            .sqrt();
                        let deflect_deg = deflect_rad.to_degrees();
                        if deflect_deg > clip_peak_deg {
                            clip_peak_deg = deflect_deg;
                        }

                        let q_deflect =
                            Quat::from_euler(EulerRot::XYZ, pitch_x, yaw_y * 0.35, roll_z);
                        let mut q = (spec.rest_rot * q_deflect).normalize();
                        if k > 0 && prev_q.dot(q) < 0.0 {
                            q = -q;
                        }
                        prev_q = q;
                        recorded_quats[k] = q;
                    }

                    // Advance spring-damper ODE by 4 sub-steps across [t_k, t_{k+1}]
                    let next_k = if is_loop {
                        (k + 1) % period_len
                    } else {
                        (k + 1).min(n_steps - 1)
                    };

                    for s in 0..sub_steps {
                        let frac = (s as f32) / (sub_steps as f32);
                        let t_sub = times[k] + frac * dt;
                        let a_loc = a_head_local[k].lerp(a_head_local[next_k], frac);
                        let alpha_loc = alpha_head_local[k].lerp(alpha_head_local[next_k], frac);

                        let inertia_pitch = (-a_loc.z * 0.85 - a_loc.y * 0.45) * spec.inertia_gain
                            - alpha_loc.x * spec.ang_gain;
                        let inertia_roll =
                            (-a_loc.x * 0.85) * spec.inertia_gain - alpha_loc.z * spec.ang_gain;
                        let inertia_yaw =
                            (-a_loc.x * 0.35) * spec.inertia_gain - alpha_loc.y * spec.ang_gain;

                        let (breeze_p, breeze_y, breeze_r) =
                            breeze_harmonics(t_sub, duration, spec.bone_order, spec.breeze_amp);

                        let drive_x = (inertia_pitch + breeze_p).clamp(-0.07, 0.38);
                        let drive_y = (inertia_yaw + breeze_y).clamp(-0.24, 0.24);
                        let drive_z = (inertia_roll + breeze_r).clamp(-0.32, 0.32);

                        let w2 = spec.omega_0 * spec.omega_0;
                        let damp = 2.0 * spec.zeta * spec.omega_0;

                        let acc_x = w2 * (drive_x - pitch_x) - damp * vel_x;
                        vel_x += acc_x * sub_dt;
                        pitch_x += vel_x * sub_dt;
                        pitch_x = clamp_skull_pitch(pitch_x, &mut vel_x);

                        let acc_y = w2 * (drive_y - yaw_y) - damp * vel_y;
                        vel_y += acc_y * sub_dt;
                        yaw_y = (yaw_y + vel_y * sub_dt).clamp(-0.25, 0.25);

                        let acc_z = w2 * (drive_z - roll_z) - damp * vel_z;
                        vel_z += acc_z * sub_dt;
                        roll_z = (roll_z + vel_z * sub_dt).clamp(-0.34, 0.34);
                    }
                }
            }

            // Guarantee 0.000 deg loop seam error on periodic clips
            if is_loop {
                let mut q_end = recorded_quats[0];
                if recorded_quats[n_steps - 2].dot(q_end) < 0.0 {
                    q_end = -q_end;
                }
                recorded_quats[n_steps - 1] = q_end;
            }

            let mut flat_quats = Vec::with_capacity(n_steps * 4);
            for q in &recorded_quats {
                flat_quats.extend_from_slice(&q.to_array());
            }

            let rot_acc = glb.append_f32_accessor(&flat_quats, "VEC4", false);

            // Attach or update rotation sampler + channel on the animation
            let anim = &mut glb.json["animations"][anim_idx];
            if !anim.get("samplers").map_or(false, Value::is_array) {
                anim["samplers"] = json!([]);
            }
            if !anim.get("channels").map_or(false, Value::is_array) {
                anim["channels"] = json!([]);
            }

            let new_sampler_idx = anim["samplers"].as_array().map_or(0, Vec::len);
            anim["samplers"]
                .as_array_mut()
                .ok_or_else(|| "samplers is not an array".to_string())?
                .push(json!({
                    "input": time_acc,
                    "interpolation": "LINEAR",
                    "output": rot_acc
                }));

            let channels_mut = anim["channels"]
                .as_array_mut()
                .ok_or_else(|| "channels is not an array".to_string())?;

            let mut updated_existing = false;
            for ch in channels_mut.iter_mut() {
                let is_same_target = ch
                    .get("target")
                    .map_or(false, |t| {
                        t.get("node").and_then(Value::as_u64) == Some(spec.node_idx as u64)
                            && t.get("path").and_then(Value::as_str) == Some("rotation")
                    });
                if is_same_target {
                    ch["sampler"] = json!(new_sampler_idx);
                    updated_existing = true;
                    break;
                }
            }

            if !updated_existing {
                channels_mut.push(json!({
                    "sampler": new_sampler_idx,
                    "target": {
                        "node": spec.node_idx,
                        "path": "rotation"
                    }
                }));
            }
        }

        peak_deflection_deg_per_clip.insert(clip_name, json!((clip_peak_deg * 100.0).round() / 100.0));
        clips_updated += 1;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(json!({
        "simulated_bones": hair_specs.len(),
        "hair_bone_names": hair_nodes.into_iter().map(|(_, n)| n).collect::<Vec<_>>(),
        "clips_updated": clips_updated,
        "peak_deflection_deg_per_clip": peak_deflection_deg_per_clip,
        "elapsed_ms": elapsed_ms
    }))
}
