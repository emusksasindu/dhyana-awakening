use std::fs;
use std::path::Path;

use glam::{Mat4, Quat, Vec3};
use serde_json::{json, Value};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

pub struct GlbFile {
    pub json: serde_json::Value,
    pub bin: Vec<u8>,
}

impl GlbFile {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read GLB '{}': {}", path.display(), e))?;
        if bytes.len() < 12 {
            return Err(format!(
                "Invalid GLB '{}': file smaller than 12-byte header ({} bytes)",
                path.display(),
                bytes.len()
            ));
        }

        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != GLB_MAGIC {
            return Err(format!(
                "Invalid GLB '{}': bad magic 0x{:08X} (expected 0x{:08X})",
                path.display(),
                magic,
                GLB_MAGIC
            ));
        }

        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != GLB_VERSION {
            return Err(format!(
                "Unsupported GLB version {} in '{}' (expected 2)",
                version,
                path.display()
            ));
        }

        let declared_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let limit = declared_len.min(bytes.len());

        let mut offset = 12usize;
        let mut parsed_json: Option<Value> = None;
        let mut parsed_bin: Vec<u8> = Vec::new();

        while offset + 8 <= limit {
            let chunk_len = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]) as usize;
            let chunk_type = u32::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]);
            offset += 8;

            if offset + chunk_len > bytes.len() {
                return Err(format!(
                    "Truncated GLB chunk (type 0x{:08X}, len {}) in '{}'",
                    chunk_type,
                    chunk_len,
                    path.display()
                ));
            }

            let chunk_slice = &bytes[offset..offset + chunk_len];
            match chunk_type {
                CHUNK_JSON => {
                    let v: Value = serde_json::from_slice(chunk_slice).map_err(|e| {
                        format!("Failed to parse GLB JSON chunk in '{}': {}", path.display(), e)
                    })?;
                    parsed_json = Some(v);
                }
                CHUNK_BIN => {
                    if parsed_bin.is_empty() {
                        parsed_bin = chunk_slice.to_vec();
                    }
                }
                _ => {}
            }

            offset += chunk_len;
        }

        let json = parsed_json
            .ok_or_else(|| format!("Missing JSON chunk in GLB '{}'", path.display()))?;

        let mut glb = Self {
            json,
            bin: parsed_bin,
        };
        if !glb.bin.is_empty() {
            glb.sync_buffer0_len();
        }
        Ok(glb)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut json_out = self.json.clone();
        if !self.bin.is_empty() {
            ensure_buffer0_len_on_json(&mut json_out, self.bin.len());
        }

        let mut json_bytes = serde_json::to_vec(&json_out)
            .map_err(|e| format!("Failed to serialize GLB JSON: {}", e))?;
        while json_bytes.len() % 4 != 0 {
            json_bytes.push(0x20); // pad JSON chunk with spaces
        }

        let has_bin = !self.bin.is_empty();
        let bin_pad = (4 - (self.bin.len() % 4)) % 4;
        let bin_chunk_len = self.bin.len() + bin_pad;

        let total_len = 12 + 8 + json_bytes.len() + if has_bin { 8 + bin_chunk_len } else { 0 };
        let mut out = Vec::with_capacity(total_len);

        // 12-byte GLB 2.0 header
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&GLB_VERSION.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());

        // Chunk 0: JSON
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&json_bytes);

        // Chunk 1: BIN
        if has_bin {
            out.extend_from_slice(&(bin_chunk_len as u32).to_le_bytes());
            out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
            out.extend_from_slice(&self.bin);
            for _ in 0..bin_pad {
                out.push(0x00);
            }
        }

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "Failed to create parent directory '{}': {}",
                        parent.display(),
                        e
                    )
                })?;
            }
        }

        fs::write(path, &out)
            .map_err(|e| format!("Failed to write GLB '{}': {}", path.display(), e))
    }

    fn sync_buffer0_len(&mut self) {
        ensure_buffer0_len_on_json(&mut self.json, self.bin.len());
    }

    fn align_bin_4(&mut self) {
        while self.bin.len() % 4 != 0 {
            self.bin.push(0x00);
        }
    }

    pub fn accessor_bytes(&self, acc_idx: usize) -> Option<(&[u8], usize, usize, usize)> {
        let acc = self.json.get("accessors")?.get(acc_idx)?;
        let count = acc.get("count")?.as_u64()? as usize;
        let component_type = acc.get("componentType")?.as_u64()? as usize;
        let acc_type = acc.get("type")?.as_str()?;

        let comp_size = component_byte_size(component_type)?;
        let num_comps = type_component_count(acc_type)?;
        let elem_size = comp_size * num_comps;

        let bv_idx = acc.get("bufferView")?.as_u64()? as usize;
        let bv = self.json.get("bufferViews")?.get(bv_idx)?;
        let bv_offset = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let bv_len = bv.get("byteLength")?.as_u64()? as usize;
        let acc_offset = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let stride = bv
            .get("byteStride")
            .and_then(|v| v.as_u64())
            .map(|s| s as usize)
            .unwrap_or(elem_size);

        if stride < elem_size {
            return None;
        }
        if count == 0 {
            return Some((&[], 0, stride, component_type));
        }

        let start = bv_offset.checked_add(acc_offset)?;
        let span = stride.checked_mul(count - 1)?.checked_add(elem_size)?;
        if acc_offset.checked_add(span)? > bv_len {
            return None;
        }
        let end = start.checked_add(span)?;
        if end > self.bin.len() {
            return None;
        }

        Some((&self.bin[start..end], count, stride, component_type))
    }

    pub fn read_vec3_f32(&self, acc_idx: usize) -> Vec<[f32; 3]> {
        let Some((slice, count, stride, comp_type)) = self.accessor_bytes(acc_idx) else {
            return Vec::new();
        };
        if comp_type != 5126 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            if base + 12 > slice.len() {
                break;
            }
            out.push([
                read_f32_le(&slice[base..base + 4]),
                read_f32_le(&slice[base + 4..base + 8]),
                read_f32_le(&slice[base + 8..base + 12]),
            ]);
        }
        out
    }

    pub fn read_vec2_f32(&self, acc_idx: usize) -> Vec<[f32; 2]> {
        let Some((slice, count, stride, comp_type)) = self.accessor_bytes(acc_idx) else {
            return Vec::new();
        };
        let normalized = self
            .json
            .get("accessors")
            .and_then(|a| a.get(acc_idx))
            .and_then(|a| a.get("normalized"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut out = Vec::with_capacity(count);
        match comp_type {
            5126 => {
                for i in 0..count {
                    let base = i * stride;
                    if base + 8 > slice.len() {
                        break;
                    }
                    out.push([
                        read_f32_le(&slice[base..base + 4]),
                        read_f32_le(&slice[base + 4..base + 8]),
                    ]);
                }
            }
            5121 => {
                let scale = if normalized { 1.0 / 255.0 } else { 1.0 };
                for i in 0..count {
                    let base = i * stride;
                    if base + 2 > slice.len() {
                        break;
                    }
                    out.push([slice[base] as f32 * scale, slice[base + 1] as f32 * scale]);
                }
            }
            5123 => {
                let scale = if normalized { 1.0 / 65535.0 } else { 1.0 };
                for i in 0..count {
                    let base = i * stride;
                    if base + 4 > slice.len() {
                        break;
                    }
                    let u = u16::from_le_bytes([slice[base], slice[base + 1]]) as f32 * scale;
                    let v = u16::from_le_bytes([slice[base + 2], slice[base + 3]]) as f32 * scale;
                    out.push([u, v]);
                }
            }
            _ => {}
        }
        out
    }

    pub fn read_vec4_f32(&self, acc_idx: usize) -> Vec<[f32; 4]> {
        let Some((slice, count, stride, comp_type)) = self.accessor_bytes(acc_idx) else {
            return Vec::new();
        };
        let normalized = self
            .json
            .get("accessors")
            .and_then(|a| a.get(acc_idx))
            .and_then(|a| a.get("normalized"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut out = Vec::with_capacity(count);
        match comp_type {
            5126 => {
                for i in 0..count {
                    let base = i * stride;
                    if base + 16 > slice.len() {
                        break;
                    }
                    out.push([
                        read_f32_le(&slice[base..base + 4]),
                        read_f32_le(&slice[base + 4..base + 8]),
                        read_f32_le(&slice[base + 8..base + 12]),
                        read_f32_le(&slice[base + 12..base + 16]),
                    ]);
                }
            }
            5121 => {
                let scale = if normalized { 1.0 / 255.0 } else { 1.0 };
                for i in 0..count {
                    let base = i * stride;
                    if base + 4 > slice.len() {
                        break;
                    }
                    out.push([
                        slice[base] as f32 * scale,
                        slice[base + 1] as f32 * scale,
                        slice[base + 2] as f32 * scale,
                        slice[base + 3] as f32 * scale,
                    ]);
                }
            }
            5123 => {
                let scale = if normalized { 1.0 / 65535.0 } else { 1.0 };
                for i in 0..count {
                    let base = i * stride;
                    if base + 8 > slice.len() {
                        break;
                    }
                    out.push([
                        u16::from_le_bytes([slice[base], slice[base + 1]]) as f32 * scale,
                        u16::from_le_bytes([slice[base + 2], slice[base + 3]]) as f32 * scale,
                        u16::from_le_bytes([slice[base + 4], slice[base + 5]]) as f32 * scale,
                        u16::from_le_bytes([slice[base + 6], slice[base + 7]]) as f32 * scale,
                    ]);
                }
            }
            _ => {}
        }
        out
    }

    pub fn read_scalar_f32(&self, acc_idx: usize) -> Vec<f32> {
        let Some((slice, count, stride, comp_type)) = self.accessor_bytes(acc_idx) else {
            return Vec::new();
        };
        if comp_type != 5126 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let base = i * stride;
            if base + 4 > slice.len() {
                break;
            }
            out.push(read_f32_le(&slice[base..base + 4]));
        }
        out
    }

    pub fn read_indices_u32(&self, acc_idx: usize) -> Vec<u32> {
        let Some((slice, count, stride, comp_type)) = self.accessor_bytes(acc_idx) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(count);
        match comp_type {
            5121 => {
                for i in 0..count {
                    let base = i * stride;
                    if base >= slice.len() {
                        break;
                    }
                    out.push(slice[base] as u32);
                }
            }
            5123 => {
                for i in 0..count {
                    let base = i * stride;
                    if base + 2 > slice.len() {
                        break;
                    }
                    out.push(u16::from_le_bytes([slice[base], slice[base + 1]]) as u32);
                }
            }
            5125 => {
                for i in 0..count {
                    let base = i * stride;
                    if base + 4 > slice.len() {
                        break;
                    }
                    out.push(u32::from_le_bytes([
                        slice[base],
                        slice[base + 1],
                        slice[base + 2],
                        slice[base + 3],
                    ]));
                }
            }
            _ => {}
        }
        out
    }

    pub fn extract_image_bytes(&self, img_idx: usize) -> Option<Vec<u8>> {
        let img = self.json.get("images")?.get(img_idx)?;
        let bv_idx = img.get("bufferView")?.as_u64()? as usize;
        let bv = self.json.get("bufferViews")?.get(bv_idx)?;
        let offset = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let length = bv.get("byteLength")?.as_u64()? as usize;
        let end = offset.checked_add(length)?;
        if end > self.bin.len() {
            return None;
        }
        Some(self.bin[offset..end].to_vec())
    }

    pub fn replace_image_bytes(&mut self, img_idx: usize, png_bytes: Vec<u8>, mime: &str) {
        self.align_bin_4();
        let new_offset = self.bin.len();
        let new_length = png_bytes.len();
        self.bin.extend_from_slice(&png_bytes);
        self.sync_buffer0_len();

        let existing_bv_idx = self
            .json
            .get("images")
            .and_then(|imgs| imgs.get(img_idx))
            .and_then(|img| img.get("bufferView"))
            .and_then(|v| v.as_u64())
            .map(|i| i as usize);

        if let Some(bv_idx) = existing_bv_idx {
            if let Some(bv_obj) = self
                .json
                .get_mut("bufferViews")
                .and_then(|bvs| bvs.get_mut(bv_idx))
                .and_then(|bv| bv.as_object_mut())
            {
                bv_obj.insert("buffer".to_string(), json!(0));
                bv_obj.insert("byteOffset".to_string(), json!(new_offset));
                bv_obj.insert("byteLength".to_string(), json!(new_length));
                bv_obj.remove("byteStride");
            }
            if let Some(img_obj) = self
                .json
                .get_mut("images")
                .and_then(|imgs| imgs.get_mut(img_idx))
                .and_then(|img| img.as_object_mut())
            {
                img_obj.insert("mimeType".to_string(), json!(mime));
                img_obj.remove("uri");
            }
        } else {
            let bv_idx = push_json_array_item(
                &mut self.json,
                "bufferViews",
                json!({
                    "buffer": 0,
                    "byteOffset": new_offset,
                    "byteLength": new_length,
                }),
            );
            if let Some(img_obj) = self
                .json
                .get_mut("images")
                .and_then(|imgs| imgs.get_mut(img_idx))
                .and_then(|img| img.as_object_mut())
            {
                img_obj.insert("bufferView".to_string(), json!(bv_idx));
                img_obj.insert("mimeType".to_string(), json!(mime));
                img_obj.remove("uri");
            }
        }
    }

    pub fn append_image_and_texture(&mut self, name: &str, png_bytes: Vec<u8>) -> usize {
        self.align_bin_4();
        let byte_offset = self.bin.len();
        let byte_length = png_bytes.len();
        self.bin.extend_from_slice(&png_bytes);
        self.sync_buffer0_len();

        let bv_idx = push_json_array_item(
            &mut self.json,
            "bufferViews",
            json!({
                "buffer": 0,
                "byteOffset": byte_offset,
                "byteLength": byte_length,
            }),
        );

        let img_idx = push_json_array_item(
            &mut self.json,
            "images",
            json!({
                "name": name,
                "bufferView": bv_idx,
                "mimeType": "image/png",
            }),
        );

        let has_sampler_0 = self
            .json
            .get("samplers")
            .and_then(|s| s.as_array())
            .map(|a| !a.is_empty())
            .unwrap_or(false);

        let tex_val = if has_sampler_0 {
            json!({
                "name": name,
                "sampler": 0,
                "source": img_idx,
            })
        } else {
            json!({
                "name": name,
                "source": img_idx,
            })
        };

        push_json_array_item(&mut self.json, "textures", tex_val)
    }

    pub fn append_f32_accessor(
        &mut self,
        data: &[f32],
        accessor_type: &str,
        with_minmax: bool,
    ) -> usize {
        let dims = type_component_count(accessor_type).unwrap_or(1);
        let count = data.len() / dims;
        let valid_data = &data[..count * dims];

        self.align_bin_4();
        let byte_offset = self.bin.len();
        let raw_bytes: &[u8] = bytemuck::cast_slice(valid_data);
        let byte_length = raw_bytes.len();
        self.bin.extend_from_slice(raw_bytes);
        self.sync_buffer0_len();

        let bv_idx = push_json_array_item(
            &mut self.json,
            "bufferViews",
            json!({
                "buffer": 0,
                "byteOffset": byte_offset,
                "byteLength": byte_length,
            }),
        );

        let mut acc_obj = serde_json::Map::new();
        acc_obj.insert("bufferView".to_string(), json!(bv_idx));
        acc_obj.insert("byteOffset".to_string(), json!(0));
        acc_obj.insert("componentType".to_string(), json!(5126));
        acc_obj.insert("count".to_string(), json!(count));
        acc_obj.insert("type".to_string(), json!(accessor_type));

        if with_minmax && count > 0 {
            let mut min_v = vec![f32::INFINITY; dims];
            let mut max_v = vec![f32::NEG_INFINITY; dims];
            for elem in valid_data.chunks_exact(dims) {
                for c in 0..dims {
                    if elem[c] < min_v[c] {
                        min_v[c] = elem[c];
                    }
                    if elem[c] > max_v[c] {
                        max_v[c] = elem[c];
                    }
                }
            }
            acc_obj.insert("min".to_string(), json!(min_v));
            acc_obj.insert("max".to_string(), json!(max_v));
        }

        push_json_array_item(&mut self.json, "accessors", Value::Object(acc_obj))
    }

    pub fn write_vec4_f32_in_place(
        &mut self,
        acc_idx: usize,
        values: &[[f32; 4]],
    ) -> Result<(), String> {
        let (bv_idx, acc_offset, count, comp_type, acc_type, has_minmax) = {
            let acc = self
                .json
                .get("accessors")
                .and_then(|a| a.get(acc_idx))
                .ok_or_else(|| format!("Accessor {} out of range", acc_idx))?;
            let bv_idx = acc
                .get("bufferView")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("Accessor {} has no bufferView", acc_idx))?
                as usize;
            let acc_offset =
                acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let count = acc
                .get("count")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("Accessor {} missing count", acc_idx))?
                as usize;
            let comp_type = acc
                .get("componentType")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let acc_type = acc
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let has_minmax = acc.get("min").is_some() || acc.get("max").is_some();
            (bv_idx, acc_offset, count, comp_type, acc_type, has_minmax)
        };

        if comp_type != 5126 || acc_type != "VEC4" {
            return Err(format!(
                "Accessor {} is ({}, {}), expected (VEC4, 5126)",
                acc_idx, acc_type, comp_type
            ));
        }
        if count != values.len() {
            return Err(format!(
                "Accessor {} count mismatch: accessor has {}, provided {}",
                acc_idx,
                count,
                values.len()
            ));
        }
        if values.is_empty() {
            return Ok(());
        }

        let (bv_offset, bv_len, stride) = {
            let bv = self
                .json
                .get("bufferViews")
                .and_then(|b| b.get(bv_idx))
                .ok_or_else(|| format!("BufferView {} out of range", bv_idx))?;
            let bv_offset =
                bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let bv_len = bv
                .get("byteLength")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| format!("BufferView {} missing byteLength", bv_idx))?
                as usize;
            let stride = bv
                .get("byteStride")
                .and_then(|v| v.as_u64())
                .map(|s| s as usize)
                .unwrap_or(16);
            (bv_offset, bv_len, stride)
        };

        if stride < 16 {
            return Err(format!(
                "BufferView {} has invalid byteStride {} for VEC4 f32",
                bv_idx, stride
            ));
        }

        let span = stride * (count - 1) + 16;
        if acc_offset + span > bv_len || bv_offset + acc_offset + span > self.bin.len() {
            return Err(format!(
                "Accessor {} write exceeds binary buffer bounds",
                acc_idx
            ));
        }

        let start = bv_offset + acc_offset;
        for (i, v) in values.iter().enumerate() {
            let dst = start + i * stride;
            let bytes: &[u8] = bytemuck::bytes_of(v);
            self.bin[dst..dst + 16].copy_from_slice(bytes);
        }

        if has_minmax {
            let mut min_v = [f32::INFINITY; 4];
            let mut max_v = [f32::NEG_INFINITY; 4];
            for v in values {
                for c in 0..4 {
                    min_v[c] = min_v[c].min(v[c]);
                    max_v[c] = max_v[c].max(v[c]);
                }
            }
            if let Some(acc_obj) = self
                .json
                .get_mut("accessors")
                .and_then(|a| a.get_mut(acc_idx))
                .and_then(|a| a.as_object_mut())
            {
                if acc_obj.contains_key("min") {
                    acc_obj.insert("min".to_string(), json!(min_v));
                }
                if acc_obj.contains_key("max") {
                    acc_obj.insert("max".to_string(), json!(max_v));
                }
            }
        }

        Ok(())
    }

    pub fn node_index_by_name(&self, name: &str) -> Option<usize> {
        let nodes = self.json.get("nodes")?.as_array()?;
        nodes
            .iter()
            .position(|n| n.get("name").and_then(|v| v.as_str()) == Some(name))
    }

    pub fn node_local_transform(&self, node_idx: usize) -> (Vec3, Quat, Vec3) {
        let Some(node) = self.json.get("nodes").and_then(|n| n.get(node_idx)) else {
            return (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE);
        };

        if let Some(mat_arr) = node.get("matrix").and_then(|m| m.as_array()) {
            if mat_arr.len() == 16 {
                let mut cols = [0.0f32; 16];
                for (i, val) in mat_arr.iter().enumerate() {
                    cols[i] = val.as_f64().unwrap_or(0.0) as f32;
                }
                let mat = Mat4::from_cols_array(&cols);
                let (scale, rot, trans) = mat.to_scale_rotation_translation();
                let safe_rot = if rot.length_squared() > 1e-12 {
                    rot.normalize()
                } else {
                    Quat::IDENTITY
                };
                return (trans, safe_rot, scale);
            }
        }

        let trans = node
            .get("translation")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() >= 3)
            .map(|a| {
                Vec3::new(
                    a[0].as_f64().unwrap_or(0.0) as f32,
                    a[1].as_f64().unwrap_or(0.0) as f32,
                    a[2].as_f64().unwrap_or(0.0) as f32,
                )
            })
            .unwrap_or(Vec3::ZERO);

        let rot = node
            .get("rotation")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() >= 4)
            .map(|a| {
                let q = Quat::from_xyzw(
                    a[0].as_f64().unwrap_or(0.0) as f32,
                    a[1].as_f64().unwrap_or(0.0) as f32,
                    a[2].as_f64().unwrap_or(0.0) as f32,
                    a[3].as_f64().unwrap_or(1.0) as f32,
                );
                if q.length_squared() > 1e-12 {
                    q.normalize()
                } else {
                    Quat::IDENTITY
                }
            })
            .unwrap_or(Quat::IDENTITY);

        let scale = node
            .get("scale")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() >= 3)
            .map(|a| {
                Vec3::new(
                    a[0].as_f64().unwrap_or(1.0) as f32,
                    a[1].as_f64().unwrap_or(1.0) as f32,
                    a[2].as_f64().unwrap_or(1.0) as f32,
                )
            })
            .unwrap_or(Vec3::ONE);

        (trans, rot, scale)
    }

    pub fn parent_map(&self) -> Vec<Option<usize>> {
        let Some(nodes) = self.json.get("nodes").and_then(|n| n.as_array()) else {
            return Vec::new();
        };
        let n = nodes.len();
        let mut parents = vec![None; n];
        for (p_idx, node) in nodes.iter().enumerate() {
            if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
                for child in children {
                    if let Some(c_idx) = child.as_u64().map(|i| i as usize) {
                        if c_idx < n {
                            parents[c_idx] = Some(p_idx);
                        }
                    }
                }
            }
        }
        parents
    }

    pub fn compute_rest_world_matrices(&self) -> Vec<Mat4> {
        let Some(nodes) = self.json.get("nodes").and_then(|n| n.as_array()) else {
            return Vec::new();
        };
        let n = nodes.len();
        let mut local_mats = Vec::with_capacity(n);
        for (idx, node) in nodes.iter().enumerate() {
            let mat = if let Some(mat_arr) = node.get("matrix").and_then(|m| m.as_array()) {
                if mat_arr.len() == 16 {
                    let mut cols = [0.0f32; 16];
                    for (i, val) in mat_arr.iter().enumerate() {
                        cols[i] = val.as_f64().unwrap_or(0.0) as f32;
                    }
                    Mat4::from_cols_array(&cols)
                } else {
                    let (t, r, s) = self.node_local_transform(idx);
                    Mat4::from_scale_rotation_translation(s, r, t)
                }
            } else {
                let (t, r, s) = self.node_local_transform(idx);
                Mat4::from_scale_rotation_translation(s, r, t)
            };
            local_mats.push(mat);
        }

        let parents = self.parent_map();
        let mut world_mats = vec![Mat4::IDENTITY; n];
        let mut visited = vec![false; n];

        fn propagate_children(
            node_idx: usize,
            parent_world: Mat4,
            nodes: &[Value],
            local_mats: &[Mat4],
            world_mats: &mut [Mat4],
            visited: &mut [bool],
        ) {
            if node_idx >= nodes.len() || visited[node_idx] {
                return;
            }
            visited[node_idx] = true;
            let world = parent_world * local_mats[node_idx];
            world_mats[node_idx] = world;
            if let Some(children) = nodes[node_idx].get("children").and_then(|c| c.as_array()) {
                for child in children {
                    if let Some(c_idx) = child.as_u64().map(|i| i as usize) {
                        propagate_children(c_idx, world, nodes, local_mats, world_mats, visited);
                    }
                }
            }
        }

        for i in 0..n {
            if parents[i].is_none() {
                propagate_children(
                    i,
                    Mat4::IDENTITY,
                    nodes,
                    &local_mats,
                    &mut world_mats,
                    &mut visited,
                );
            }
        }

        // Fallback for any cyclic/orphan nodes
        for i in 0..n {
            if !visited[i] {
                propagate_children(
                    i,
                    Mat4::IDENTITY,
                    nodes,
                    &local_mats,
                    &mut world_mats,
                    &mut visited,
                );
            }
        }

        world_mats
    }
}

fn component_byte_size(component_type: usize) -> Option<usize> {
    match component_type {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

fn type_component_count(accessor_type: &str) -> Option<usize> {
    match accessor_type {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" | "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

#[inline]
fn read_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn ensure_buffer0_len_on_json(json_root: &mut Value, byte_len: usize) {
    let Some(root_obj) = json_root.as_object_mut() else {
        return;
    };
    let buffers = root_obj
        .entry("buffers".to_string())
        .or_insert_with(|| json!([]));
    if let Some(arr) = buffers.as_array_mut() {
        if arr.is_empty() {
            arr.push(json!({ "byteLength": byte_len }));
        } else if let Some(buf0) = arr[0].as_object_mut() {
            buf0.insert("byteLength".to_string(), json!(byte_len));
        }
    }
}

fn push_json_array_item(json_root: &mut Value, key: &str, item: Value) -> usize {
    let root_obj = json_root
        .as_object_mut()
        .expect("GLB root JSON must be an object");
    let entry = root_obj
        .entry(key.to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    if !entry.is_array() {
        *entry = Value::Array(Vec::new());
    }
    let arr = entry.as_array_mut().unwrap();
    let idx = arr.len();
    arr.push(item);
    idx
}
