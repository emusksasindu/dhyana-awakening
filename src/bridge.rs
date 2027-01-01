use bevy::prelude::*;

/// Input snapshot received from Mobile Touch HUD / Web UI (merged with native Keyboard).
#[derive(Resource, Default, Debug, Clone)]
pub struct ExternalInput {
    pub move_x: f32,
    pub move_y: f32,
    pub light_attack: bool,
    pub heavy_attack: bool,
    pub dodge: bool,
    pub dhyana_surge: bool,
    pub qte_press: bool,
    pub start_game: bool,
    pub restart_game: bool,
    pub skip_intro: bool,
}

/// Live game state pushed every frame to the HTML HUD & Web Audio synthesizer.
#[derive(Debug, Clone)]
pub struct HudSnapshot {
    pub phase: &'static str,
    pub hero_hp: f32,
    pub hero_max_hp: f32,
    pub dhyana_energy: f32,
    pub rival_hp: f32,
    pub rival_max_hp: f32,
    pub qte_active: bool,
    pub qte_label: String,
    pub qte_progress: f32,
    pub xray_intensity: f32,
    pub kundalini_progress: f32,
    pub combo_count: u32,
    pub subtitle: String,
    pub audio_event: String,
}

#[cfg(target_arch = "wasm32")]
mod wasm_impl {
    use super::{ExternalInput, HudSnapshot};
    use js_sys::{Object, Reflect};
    use wasm_bindgen::JsValue;

    fn get_f32(obj: &JsValue, key: &str) -> f32 {
        Reflect::get(obj, &JsValue::from_str(key))
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32
    }

    fn take_bool(obj: &JsValue, key: &str) -> bool {
        let k = JsValue::from_str(key);
        let val = Reflect::get(obj, &k)
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if val {
            let _ = Reflect::set(obj, &k, &JsValue::from_bool(false));
        }
        val
    }

    pub fn poll_external_input(out: &mut ExternalInput) {
        let Some(window) = web_sys::window() else {
            return;
        };
        let Ok(input_obj) = Reflect::get(&window, &JsValue::from_str("__dhyanaInput")) else {
            return;
        };
        if input_obj.is_null() || input_obj.is_undefined() {
            return;
        }
        out.move_x = get_f32(&input_obj, "moveX").clamp(-1.0, 1.0);
        out.move_y = get_f32(&input_obj, "moveY").clamp(-1.0, 1.0);
        out.light_attack = take_bool(&input_obj, "lightAttack");
        out.heavy_attack = take_bool(&input_obj, "heavyAttack");
        out.dodge = take_bool(&input_obj, "dodge");
        out.dhyana_surge = take_bool(&input_obj, "dhyanaSurge");
        out.qte_press = take_bool(&input_obj, "qtePress");
        out.start_game = take_bool(&input_obj, "startGame");
        out.restart_game = take_bool(&input_obj, "restartGame");
        out.skip_intro = take_bool(&input_obj, "skipIntro");
    }

    pub fn push_hud_snapshot(snap: &HudSnapshot) {
        let Some(window) = web_sys::window() else {
            return;
        };
        let obj = Object::new();
        let set = |k: &str, v: JsValue| {
            let _ = Reflect::set(&obj, &JsValue::from_str(k), &v);
        };
        set("phase", JsValue::from_str(snap.phase));
        set("heroHp", JsValue::from_f64(snap.hero_hp as f64));
        set("heroMaxHp", JsValue::from_f64(snap.hero_max_hp as f64));
        set("dhyanaEnergy", JsValue::from_f64(snap.dhyana_energy as f64));
        set("rivalHp", JsValue::from_f64(snap.rival_hp as f64));
        set("rivalMaxHp", JsValue::from_f64(snap.rival_max_hp as f64));
        set("qteActive", JsValue::from_bool(snap.qte_active));
        set("qteLabel", JsValue::from_str(&snap.qte_label));
        set("qteProgress", JsValue::from_f64(snap.qte_progress as f64));
        set("xrayIntensity", JsValue::from_f64(snap.xray_intensity as f64));
        set(
            "kundaliniProgress",
            JsValue::from_f64(snap.kundalini_progress as f64),
        );
        set("comboCount", JsValue::from_f64(snap.combo_count as f64));
        set("subtitle", JsValue::from_str(&snap.subtitle));
        set("audioEvent", JsValue::from_str(&snap.audio_event));
        let _ = Reflect::set(&window, &JsValue::from_str("__dhyanaState"), &obj);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod wasm_impl {
    use super::{ExternalInput, HudSnapshot};
    pub fn poll_external_input(out: &mut ExternalInput) {
        *out = ExternalInput::default();
    }
    pub fn push_hud_snapshot(_snap: &HudSnapshot) {}
}

pub fn poll_external_input(out: &mut ExternalInput) {
    wasm_impl::poll_external_input(out);
}

pub fn push_hud_snapshot(snap: &HudSnapshot) {
    wasm_impl::push_hud_snapshot(snap);
}
