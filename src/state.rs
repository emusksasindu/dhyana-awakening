use bevy::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StoryPhase {
    TitleScreen,
    IntroMeditation,
    RivalReveal,
    KundaliniVision,
    CombatLive,
    QtePrompt,
    XRayImpact,
    KnockoutOutro,
}

impl StoryPhase {
    pub fn as_str(&self) -> &'static str {
        match self {
            StoryPhase::TitleScreen => "title",
            StoryPhase::IntroMeditation => "meditation",
            StoryPhase::RivalReveal => "rival_reveal",
            StoryPhase::KundaliniVision => "kundalini_vision",
            StoryPhase::CombatLive => "combat",
            StoryPhase::QtePrompt => "qte",
            StoryPhase::XRayImpact => "xray",
            StoryPhase::KnockoutOutro => "knockout",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QteKind {
    CounterStrike,
    HiddenPowerCounter,
    KnockoutFinisher,
}

impl QteKind {
    pub fn label(&self) -> &'static str {
        match self {
            QteKind::CounterStrike => "COUNTER · KUNDALINI STRIKE",
            QteKind::HiddenPowerCounter => "AWAKEN · HIDDEN POWER",
            QteKind::KnockoutFinisher => "FINISHER · DHYĀNA KNOCKOUT",
        }
    }

    pub fn damage(&self) -> f32 {
        match self {
            QteKind::CounterStrike => 24.0,
            QteKind::HiddenPowerCounter => 28.0,
            QteKind::KnockoutFinisher => 40.0,
        }
    }
}

#[derive(Resource)]
pub struct GameDirector {
    pub phase: StoryPhase,
    pub phase_timer: f32,
    pub time_scale: f32,

    // Hero combat state
    pub hero_hp: f32,
    pub hero_max_hp: f32,
    pub dhyana_energy: f32, // 0..100
    pub dhyana_surge_timer: f32,
    pub hero_attack_timer: f32,
    pub hero_attack_is_heavy: bool,
    pub hero_hit_dealt: bool,
    pub hero_dodge_timer: f32,
    pub hero_dodge_dir: Vec3,
    pub hero_hit_timer: f32,
    pub combo_count: u32,
    pub combo_decay_timer: f32,

    // Rival combat state
    pub rival_hp: f32,
    pub rival_max_hp: f32,
    pub rival_ai_timer: f32,
    pub rival_windup_timer: f32,
    pub rival_attack_timer: f32,
    pub rival_attack_hit_dealt: bool,
    pub rival_hit_timer: f32,
    pub rival_knocked_out: bool,
    pub rival_strafe_sign: f32,

    // QTE & X-Ray state
    pub qte_kind: QteKind,
    pub qte_duration: f32,
    pub qte_triggered_1: bool,
    pub qte_triggered_2: bool,
    pub qte_triggered_finisher: bool,
    pub xray_intensity: f32,
    pub kundalini_progress: f32, // 0..1 spine rise
    pub camera_shake: f32,
    pub pending_audio_event: String,
    pub subtitle: String,
}

impl Default for GameDirector {
    fn default() -> Self {
        Self::new_at_title()
    }
}

impl GameDirector {
    pub fn new_at_title() -> Self {
        Self {
            phase: StoryPhase::TitleScreen,
            phase_timer: 0.0,
            time_scale: 1.0,
            hero_hp: 100.0,
            hero_max_hp: 100.0,
            dhyana_energy: 35.0,
            dhyana_surge_timer: 0.0,
            hero_attack_timer: 0.0,
            hero_attack_is_heavy: false,
            hero_hit_dealt: false,
            hero_dodge_timer: 0.0,
            hero_dodge_dir: Vec3::Z,
            hero_hit_timer: 0.0,
            combo_count: 0,
            combo_decay_timer: 0.0,
            rival_hp: 100.0,
            rival_max_hp: 100.0,
            rival_ai_timer: 1.4,
            rival_windup_timer: 0.0,
            rival_attack_timer: 0.0,
            rival_attack_hit_dealt: false,
            rival_hit_timer: 0.0,
            rival_knocked_out: false,
            rival_strafe_sign: 1.0,
            qte_kind: QteKind::CounterStrike,
            qte_duration: 2.8,
            qte_triggered_1: false,
            qte_triggered_2: false,
            qte_triggered_finisher: false,
            xray_intensity: 0.0,
            kundalini_progress: 0.0,
            camera_shake: 0.0,
            pending_audio_event: String::new(),
            subtitle: String::new(),
        }
    }

    pub fn emit_audio(&mut self, event: &str) {
        self.pending_audio_event = event.to_string();
    }

    pub fn transition(&mut self, next: StoryPhase) {
        self.phase = next;
        self.phase_timer = 0.0;
        match next {
            StoryPhase::TitleScreen => {
                self.time_scale = 1.0;
                self.xray_intensity = 0.0;
                self.kundalini_progress = 0.0;
                self.subtitle.clear();
            }
            StoryPhase::IntroMeditation => {
                self.time_scale = 1.0;
                self.xray_intensity = 0.0;
                self.kundalini_progress = 0.0;
                self.subtitle = "Stillness within... ascending the first Dhyāna.".into();
                self.emit_audio("meditation_bell");
            }
            StoryPhase::RivalReveal => {
                self.time_scale = 1.0;
                self.xray_intensity = 0.0;
                self.subtitle = "A shadowed presence shatters the silence.".into();
                self.emit_audio("rival_rumble");
            }
            StoryPhase::KundaliniVision => {
                self.time_scale = 1.0;
                self.xray_intensity = 0.85;
                self.kundalini_progress = 0.0;
                self.subtitle = "Kundalini awakens along the spine...".into();
                self.emit_audio("kundalini_rise");
            }
            StoryPhase::CombatLive => {
                self.time_scale = 1.0;
                self.xray_intensity = 0.0;
                self.subtitle = "Defeat the intruder — without taking a life.".into();
            }
            StoryPhase::QtePrompt => {
                self.time_scale = 0.14;
                self.xray_intensity = 0.35;
                self.subtitle = "STRIKE NOW!".into();
                self.emit_audio("qte_slowmo");
            }
            StoryPhase::XRayImpact => {
                self.time_scale = 0.16;
                self.xray_intensity = 1.0;
                self.camera_shake = 0.45;
                self.subtitle = match self.qte_kind {
                    QteKind::CounterStrike => "KUNDALINI IMPACT!",
                    QteKind::HiddenPowerCounter => "HIDDEN POWER RESONANCE!",
                    QteKind::KnockoutFinisher => "DHYĀNA PALM — KNOCKOUT!",
                }
                .into();
                self.emit_audio("xray_impact");
            }
            StoryPhase::KnockoutOutro => {
                self.time_scale = 1.0;
                self.xray_intensity = 0.0;
                self.rival_knocked_out = true;
                self.subtitle = "Unconscious, not slain. The path of Dhyāna begins.".into();
                self.emit_audio("victory_chime");
            }
        }
    }
}
