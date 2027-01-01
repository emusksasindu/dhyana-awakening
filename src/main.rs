mod bridge;
#[cfg(not(target_arch = "wasm32"))]
mod native_hud;
mod state;

use std::collections::HashMap;
use std::time::Duration;

use bevy::asset::AssetMetaCheck;
#[cfg(not(target_arch = "wasm32"))]
use bevy::core_pipeline::bloom::Bloom;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::gltf::Gltf;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use rand::Rng;

use bridge::{poll_external_input, push_hud_snapshot, ExternalInput, HudSnapshot};
use state::{GameDirector, QteKind, StoryPhase};

const ARENA_RADIUS: f32 = 9.4;

#[derive(Resource)]
struct CharacterAssets {
    hero_gltf: Handle<Gltf>,
    rival_gltf: Handle<Gltf>,
}

#[derive(Resource)]
struct VfxAssets {
    spark_mesh: Handle<Mesh>,
    ring_mesh: Handle<Mesh>,
    gold_mat: Handle<StandardMaterial>,
    crimson_mat: Handle<StandardMaterial>,
    cyan_mat: Handle<StandardMaterial>,
    ember_mat: Handle<StandardMaterial>,
}

#[derive(Component)]
struct HeroRoot;

#[derive(Component)]
struct RivalRoot;

#[derive(Component)]
struct XRayRigRoot;

#[derive(Component)]
struct MainCamera;

#[derive(Component)]
struct HeroAuraLight;

#[derive(Component)]
struct RivalAuraLight;

#[derive(Component)]
struct BrazierLight {
    base_intensity: f32,
    phase: f32,
}

#[derive(Component)]
struct CharacterAnimator {
    is_rival: bool,
    clips: HashMap<String, AnimationNodeIndex>,
    current: String,
}

#[derive(Component)]
struct SparkParticle {
    vel: Vec3,
    life: f32,
    max_life: f32,
    base_scale: f32,
}

#[derive(Component)]
struct ShockwaveRing {
    life: f32,
    max_life: f32,
    max_scale: f32,
}

#[derive(Component)]
struct KundaliniBeam {
    base_y: f32,
}

#[derive(Resource)]
struct AmbientEmberTimer(f32);

#[derive(Resource)]
struct CameraRig {
    pos: Vec3,
    look_at: Vec3,
}

fn main() {
    #[cfg(target_arch = "wasm32")]
    console_error_panic_hook::set_once();

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(AssetPlugin {
                meta_check: AssetMetaCheck::Never,
                ..default()
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: "DHYĀNA: The Awakening".into(),
                    canvas: Some("#bevy-canvas".into()),
                    fit_canvas_to_parent: true,
                    prevent_default_event_handling: true,
                    ..default()
                }),
                ..default()
            }),
    );

    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins(native_hud::NativeHudPlugin);

    app.insert_resource(ClearColor(Color::srgb(0.045, 0.058, 0.105)))
        .insert_resource(AmbientLight {
            color: Color::srgb(0.68, 0.74, 0.92),
            brightness: 420.0,
        })
        .insert_resource(GameDirector::default())
        .insert_resource(ExternalInput::default())
        .insert_resource(AmbientEmberTimer(0.0))
        .insert_resource(CameraRig {
            pos: Vec3::new(0.0, 2.2, 5.0),
            look_at: Vec3::new(0.0, 1.1, 0.0),
        })
        .add_systems(Startup, setup_scene)
        .add_systems(
            Update,
            (
                bind_character_animators,
                read_inputs_and_controls,
                update_story_and_combat,
                update_character_animations,
                update_character_eye_blink,
                update_xray_and_atmosphere,
                update_camera_rig,
                update_lights_and_particles,
                sync_hud_bridge,
            )
                .chain(),
        )
        .run();
}

fn setup_scene(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let hero_gltf: Handle<Gltf> = asset_server.load("models/hero.glb");
    let rival_gltf: Handle<Gltf> = asset_server.load("models/rival.glb");
    commands.insert_resource(CharacterAssets {
        hero_gltf,
        rival_gltf,
    });

    // Shared VFX meshes & emissive materials
    let spark_mesh = meshes.add(Sphere::new(0.055));
    let ring_mesh = meshes.add(Torus::new(0.035, 0.42));
    let gold_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.84, 0.30),
        emissive: LinearRgba::new(14.0, 9.5, 2.2, 1.0),
        unlit: true,
        ..default()
    });
    let crimson_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.16, 0.36),
        emissive: LinearRgba::new(14.0, 1.6, 4.2, 1.0),
        unlit: true,
        ..default()
    });
    let cyan_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.32, 0.92, 1.0),
        emissive: LinearRgba::new(3.5, 11.5, 16.0, 1.0),
        unlit: true,
        ..default()
    });
    let ember_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.56, 0.16),
        emissive: LinearRgba::new(11.0, 4.2, 0.7, 1.0),
        unlit: true,
        ..default()
    });

    commands.insert_resource(VfxAssets {
        spark_mesh,
        ring_mesh: ring_mesh.clone(),
        gold_mat: gold_mat.clone(),
        crimson_mat,
        cyan_mat,
        ember_mat,
    });

    // 1. Ancient Mountain Sanctuary Arena
    commands.spawn((
        SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/arena.glb"))),
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));

    // 2. Hero Warrior (starts meditating at center facing +Z toward the ancient archway)
    commands.spawn((
        HeroRoot,
        SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/hero.glb"))),
        Transform::from_xyz(0.0, 0.0, -1.2),
    ));

    // 3. Mysterious Rival (starts emerging from the mist near the ancient gateway at +Z)
    commands.spawn((
        RivalRoot,
        SceneRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/rival.glb"))),
        Transform::from_xyz(0.0, 0.0, 8.6)
            .with_rotation(Quat::from_rotation_y(std::f32::consts::PI)),
    ));

    // 4. Anatomical X-Ray Kundalini Spine & Ribcage Rig (hidden until Kundalini Vision or X-Ray Impact!)
    commands.spawn((
        XRayRigRoot,
        SceneRoot(
            asset_server.load(GltfAssetLabel::Scene(0).from_asset("models/xray_skeleton.glb")),
        ),
        Transform::from_xyz(0.0, 0.0, -1.2),
        Visibility::Hidden,
    ));

    // Rising Kundalini Aura Ring for the awakening spine surge
    commands.spawn((
        KundaliniBeam { base_y: 0.2 },
        Mesh3d(ring_mesh),
        MeshMaterial3d(gold_mat),
        Transform::from_xyz(0.0, 0.5, -1.2).with_scale(Vec3::splat(0.75)),
        Visibility::Hidden,
    ));

    // 5. Camera: High-Realism MSAA 4x + HDR + Natural Bloom + ACES on PC GPU; fast LDR on mobile WebGL2
    #[cfg(not(target_arch = "wasm32"))]
    commands.spawn((
        MainCamera,
        Camera3d::default(),
        Camera {
            hdr: true,
            ..default()
        },
        Msaa::Sample4,
        Bloom::NATURAL,
        Tonemapping::AcesFitted,
        DistanceFog {
            color: Color::srgba(0.055, 0.072, 0.128, 1.0),
            falloff: FogFalloff::Exponential { density: 0.020 },
            ..default()
        },
        Transform::from_xyz(0.0, 2.0, 3.6).looking_at(Vec3::new(0.0, 1.0, -1.2), Vec3::Y),
    ));

    #[cfg(target_arch = "wasm32")]
    commands.spawn((
        MainCamera,
        Camera3d::default(),
        Msaa::Off,
        Tonemapping::TonyMcMapface,
        DistanceFog {
            color: Color::srgba(0.055, 0.072, 0.128, 1.0),
            falloff: FogFalloff::Exponential { density: 0.022 },
            ..default()
        },
        Transform::from_xyz(0.0, 2.0, 3.6).looking_at(Vec3::new(0.0, 1.0, -1.2), Vec3::Y),
    ));

    // 6. Dramatic Golden-Hour Key Light (crisp real-time shadows on PC GPU!) + Cool Moonlight Rim
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(1.0, 0.86, 0.66),
            illuminance: 13500.0,
            shadows_enabled: cfg!(not(target_arch = "wasm32")),
            ..default()
        },
        Transform::from_xyz(12.0, 18.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.48, 0.66, 1.0),
            illuminance: 4200.0,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(-10.0, 9.0, -12.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    // 7. Dynamic Hero & Rival Spiritual Aura Point Lights
    commands.spawn((
        HeroAuraLight,
        PointLight {
            color: Color::srgb(1.0, 0.78, 0.24),
            intensity: 20000.0,
            range: 9.0,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, 1.3, -1.2),
    ));

    commands.spawn((
        RivalAuraLight,
        PointLight {
            color: Color::srgb(0.95, 0.14, 0.36),
            intensity: 16000.0,
            range: 8.5,
            shadows_enabled: false,
            ..default()
        },
        Transform::from_xyz(0.0, 1.4, 8.6),
    ));

    // 8. 2 Strategic Flickering Warm Sanctuary Firelight PointLights (fast WebGL2 fragment shading!)
    for (idx, pos) in [Vec3::new(7.4, 1.9, 1.5), Vec3::new(-7.4, 1.9, -1.5)]
        .into_iter()
        .enumerate()
    {
        commands.spawn((
            BrazierLight {
                base_intensity: 75000.0,
                phase: idx as f32 * 2.1,
            },
            PointLight {
                color: Color::srgb(1.0, 0.52, 0.18),
                intensity: 75000.0,
                range: 18.0,
                shadows_enabled: false,
                ..default()
            },
            Transform::from_translation(pos),
        ));
    }
}

/// Automatically binds named GLTF animations to each spawned Hero / Rival AnimationPlayer.
fn bind_character_animators(
    mut commands: Commands,
    char_assets: Res<CharacterAssets>,
    gltfs: Res<Assets<Gltf>>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    parents: Query<&Parent>,
    hero_q: Query<Entity, With<HeroRoot>>,
    rival_q: Query<Entity, With<RivalRoot>>,
    mut players: Query<(Entity, &mut AnimationPlayer), Without<CharacterAnimator>>,
) {
    let Ok(hero_ent) = hero_q.get_single() else {
        return;
    };
    let Ok(rival_ent) = rival_q.get_single() else {
        return;
    };

    for (player_ent, mut player) in &mut players {
        // Walk up parent chain to identify whether this AnimationPlayer belongs to Hero or Rival
        let mut cursor = player_ent;
        let mut found_is_rival = None;
        while let Ok(p) = parents.get(cursor) {
            let pe = p.get();
            if pe == hero_ent {
                found_is_rival = Some(false);
                break;
            }
            if pe == rival_ent {
                found_is_rival = Some(true);
                break;
            }
            cursor = pe;
        }

        let Some(is_rival) = found_is_rival else {
            continue;
        };

        let gltf_handle = if is_rival {
            &char_assets.rival_gltf
        } else {
            &char_assets.hero_gltf
        };
        let Some(gltf) = gltfs.get(gltf_handle) else {
            continue;
        };

        let mut graph = AnimationGraph::new();
        let mut clips = HashMap::new();
        for (name, clip_handle) in &gltf.named_animations {
            let node = graph.add_clip(clip_handle.clone(), 1.0, graph.root);
            clips.insert(name.to_string(), node);
        }

        let initial_clip = if is_rival { "Idle" } else { "Meditate" };
        let mut transitions = AnimationTransitions::new();
        if let Some(&idx) = clips.get(initial_clip) {
            transitions
                .play(&mut player, idx, Duration::ZERO)
                .repeat();
        }

        let graph_handle = graphs.add(graph);
        commands.entity(player_ent).insert((
            AnimationGraphHandle(graph_handle),
            transitions,
            CharacterAnimator {
                is_rival,
                clips,
                current: initial_clip.to_string(),
            },
        ));
    }
}

fn read_inputs_and_controls(
    keys: Res<ButtonInput<KeyCode>>,
    mut ext: ResMut<ExternalInput>,
    mut director: ResMut<GameDirector>,
    mut hero_q: Query<&mut Transform, (With<HeroRoot>, Without<RivalRoot>)>,
    mut rival_q: Query<&mut Transform, (With<RivalRoot>, Without<HeroRoot>)>,
) {
    poll_external_input(&mut ext);

    // Merge keyboard controls seamlessly with mobile touch controls
    let mut kx = 0.0_f32;
    let mut ky = 0.0_f32;
    if keys.pressed(KeyCode::KeyA) || keys.pressed(KeyCode::ArrowLeft) {
        kx -= 1.0;
    }
    if keys.pressed(KeyCode::KeyD) || keys.pressed(KeyCode::ArrowRight) {
        kx += 1.0;
    }
    if keys.pressed(KeyCode::KeyW) || keys.pressed(KeyCode::ArrowUp) {
        ky += 1.0;
    }
    if keys.pressed(KeyCode::KeyS) || keys.pressed(KeyCode::ArrowDown) {
        ky -= 1.0;
    }
    if kx.abs() > 0.01 || ky.abs() > 0.01 {
        ext.move_x = kx;
        ext.move_y = ky;
    }

    if keys.just_pressed(KeyCode::KeyJ) || keys.just_pressed(KeyCode::Enter) {
        ext.light_attack = true;
    }
    if keys.just_pressed(KeyCode::KeyK) {
        ext.heavy_attack = true;
    }
    if keys.just_pressed(KeyCode::Space) || keys.just_pressed(KeyCode::ShiftLeft) {
        ext.dodge = true;
    }
    if keys.just_pressed(KeyCode::KeyL) || keys.just_pressed(KeyCode::KeyQ) {
        ext.dhyana_surge = true;
    }
    if keys.just_pressed(KeyCode::KeyE) || keys.just_pressed(KeyCode::Space) {
        if director.phase == StoryPhase::QtePrompt {
            ext.qte_press = true;
        }
    }

    // Start / Restart / Skip triggers
    if director.phase == StoryPhase::TitleScreen && (ext.start_game || keys.just_pressed(KeyCode::Space) || keys.just_pressed(KeyCode::Enter)) {
        director.transition(StoryPhase::IntroMeditation);
    }

    if keys.just_pressed(KeyCode::Tab) {
        ext.skip_intro = true;
    }
    if keys.just_pressed(KeyCode::KeyR)
        || (director.phase == StoryPhase::KnockoutOutro && keys.just_pressed(KeyCode::Enter))
    {
        ext.restart_game = true;
    }

    if ext.skip_intro
        && matches!(
            director.phase,
            StoryPhase::IntroMeditation | StoryPhase::RivalReveal | StoryPhase::KundaliniVision
        )
    {
        if let Ok(mut h) = hero_q.get_single_mut() {
            h.translation = Vec3::new(0.0, 0.0, -1.6);
            h.rotation = Quat::IDENTITY;
        }
        if let Ok(mut r) = rival_q.get_single_mut() {
            r.translation = Vec3::new(0.0, 0.0, 2.8);
            r.rotation = Quat::from_rotation_y(std::f32::consts::PI);
        }
        director.transition(StoryPhase::CombatLive);
    }

    if ext.restart_game {
        *director = GameDirector::new_at_title();
        director.transition(StoryPhase::IntroMeditation);
        if let Ok(mut h) = hero_q.get_single_mut() {
            h.translation = Vec3::new(0.0, 0.0, -1.2);
            h.rotation = Quat::IDENTITY;
        }
        if let Ok(mut r) = rival_q.get_single_mut() {
            r.translation = Vec3::new(0.0, 0.0, 8.6);
            r.rotation = Quat::from_rotation_y(std::f32::consts::PI);
        }
    }
}

fn spawn_burst(
    commands: &mut Commands,
    vfx: &VfxAssets,
    origin: Vec3,
    count: usize,
    mat: Handle<StandardMaterial>,
    speed_range: (f32, f32),
) {
    let mut rng = rand::thread_rng();
    for _ in 0..count {
        let dir = Vec3::new(
            rng.gen_range(-1.0..1.0),
            rng.gen_range(0.1..1.2),
            rng.gen_range(-1.0..1.0),
        )
        .normalize_or_zero();
        let spd = rng.gen_range(speed_range.0..speed_range.1);
        let max_life = rng.gen_range(0.30..0.75);
        commands.spawn((
            SparkParticle {
                vel: dir * spd,
                life: max_life,
                max_life,
                base_scale: rng.gen_range(0.65..1.45),
            },
            Mesh3d(vfx.spark_mesh.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_translation(origin),
        ));
    }
}

fn spawn_shockwave(
    commands: &mut Commands,
    vfx: &VfxAssets,
    origin: Vec3,
    mat: Handle<StandardMaterial>,
    max_scale: f32,
    duration: f32,
) {
    commands.spawn((
        ShockwaveRing {
            life: duration,
            max_life: duration,
            max_scale,
        },
        Mesh3d(vfx.ring_mesh.clone()),
        MeshMaterial3d(mat),
        Transform::from_translation(origin).with_scale(Vec3::splat(0.15)),
    ));
}

fn update_story_and_combat(
    mut commands: Commands,
    time: Res<Time>,
    ext: Res<ExternalInput>,
    vfx: Res<VfxAssets>,
    mut director: ResMut<GameDirector>,
    mut hero_q: Query<&mut Transform, (With<HeroRoot>, Without<RivalRoot>)>,
    mut rival_q: Query<&mut Transform, (With<RivalRoot>, Without<HeroRoot>)>,
) {
    let raw_dt = time.delta_secs().min(0.05);
    let dt = raw_dt * director.time_scale;
    director.phase_timer += raw_dt;
    director.camera_shake = (director.camera_shake - raw_dt * 1.4).max(0.0);

    let Ok(mut hero_tf) = hero_q.get_single_mut() else {
        return;
    };
    let Ok(mut rival_tf) = rival_q.get_single_mut() else {
        return;
    };

    match director.phase {
        StoryPhase::TitleScreen => {
            hero_tf.translation = Vec3::new(0.0, 0.0, -1.2);
            hero_tf.rotation = Quat::IDENTITY;
            rival_tf.translation = Vec3::new(0.0, 0.0, 8.8);
            rival_tf.rotation = Quat::from_rotation_y(std::f32::consts::PI);
        }

        StoryPhase::IntroMeditation => {
            hero_tf.translation = Vec3::new(0.0, 0.0, -1.2);
            hero_tf.rotation = Quat::IDENTITY;
            if director.phase_timer > 3.8 {
                director.transition(StoryPhase::RivalReveal);
            }
        }

        StoryPhase::RivalReveal => {
            // Mysterious hooded rival strides menacingly out of the mist toward the meditating hero
            let t = (director.phase_timer / 3.6).clamp(0.0, 1.0);
            rival_tf.translation = Vec3::new(0.0, 0.0, 8.6 - t * 5.2);
            rival_tf.rotation = Quat::from_rotation_y(std::f32::consts::PI);
            if director.phase_timer > 3.6 {
                director.transition(StoryPhase::KundaliniVision);
            }
        }

        StoryPhase::KundaliniVision => {
            // Golden Kundalini rises along Hero's spine through all 7 chakras!
            let p = (director.phase_timer / 3.4).clamp(0.0, 1.0);
            director.kundalini_progress = p;
            if (director.phase_timer * 10.0) as i32 != ((director.phase_timer - raw_dt) * 10.0) as i32 {
                let spine_y = 0.55 + p * 1.15;
                spawn_burst(
                    &mut commands,
                    &vfx,
                    hero_tf.translation + Vec3::new(0.0, spine_y, -0.05),
                    4,
                    vfx.gold_mat.clone(),
                    (0.5, 2.2),
                );
            }
            if director.phase_timer > 4.6 {
                spawn_shockwave(
                    &mut commands,
                    &vfx,
                    hero_tf.translation + Vec3::Y * 1.1,
                    vfx.gold_mat.clone(),
                    4.5,
                    0.55,
                );
                director.transition(StoryPhase::CombatLive);
            }
        }

        StoryPhase::CombatLive => {
            // Decay timers
            director.dhyana_surge_timer = (director.dhyana_surge_timer - dt).max(0.0);
            director.hero_attack_timer = (director.hero_attack_timer - dt).max(0.0);
            director.hero_dodge_timer = (director.hero_dodge_timer - dt).max(0.0);
            director.hero_hit_timer = (director.hero_hit_timer - dt).max(0.0);
            director.rival_hit_timer = (director.rival_hit_timer - dt).max(0.0);
            director.rival_attack_timer = (director.rival_attack_timer - dt).max(0.0);
            director.combo_decay_timer = (director.combo_decay_timer - dt).max(0.0);
            if director.combo_decay_timer <= 0.0 {
                director.combo_count = 0;
            }
            // Gentle natural Dhyāna focus regen
            director.dhyana_energy = (director.dhyana_energy + dt * 4.5).min(100.0);

            let to_rival = Vec3::new(
                rival_tf.translation.x - hero_tf.translation.x,
                0.0,
                rival_tf.translation.z - hero_tf.translation.z,
            );
            let dist = to_rival.length().max(0.001);
            let fwd_to_rival = to_rival / dist;
            let right_dir = Vec3::new(-fwd_to_rival.z, 0.0, fwd_to_rival.x);

            // 1. Hero Actions
            if ext.dhyana_surge && director.dhyana_energy >= 30.0 && director.dhyana_surge_timer <= 0.0 {
                director.dhyana_energy = (director.dhyana_energy - 30.0).max(0.0);
                director.dhyana_surge_timer = 7.0;
                director.hero_hp = (director.hero_hp + 15.0).min(director.hero_max_hp);
                director.emit_audio("dhyana_surge");
                spawn_shockwave(
                    &mut commands,
                    &vfx,
                    hero_tf.translation + Vec3::Y * 1.0,
                    vfx.gold_mat.clone(),
                    3.8,
                    0.45,
                );
                spawn_burst(
                    &mut commands,
                    &vfx,
                    hero_tf.translation + Vec3::Y * 1.2,
                    18,
                    vfx.gold_mat.clone(),
                    (1.5, 4.5),
                );
            }

            if ext.dodge && director.hero_dodge_timer <= 0.0 && director.hero_hit_timer <= 0.0 {
                director.hero_dodge_timer = 0.42;
                let mut d = fwd_to_rival * ext.move_y + right_dir * ext.move_x;
                if d.length_squared() < 0.05 {
                    d = right_dir * 0.8 - fwd_to_rival * 0.6;
                }
                director.hero_dodge_dir = d.normalize();
                director.emit_audio("dodge_whoosh");
                spawn_burst(
                    &mut commands,
                    &vfx,
                    hero_tf.translation + Vec3::Y * 0.8,
                    10,
                    vfx.gold_mat.clone(),
                    (1.0, 3.0),
                );
            }

            if (ext.light_attack || ext.heavy_attack)
                && director.hero_attack_timer <= 0.0
                && director.hero_dodge_timer <= 0.0
                && director.hero_hit_timer <= 0.0
            {
                let is_heavy = ext.heavy_attack;
                director.hero_attack_is_heavy = is_heavy;
                director.hero_attack_timer = if is_heavy { 0.68 } else { 0.42 };
                director.hero_hit_dealt = false;
                director.emit_audio(if is_heavy { "heavy_swing" } else { "light_swing" });
            }

            // 2. Hero Movement & Facing
            if director.hero_dodge_timer > 0.0 {
                hero_tf.translation += director.hero_dodge_dir * 7.8 * dt;
            } else if director.hero_attack_timer > 0.0 {
                // Step-in combat lunge toward rival when striking!
                if dist > 1.45 {
                    hero_tf.translation += fwd_to_rival * 3.6 * dt;
                }
                let target_rot = Quat::from_rotation_y(fwd_to_rival.x.atan2(fwd_to_rival.z));
                hero_tf.rotation = hero_tf.rotation.slerp(target_rot, (14.0 * dt).min(1.0));
            } else if director.hero_hit_timer <= 0.0 {
                let move_vec = fwd_to_rival * ext.move_y + right_dir * ext.move_x;
                if move_vec.length_squared() > 0.02 {
                    let dir = move_vec.normalize();
                    let speed = if director.dhyana_surge_timer > 0.0 { 5.4 } else { 4.4 };
                    hero_tf.translation += dir * speed * dt;
                    let face = if dist < 5.0 { fwd_to_rival } else { dir };
                    let target_rot = Quat::from_rotation_y(face.x.atan2(face.z));
                    hero_tf.rotation = hero_tf.rotation.slerp(target_rot, (10.0 * dt).min(1.0));
                } else {
                    let target_rot = Quat::from_rotation_y(fwd_to_rival.x.atan2(fwd_to_rival.z));
                    hero_tf.rotation = hero_tf.rotation.slerp(target_rot, (8.0 * dt).min(1.0));
                }
            }

            // 3. Resolve Hero Strike Impact
            if director.hero_attack_timer > 0.0 && !director.hero_hit_dealt {
                let hit_window = if director.hero_attack_is_heavy { 0.34 } else { 0.22 };
                if director.hero_attack_timer <= hit_window {
                    director.hero_hit_dealt = true;
                    if dist < 2.65 {
                        let surge_mult = if director.dhyana_surge_timer > 0.0 { 1.45 } else { 1.0 };
                        let dmg = (if director.hero_attack_is_heavy { 14.0 } else { 7.5 }) * surge_mult;
                        director.rival_hp = (director.rival_hp - dmg).max(4.0);
                        director.dhyana_energy = (director.dhyana_energy + 10.0).min(100.0);
                        director.rival_hit_timer = 0.42;
                        director.rival_windup_timer = 0.0;
                        director.combo_count += 1;
                        director.combo_decay_timer = 3.2;
                        director.camera_shake = if director.hero_attack_is_heavy { 0.26 } else { 0.13 };
                        let hit_sfx = if director.hero_attack_is_heavy {
                            "heavy_hit"
                        } else {
                            "light_hit"
                        };
                        director.emit_audio(hit_sfx);

                        let impact_pt = rival_tf.translation + Vec3::Y * 1.25 - fwd_to_rival * 0.25;
                        spawn_burst(
                            &mut commands,
                            &vfx,
                            impact_pt,
                            if director.hero_attack_is_heavy { 20 } else { 10 },
                            vfx.gold_mat.clone(),
                            (1.8, 5.2),
                        );
                        if director.hero_attack_is_heavy || director.dhyana_surge_timer > 0.0 {
                            spawn_shockwave(
                                &mut commands,
                                &vfx,
                                impact_pt,
                                vfx.gold_mat.clone(),
                                2.4,
                                0.35,
                            );
                        }
                        // Knockback rival cleanly
                        rival_tf.translation += fwd_to_rival * (if director.hero_attack_is_heavy { 0.75 } else { 0.30 });

                        // Trigger Dramatic Slow-Mo QTE + X-Ray Impact Moments at Story Thresholds!
                        if director.rival_hp <= 12.0 && !director.qte_triggered_finisher {
                            director.qte_triggered_finisher = true;
                            director.qte_kind = QteKind::KnockoutFinisher;
                            director.qte_duration = 3.2;
                            director.transition(StoryPhase::QtePrompt);
                            return;
                        } else if director.rival_hp <= 38.0 && !director.qte_triggered_2 {
                            director.qte_triggered_2 = true;
                            director.qte_kind = QteKind::HiddenPowerCounter;
                            director.qte_duration = 2.9;
                            director.transition(StoryPhase::QtePrompt);
                            return;
                        } else if director.rival_hp <= 70.0 && !director.qte_triggered_1 {
                            director.qte_triggered_1 = true;
                            director.qte_kind = QteKind::CounterStrike;
                            director.qte_duration = 2.9;
                            director.transition(StoryPhase::QtePrompt);
                            return;
                        }
                    }
                }
            }

            // 4. Mysterious Rival AI (circles, closes distance, telegraphs heavy dark strikes)
            let rival_face = (-fwd_to_rival).x.atan2((-fwd_to_rival).z);
            rival_tf.rotation = rival_tf
                .rotation
                .slerp(Quat::from_rotation_y(rival_face), (8.0 * dt).min(1.0));

            if director.rival_hit_timer <= 0.0 {
                if director.rival_windup_timer > 0.0 {
                    director.rival_windup_timer -= dt;
                    // Crimson telegraph sparks around Rival's hands!
                    if (director.rival_windup_timer * 16.0) as i32
                        != ((director.rival_windup_timer + dt) * 16.0) as i32
                    {
                        spawn_burst(
                            &mut commands,
                            &vfx,
                            rival_tf.translation + Vec3::Y * 1.25,
                            3,
                            vfx.crimson_mat.clone(),
                            (0.6, 2.2),
                        );
                    }
                    if director.rival_windup_timer <= 0.0 {
                        director.rival_attack_timer = 0.52;
                        director.rival_attack_hit_dealt = false;
                        director.emit_audio("rival_swing");
                    }
                } else if director.rival_attack_timer > 0.0 {
                    if dist > 1.35 {
                        rival_tf.translation -= fwd_to_rival * 3.8 * dt;
                    }
                    if !director.rival_attack_hit_dealt && director.rival_attack_timer <= 0.28 {
                        director.rival_attack_hit_dealt = true;
                        if dist < 2.45 && director.hero_dodge_timer <= 0.0 {
                            director.hero_hp = (director.hero_hp - 9.0).max(18.0);
                            director.hero_hit_timer = 0.36;
                            director.camera_shake = 0.24;
                            director.combo_count = 0;
                            director.emit_audio("hero_hit");
                            spawn_burst(
                                &mut commands,
                                &vfx,
                                hero_tf.translation + Vec3::Y * 1.2,
                                14,
                                vfx.crimson_mat.clone(),
                                (1.5, 4.2),
                            );
                            hero_tf.translation -= fwd_to_rival * 0.55;
                        }
                    }
                } else {
                    director.rival_ai_timer -= dt;
                    if dist > 2.35 {
                        // Stalk toward hero
                        rival_tf.translation -= fwd_to_rival * 2.55 * dt;
                    } else {
                        // Menacing combat circle strafe
                        rival_tf.translation += right_dir * (director.rival_strafe_sign * 1.45 * dt);
                    }
                    if director.rival_ai_timer <= 0.0 && dist < 3.2 {
                        director.rival_windup_timer = 0.72;
                        director.rival_ai_timer = 2.1;
                        director.rival_strafe_sign = -director.rival_strafe_sign;
                    }
                }
            }

            // Soft separation so models never clip into each other + arena boundary clamp
            let sep = rival_tf.translation - hero_tf.translation;
            let flat_sep = Vec3::new(sep.x, 0.0, sep.z);
            let min_dist = 1.25;
            if flat_sep.length() < min_dist && flat_sep.length() > 0.001 {
                let push = flat_sep.normalize() * (min_dist - flat_sep.length()) * 0.5;
                hero_tf.translation -= push;
                rival_tf.translation += push;
            }
            for tf in [&mut hero_tf, &mut rival_tf] {
                let r = Vec2::new(tf.translation.x, tf.translation.z);
                if r.length() > ARENA_RADIUS {
                    let clamped = r.normalize() * ARENA_RADIUS;
                    tf.translation.x = clamped.x;
                    tf.translation.z = clamped.y;
                }
            }
        }

        StoryPhase::QtePrompt => {
            // Position combatants close for dramatic slow-mo clash
            let to_r = Vec3::new(
                rival_tf.translation.x - hero_tf.translation.x,
                0.0,
                rival_tf.translation.z - hero_tf.translation.z,
            );
            let fwd = to_r.normalize_or_zero();
            if fwd.length_squared() > 0.1 {
                hero_tf.rotation = Quat::from_rotation_y(fwd.x.atan2(fwd.z));
                rival_tf.rotation = Quat::from_rotation_y((-fwd.x).atan2(-fwd.z));
                if to_r.length() > 1.75 {
                    hero_tf.translation = hero_tf.translation.lerp(rival_tf.translation - fwd * 1.55, 6.0 * raw_dt);
                }
            }

            if ext.qte_press || ext.light_attack || ext.heavy_attack {
                // QTE SUCCESS -> Launch Signature Slow-Mo X-Ray Impact Shot!
                let dmg = director.qte_kind.damage();
                director.rival_hp = (director.rival_hp - dmg).max(0.0);
                director.dhyana_energy = (director.dhyana_energy + 25.0).min(100.0);
                director.combo_count += 3;
                director.combo_decay_timer = 4.0;
                director.transition(StoryPhase::XRayImpact);

                let hit_center = rival_tf.translation + Vec3::Y * 1.25;
                spawn_burst(&mut commands, &vfx, hit_center, 28, vfx.cyan_mat.clone(), (1.5, 5.5));
                spawn_burst(&mut commands, &vfx, hit_center, 24, vfx.gold_mat.clone(), (2.0, 6.5));
                spawn_shockwave(&mut commands, &vfx, hit_center, vfx.cyan_mat.clone(), 4.2, 0.75);
                spawn_shockwave(&mut commands, &vfx, hit_center, vfx.gold_mat.clone(), 5.5, 0.90);
            } else if director.phase_timer >= director.qte_duration {
                // Missed QTE -> rival clips hero, combat continues (never soft-locked; finisher can re-trigger!)
                director.hero_hp = (director.hero_hp - 8.0).max(20.0);
                if director.qte_kind == QteKind::KnockoutFinisher {
                    director.qte_triggered_finisher = false;
                }
                director.transition(StoryPhase::CombatLive);
            }
        }

        StoryPhase::XRayImpact => {
            // 0.0 -> 0.35s: dramatic near-freeze hitstop on glowing X-Ray skeleton impact
            // 0.35 -> 1.65s: explosive slow-mo follow-through knockback!
            let to_r = Vec3::new(
                rival_tf.translation.x - hero_tf.translation.x,
                0.0,
                rival_tf.translation.z - hero_tf.translation.z,
            );
            let fwd = to_r.normalize_or_zero();
            if director.phase_timer > 0.35 && director.phase_timer < 1.25 {
                rival_tf.translation += fwd * 2.2 * raw_dt;
                let r = Vec2::new(rival_tf.translation.x, rival_tf.translation.z);
                if r.length() > ARENA_RADIUS {
                    let clamped = r.normalize() * ARENA_RADIUS;
                    rival_tf.translation.x = clamped.x;
                    rival_tf.translation.z = clamped.y;
                }
            }
            if director.phase_timer > 1.70 {
                if director.qte_kind == QteKind::KnockoutFinisher || director.rival_hp <= 0.5 {
                    director.rival_hp = 0.0;
                    director.transition(StoryPhase::KnockoutOutro);
                } else {
                    director.transition(StoryPhase::CombatLive);
                }
            }
        }

        StoryPhase::KnockoutOutro => {
            // Rival lies knocked out on the stone floor; Hero stands in calm dignity
            let to_r = Vec3::new(
                rival_tf.translation.x - hero_tf.translation.x,
                0.0,
                rival_tf.translation.z - hero_tf.translation.z,
            );
            let fwd = to_r.normalize_or_zero();
            if fwd.length_squared() > 0.05 {
                hero_tf.rotation = hero_tf
                    .rotation
                    .slerp(Quat::from_rotation_y(fwd.x.atan2(fwd.z)), 4.0 * raw_dt);
            }
        }
    }
}

fn update_character_animations(
    director: Res<GameDirector>,
    ext: Res<ExternalInput>,
    mut animators: Query<(&mut CharacterAnimator, &mut AnimationPlayer, &mut AnimationTransitions)>,
) {
    for (mut anim, mut player, mut trans) in &mut animators {
        let (target_clip, repeat, speed) = if !anim.is_rival {
            match director.phase {
                StoryPhase::TitleScreen | StoryPhase::IntroMeditation | StoryPhase::RivalReveal => {
                    ("Meditate", true, 0.75)
                }
                StoryPhase::KundaliniVision => {
                    if director.phase_timer < 2.2 {
                        ("Meditate", true, 0.9)
                    } else {
                        ("Awaken", false, 0.95)
                    }
                }
                StoryPhase::QtePrompt => ("HeavyAttack", false, 0.25),
                StoryPhase::XRayImpact => ("HeavyAttack", false, 0.35),
                StoryPhase::KnockoutOutro => ("Idle", true, 0.70),
                StoryPhase::CombatLive => {
                    if director.hero_hit_timer > 0.0 {
                        ("HitReact", false, 1.1)
                    } else if director.hero_dodge_timer > 0.0 {
                        ("Dodge", false, 1.4)
                    } else if director.hero_attack_timer > 0.0 {
                        if director.hero_attack_is_heavy {
                            ("HeavyAttack", false, 1.25)
                        } else {
                            ("LightAttack", false, 1.45)
                        }
                    } else if ext.move_x.abs() > 0.1 || ext.move_y.abs() > 0.1 {
                        ("Run", true, 1.35)
                    } else {
                        ("Idle", true, 1.0)
                    }
                }
            }
        } else {
            match director.phase {
                StoryPhase::TitleScreen | StoryPhase::IntroMeditation => ("Idle", true, 0.8),
                StoryPhase::RivalReveal => ("Run", true, 0.75),
                StoryPhase::KundaliniVision => ("Idle", true, 0.85),
                StoryPhase::QtePrompt => ("HeavyAttack", false, 0.20),
                StoryPhase::XRayImpact => ("HitReact", false, 0.25),
                StoryPhase::KnockoutOutro => ("Knockout", false, 0.95),
                StoryPhase::CombatLive => {
                    if director.rival_hit_timer > 0.0 {
                        ("HitReact", false, 1.15)
                    } else if director.rival_attack_timer > 0.0 {
                        ("HeavyAttack", false, 1.25)
                    } else if director.rival_windup_timer > 0.0 {
                        ("HeavyAttack", false, 0.55)
                    } else {
                        ("Idle", true, 1.0)
                    }
                }
            }
        };

        if anim.current != target_clip {
            if let Some(&idx) = anim.clips.get(target_clip) {
                let active = trans.play(&mut player, idx, Duration::from_millis(160));
                active.set_speed(speed);
                if repeat {
                    active.repeat();
                }
                anim.current = target_clip.to_string();
            }
        } else {
            for (_, active) in player.playing_animations_mut() {
                active.set_speed(speed * director.time_scale.max(0.22));
            }
        }
    }
}

fn compute_natural_blink_weight(t: f32) -> f32 {
    if !t.is_finite() || t < 0.0 {
        return 0.0;
    }
    // Organic human blink cycle (~3.4s period: 70ms close, 30ms hold, 110ms open, with an occasional double-blink every 3rd cycle)
    let cycle_idx = (t / 3.4).floor() as u32;
    let phase = t.rem_euclid(3.4);
    let single_pulse = |local_t: f32| -> f32 {
        if local_t < 0.0 {
            0.0
        } else if local_t < 0.07 {
            let u = local_t / 0.07;
            u * u * (3.0 - 2.0 * u)
        } else if local_t < 0.10 {
            1.0
        } else if local_t < 0.21 {
            let u = 1.0 - (local_t - 0.10) / 0.11;
            u * u * (3.0 - 2.0 * u)
        } else {
            0.0
        }
    };
    let primary = single_pulse(phase);
    if cycle_idx % 3 == 0 {
        primary.max(single_pulse(phase - 0.28))
    } else {
        primary
    }
}

fn update_character_eye_blink(
    time: Res<Time>,
    director: Res<GameDirector>,
    mut morphs: Query<&mut MorphWeights>,
) {
    // Keep eyes softly closed (0.88) during deep meditation before Kundalini awakens; blink naturally otherwise!
    let target_w = match director.phase {
        StoryPhase::TitleScreen | StoryPhase::IntroMeditation => 0.88,
        StoryPhase::KundaliniVision if director.phase_timer < 1.8 => 0.88,
        _ => compute_natural_blink_weight(time.elapsed_secs()),
    };
    for mut mw in &mut morphs {
        let weights = mw.weights_mut();
        if let Some(w0) = weights.first_mut() {
            *w0 = target_w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_blink_weight_covers_close_hold_open_rest_and_double_blink() {
        // Invalid / negative boundary guards
        assert_eq!(compute_natural_blink_weight(-1.0), 0.0);
        assert_eq!(compute_natural_blink_weight(f32::NAN), 0.0);

        // Start of cycle 0: eyes open
        assert!(compute_natural_blink_weight(0.0).abs() < 1e-5);

        // Mid-closing ramp (35ms into 70ms close -> smoothstep 0.5)
        let mid_close = compute_natural_blink_weight(0.035);
        assert!((mid_close - 0.5).abs() < 1e-4, "expected ~0.5, got {mid_close}");

        // Hold plateau (70ms..100ms)
        assert_eq!(compute_natural_blink_weight(0.07), 1.0);
        assert_eq!(compute_natural_blink_weight(0.085), 1.0);

        // Mid-opening ramp (55ms into 110ms open -> smoothstep 0.5)
        let mid_open = compute_natural_blink_weight(0.155);
        assert!((mid_open - 0.5).abs() < 1e-4, "expected ~0.5, got {mid_open}");

        // Post-primary pulse gap before double-blink at 0.28s
        assert_eq!(compute_natural_blink_weight(0.24), 0.0);

        // Cycle 0 (0 % 3 == 0) double-blink hold plateau (0.28 + 0.085 = 0.365s)
        assert_eq!(compute_natural_blink_weight(0.365), 1.0);

        // Rest period during cycle 0
        assert_eq!(compute_natural_blink_weight(1.5), 0.0);

        // Cycle 1 (1 % 3 != 0): primary blink fires, second pulse does NOT fire
        assert_eq!(compute_natural_blink_weight(3.4 + 0.085), 1.0);
        assert_eq!(compute_natural_blink_weight(3.4 + 0.365), 0.0);

        // Cycle 3 (3 % 3 == 0): double-blink fires again
        assert_eq!(compute_natural_blink_weight(3.4 * 3.0 + 0.365), 1.0);
    }
}

fn update_xray_and_atmosphere(
    director: Res<GameDirector>,
    hero_q: Query<&Transform, (With<HeroRoot>, Without<XRayRigRoot>, Without<RivalRoot>, Without<KundaliniBeam>)>,
    rival_q: Query<&Transform, (With<RivalRoot>, Without<XRayRigRoot>, Without<HeroRoot>, Without<KundaliniBeam>)>,
    mut xray_q: Query<(&mut Transform, &mut Visibility), (With<XRayRigRoot>, Without<KundaliniBeam>)>,
    mut beam_q: Query<(&mut Transform, &mut Visibility, &KundaliniBeam), Without<XRayRigRoot>>,
    mut clear_color: ResMut<ClearColor>,
    mut fog_q: Query<&mut DistanceFog, With<MainCamera>>,
) {
    let Ok(hero_tf) = hero_q.get_single() else {
        return;
    };
    let Ok(rival_tf) = rival_q.get_single() else {
        return;
    };

    if let Ok((mut xtf, mut xvis)) = xray_q.get_single_mut() {
        match director.phase {
            StoryPhase::KundaliniVision => {
                *xvis = Visibility::Visible;
                // Position anatomical Kundalini Spine right on the meditating Hero's back!
                let seat_y = if director.phase_timer < 2.4 { -0.58 } else { -0.10 };
                xtf.translation = hero_tf.translation + Vec3::new(0.0, seat_y, -0.04);
                xtf.rotation = hero_tf.rotation;
                xtf.scale = Vec3::splat(1.06);
            }
            StoryPhase::XRayImpact => {
                *xvis = Visibility::Visible;
                // Snap glowing X-Ray Ribcage & Spine directly onto the Rival during impact!
                xtf.translation = rival_tf.translation + Vec3::new(0.0, 0.03, 0.0);
                xtf.rotation = rival_tf.rotation;
                xtf.scale = Vec3::splat(1.09);
            }
            _ => {
                *xvis = Visibility::Hidden;
            }
        }
    }

    // Rising golden Kundalini ring along Hero's spine during awakening!
    if let Ok((mut btf, mut bvis, beam)) = beam_q.get_single_mut() {
        if director.phase == StoryPhase::KundaliniVision {
            *bvis = Visibility::Visible;
            let y = beam.base_y + director.kundalini_progress * 1.45;
            btf.translation = hero_tf.translation + Vec3::new(0.0, y, 0.0);
            let pulse = 0.65 + (director.phase_timer * 8.0).sin() * 0.14;
            btf.scale = Vec3::new(pulse, 1.0, pulse);
        } else if director.dhyana_surge_timer > 0.0 && director.phase == StoryPhase::CombatLive {
            *bvis = Visibility::Visible;
            btf.translation = hero_tf.translation + Vec3::new(0.0, 0.08, 0.0);
            let pulse = 1.65 + (director.phase_timer * 5.0).sin() * 0.12;
            btf.scale = Vec3::new(pulse, 0.5, pulse);
        } else {
            *bvis = Visibility::Hidden;
        }
    }

    // Dramatic atmosphere shift for X-Ray / Kundalini Inner-Mind Vision
    let x = director.xray_intensity;
    clear_color.0 = Color::srgb(
        0.035 * (1.0 - x) + 0.006 * x,
        0.045 * (1.0 - x) + 0.018 * x,
        0.085 * (1.0 - x) + 0.055 * x,
    );
    if let Ok(mut fog) = fog_q.get_single_mut() {
        fog.color = Color::srgba(
            0.055 * (1.0 - x) + 0.008 * x,
            0.070 * (1.0 - x) + 0.025 * x,
            0.125 * (1.0 - x) + 0.072 * x,
            1.0,
        );
    }
}

/// God-of-War Close Over-the-Shoulder Third-Person Camera + Cinematic Cutscene Choreography!
fn update_camera_rig(
    time: Res<Time>,
    director: Res<GameDirector>,
    hero_q: Query<&Transform, (With<HeroRoot>, Without<MainCamera>, Without<RivalRoot>)>,
    rival_q: Query<&Transform, (With<RivalRoot>, Without<MainCamera>, Without<HeroRoot>)>,
    mut cam_q: Query<&mut Transform, With<MainCamera>>,
    mut rig: ResMut<CameraRig>,
) {
    let dt = time.delta_secs().min(0.05);
    let Ok(hero_tf) = hero_q.get_single() else {
        return;
    };
    let Ok(rival_tf) = rival_q.get_single() else {
        return;
    };
    let Ok(mut cam_tf) = cam_q.get_single_mut() else {
        return;
    };

    let h = hero_tf.translation;
    let r = rival_tf.translation;
    let to_r = Vec3::new(r.x - h.x, 0.0, r.z - h.z).normalize_or_zero();
    let fwd = if to_r.length_squared() > 0.01 { to_r } else { Vec3::Z };
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);

    let (desired_pos, desired_look, damp) = match director.phase {
        StoryPhase::TitleScreen => {
            // Heroic close low-angle cinematic orbit around the meditating Hero
            let a = time.elapsed_secs() * 0.28;
            let pos = h + Vec3::new(a.sin() * 2.85, 1.32, a.cos() * 2.85);
            let look = h + Vec3::new(0.0, 0.88, 0.0);
            (pos, look, 5.0)
        }
        StoryPhase::IntroMeditation => {
            let t = (director.phase_timer / 3.8).clamp(0.0, 1.0);
            let pos = h + Vec3::new(1.55 * (1.0 - t * 0.6), 1.08 + t * 0.15, 2.35 - t * 0.55);
            let look = h + Vec3::new(0.0, 0.85, 0.0);
            (pos, look, 4.5)
        }
        StoryPhase::RivalReveal => {
            // Dramatic over-the-shoulder reveal framing the approaching hooded Rival!
            let pos = h - fwd * 1.95 + right * 0.68 + Vec3::Y * 1.25;
            let look = r + Vec3::Y * 1.35;
            (pos, look, 5.5)
        }
        StoryPhase::KundaliniVision => {
            // Push tight behind Hero's back to showcase Kundalini surging up the spine!
            let p = director.kundalini_progress;
            let pos = h - fwd * (1.65 - p * 0.25) + right * 0.18 + Vec3::Y * (0.95 + p * 0.45);
            let look = h + Vec3::Y * (0.72 + p * 0.68);
            (pos, look, 7.5)
        }
        StoryPhase::CombatLive => {
            // SIGNATURE GOD OF WAR CLOSE OVER-THE-SHOULDER CAMERA!
            // Full-sized Hero fills left-foreground (~60% frame height), Rival framed cleanly ahead!
            let pos = h - fwd * 2.65 + right * 0.58 + Vec3::Y * 1.56;
            let look = h.lerp(r, 0.52) + Vec3::Y * 1.32;
            (pos, look, 8.5)
        }
        StoryPhase::QtePrompt => {
            // Tight dramatic low-angle side-combat close-up during Slow-Mo QTE!
            let mid = h.lerp(r, 0.5);
            let pos = mid + right * 2.15 - fwd * 0.85 + Vec3::Y * 1.25;
            let look = mid + Vec3::Y * 1.22;
            (pos, look, 10.0)
        }
        StoryPhase::XRayImpact => {
            // Ultra-close dramatic X-Ray impact angle locked right onto Rival's ribcage & spine!
            let zoom = 1.75 + (director.phase_timer * 0.35).min(0.45);
            let pos = r + right * zoom - fwd * 0.95 + Vec3::Y * 1.32;
            let look = r + Vec3::Y * 1.24;
            (pos, look, 14.0)
        }
        StoryPhase::KnockoutOutro => {
            let a = director.phase_timer * 0.38;
            let mid = h.lerp(r, 0.45);
            let pos = mid + Vec3::new(a.cos() * 3.8, 1.85, a.sin() * 3.8);
            let look = mid + Vec3::Y * 0.95;
            (pos, look, 4.0)
        }
    };

    let alpha = 1.0 - (-damp * dt).exp();
    rig.pos = rig.pos.lerp(desired_pos, alpha);
    rig.look_at = rig.look_at.lerp(desired_look, alpha);

    // Add visceral combat impact camera shake
    let shake = if director.camera_shake > 0.001 {
        let s = director.camera_shake * 0.22;
        let t = time.elapsed_secs() * 55.0;
        Vec3::new((t * 1.3).sin() * s, (t * 1.9).cos() * s, 0.0)
    } else {
        Vec3::ZERO
    };

    *cam_tf = Transform::from_translation(rig.pos + shake).looking_at(rig.look_at, Vec3::Y);
}

fn update_lights_and_particles(
    mut commands: Commands,
    time: Res<Time>,
    director: Res<GameDirector>,
    vfx: Res<VfxAssets>,
    mut ember_timer: ResMut<AmbientEmberTimer>,
    hero_q: Query<&Transform, (With<HeroRoot>, Without<HeroAuraLight>, Without<RivalAuraLight>)>,
    rival_q: Query<&Transform, (With<RivalRoot>, Without<HeroAuraLight>, Without<RivalAuraLight>)>,
    mut hero_light: Query<(&mut Transform, &mut PointLight), (With<HeroAuraLight>, Without<RivalAuraLight>)>,
    mut rival_light: Query<(&mut Transform, &mut PointLight), (With<RivalAuraLight>, Without<HeroAuraLight>)>,
    mut braziers: Query<(&BrazierLight, &mut PointLight, &Transform), (Without<HeroAuraLight>, Without<RivalAuraLight>)>,
    mut sparks: Query<(Entity, &mut SparkParticle, &mut Transform), (Without<HeroRoot>, Without<RivalRoot>, Without<HeroAuraLight>, Without<RivalAuraLight>, Without<BrazierLight>)>,
    mut rings: Query<(Entity, &mut ShockwaveRing, &mut Transform), (Without<SparkParticle>, Without<HeroRoot>, Without<RivalRoot>, Without<HeroAuraLight>, Without<RivalAuraLight>, Without<BrazierLight>)>,
) {
    let dt = time.delta_secs().min(0.05);
    let t = time.elapsed_secs();

    // Sync Hero & Rival spiritual aura lights
    if let (Ok(htf), Ok((mut ltf, mut pl))) = (hero_q.get_single(), hero_light.get_single_mut()) {
        ltf.translation = htf.translation + Vec3::Y * 1.25;
        let boost = match director.phase {
            StoryPhase::KundaliniVision => 95000.0 * (0.4 + director.kundalini_progress),
            StoryPhase::XRayImpact => 120000.0,
            _ if director.dhyana_surge_timer > 0.0 => 65000.0,
            _ => 18000.0 + (t * 3.0).sin() * 4000.0,
        };
        pl.intensity = boost;
    }

    if let (Ok(rtf), Ok((mut ltf, mut pl))) = (rival_q.get_single(), rival_light.get_single_mut()) {
        ltf.translation = rtf.translation + Vec3::Y * 1.30;
        pl.intensity = if director.rival_knocked_out {
            2500.0
        } else if director.rival_windup_timer > 0.0 {
            85000.0
        } else if director.phase == StoryPhase::XRayImpact {
            110000.0
        } else {
            16000.0 + (t * 4.0).cos() * 3500.0
        };
        pl.color = if director.phase == StoryPhase::XRayImpact {
            Color::srgb(0.28, 0.88, 1.0)
        } else {
            Color::srgb(0.95, 0.14, 0.36)
        };
    }

    // Flicker sanctuary braziers + emit ambient rising fire embers
    ember_timer.0 += dt;
    let emit_embers = ember_timer.0 > 0.18;
    if emit_embers {
        ember_timer.0 = 0.0;
    }
    let mut rng = rand::thread_rng();
    for (b, mut pl, btf) in &mut braziers {
        let flicker = 1.0 + (t * 7.5 + b.phase).sin() * 0.12 + (t * 15.3 + b.phase).cos() * 0.07;
        pl.intensity = b.base_intensity * flicker * (1.0 - director.xray_intensity * 0.72);
        if emit_embers && rng.gen_bool(0.45) {
            commands.spawn((
                SparkParticle {
                    vel: Vec3::new(rng.gen_range(-0.35..0.35), rng.gen_range(0.9..1.8), rng.gen_range(-0.35..0.35)),
                    life: 1.4,
                    max_life: 1.4,
                    base_scale: rng.gen_range(0.45..0.85),
                },
                Mesh3d(vfx.spark_mesh.clone()),
                MeshMaterial3d(vfx.ember_mat.clone()),
                Transform::from_translation(btf.translation + Vec3::new(rng.gen_range(-0.2..0.2), -0.25, rng.gen_range(-0.2..0.2))),
            ));
        }
    }

    // Update spark particles
    for (ent, mut sp, mut tf) in &mut sparks {
        sp.life -= dt;
        if sp.life <= 0.0 {
            commands.entity(ent).despawn();
            continue;
        }
        tf.translation += sp.vel * dt;
        sp.vel.y -= 1.2 * dt;
        let frac = (sp.life / sp.max_life).clamp(0.0, 1.0);
        tf.scale = Vec3::splat(sp.base_scale * frac);
    }

    // Update expanding shockwave rings
    for (ent, mut ring, mut tf) in &mut rings {
        ring.life -= dt;
        if ring.life <= 0.0 {
            commands.entity(ent).despawn();
            continue;
        }
        let p = 1.0 - (ring.life / ring.max_life).clamp(0.0, 1.0);
        let s = 0.2 + p * ring.max_scale;
        tf.scale = Vec3::new(s, 0.35 * (1.0 - p * 0.7), s);
    }
}

fn sync_hud_bridge(mut director: ResMut<GameDirector>) {
    let qte_progress = if director.phase == StoryPhase::QtePrompt && director.qte_duration > 0.0 {
        (1.0 - director.phase_timer / director.qte_duration).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let audio_event = std::mem::take(&mut director.pending_audio_event);
    push_hud_snapshot(&HudSnapshot {
        phase: director.phase.as_str(),
        hero_hp: director.hero_hp,
        hero_max_hp: director.hero_max_hp,
        dhyana_energy: director.dhyana_energy,
        rival_hp: director.rival_hp,
        rival_max_hp: director.rival_max_hp,
        qte_active: director.phase == StoryPhase::QtePrompt,
        qte_label: director.qte_kind.label().to_string(),
        qte_progress,
        xray_intensity: director.xray_intensity,
        kundalini_progress: director.kundalini_progress,
        combo_count: director.combo_count,
        subtitle: director.subtitle.clone(),
        audio_event,
    });
}
