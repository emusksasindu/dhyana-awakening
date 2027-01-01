use bevy::prelude::*;

use crate::state::{GameDirector, StoryPhase};

#[derive(Component)]
struct TitleOverlay;

#[derive(Component)]
struct KnockoutOverlay;

#[derive(Component)]
struct CombatHudRoot;

#[derive(Component)]
struct HeroHpFill;

#[derive(Component)]
struct HeroHpText;

#[derive(Component)]
struct DhyanaFill;

#[derive(Component)]
struct DhyanaText;

#[derive(Component)]
struct RivalHpFill;

#[derive(Component)]
struct ComboBadge;

#[derive(Component)]
struct SubtitleBox;

#[derive(Component)]
struct SubtitleText;

#[derive(Component)]
struct SkipHintText;

#[derive(Component)]
struct QteOverlay;

#[derive(Component)]
struct QteLabelText;

#[derive(Component)]
struct QteBarFill;

#[derive(Component)]
struct ChakraRail;

#[derive(Component)]
struct ChakraOrb(usize);

#[derive(Component)]
struct CinematicBar;

pub struct NativeHudPlugin;

impl Plugin for NativeHudPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_native_hud)
            .add_systems(Update, update_native_hud);
    }
}

fn setup_native_hud(mut commands: Commands) {
    // 1. CINEMATIC LETTERBOX BARS (top & bottom during cutscenes)
    commands.spawn((
        CinematicBar,
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(0.0),
            left: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Px(54.0),
            ..default()
        },
        BackgroundColor(Color::srgba(0.02, 0.02, 0.04, 0.88)),
        Visibility::Hidden,
    ));
    commands.spawn((
        CinematicBar,
        Node {
            position_type: PositionType::Absolute,
            bottom: Val::Px(0.0),
            left: Val::Px(0.0),
            width: Val::Percent(100.0),
            height: Val::Px(54.0),
            ..default()
        },
        BackgroundColor(Color::srgba(0.02, 0.02, 0.04, 0.88)),
        Visibility::Hidden,
    ));

    // 2. TITLE SCREEN OVERLAY
    commands
        .spawn((
            TitleOverlay,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                row_gap: Val::Px(18.0),
                ..default()
            },
            BackgroundColor(Color::srgba(0.03, 0.04, 0.08, 0.62)),
        ))
        .with_children(|parent| {
            parent.spawn((
                Text::new("DHYANA: THE AWAKENING"),
                TextFont {
                    font_size: 56.0,
                    ..default()
                },
                TextColor(Color::srgb(1.0, 0.84, 0.36)),
            ));
            parent.spawn((
                Text::new("Ancient Sanctuary Martial Arts  |  Kundalini Awakening"),
                TextFont {
                    font_size: 20.0,
                    ..default()
                },
                TextColor(Color::srgb(0.82, 0.87, 0.96)),
            ));
            parent
                .spawn((
                    Node {
                        margin: UiRect::top(Val::Px(24.0)),
                        padding: UiRect::axes(Val::Px(28.0), Val::Px(14.0)),
                        border: UiRect::all(Val::Px(2.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.95, 0.62, 0.12, 0.25)),
                    BorderColor(Color::srgb(1.0, 0.78, 0.28)),
                ))
                .with_children(|btn| {
                    btn.spawn((
                        Text::new("PRESS  [SPACE]  OR  [ENTER]  TO  BEGIN"),
                        TextFont {
                            font_size: 22.0,
                            ..default()
                        },
                        TextColor(Color::srgb(1.0, 0.95, 0.82)),
                    ));
                });
        });

    // 3. COMBAT HUD (Top-left Hero HP + Dhyana, Top-right Rival HP + Combo, Bottom-left controls)
    commands
        .spawn((
            CombatHudRoot,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                ..default()
            },
            Visibility::Hidden,
        ))
        .with_children(|root| {
            // Top-left: Hero Stats
            root.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(20.0),
                    left: Val::Px(24.0),
                    width: Val::Px(290.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    padding: UiRect::all(Val::Px(12.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.04, 0.06, 0.11, 0.78)),
                BorderColor(Color::srgba(1.0, 0.78, 0.30, 0.45)),
            ))
            .with_children(|panel| {
                panel
                    .spawn(Node {
                        justify_content: JustifyContent::SpaceBetween,
                        width: Val::Percent(100.0),
                        ..default()
                    })
                    .with_children(|row| {
                        row.spawn((
                            Text::new("DHYANA WARRIOR"),
                            TextFont { font_size: 15.0, ..default() },
                            TextColor(Color::srgb(1.0, 0.86, 0.44)),
                        ));
                        row.spawn((
                            HeroHpText,
                            Text::new("100"),
                            TextFont { font_size: 15.0, ..default() },
                            TextColor(Color::WHITE),
                        ));
                    });
                // Hero HP Bar
                panel
                    .spawn((
                        Node {
                            width: Val::Percent(100.0),
                            height: Val::Px(14.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.15, 0.18, 0.24, 0.9)),
                    ))
                    .with_children(|bar| {
                        bar.spawn((
                            HeroHpFill,
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.18, 0.82, 0.46)),
                        ));
                    });

                panel
                    .spawn(Node {
                        justify_content: JustifyContent::SpaceBetween,
                        width: Val::Percent(100.0),
                        margin: UiRect::top(Val::Px(4.0)),
                        ..default()
                    })
                    .with_children(|row| {
                        row.spawn((
                            Text::new("DHYANA ENERGY"),
                            TextFont { font_size: 13.0, ..default() },
                            TextColor(Color::srgb(0.55, 0.86, 1.0)),
                        ));
                        row.spawn((
                            DhyanaText,
                            Text::new("0%"),
                            TextFont { font_size: 13.0, ..default() },
                            TextColor(Color::srgb(0.85, 0.95, 1.0)),
                        ));
                    });
                panel
                    .spawn((
                        Node {
                            width: Val::Percent(100.0),
                            height: Val::Px(10.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.12, 0.16, 0.24, 0.9)),
                    ))
                    .with_children(|bar| {
                        bar.spawn((
                            DhyanaFill,
                            Node {
                                width: Val::Percent(0.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.25, 0.78, 1.0)),
                        ));
                    });
            });

            // Top-right: Shadow Rival HP & Combo
            root.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(20.0),
                    right: Val::Px(24.0),
                    width: Val::Px(290.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(8.0),
                    padding: UiRect::all(Val::Px(12.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.08, 0.03, 0.05, 0.78)),
                BorderColor(Color::srgba(0.95, 0.22, 0.26, 0.55)),
            ))
            .with_children(|panel| {
                panel.spawn((
                    Text::new("SHADOW RIVAL"),
                    TextFont { font_size: 15.0, ..default() },
                    TextColor(Color::srgb(1.0, 0.42, 0.42)),
                ));
                panel
                    .spawn((
                        Node {
                            width: Val::Percent(100.0),
                            height: Val::Px(14.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.22, 0.10, 0.12, 0.9)),
                    ))
                    .with_children(|bar| {
                        bar.spawn((
                            RivalHpFill,
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.92, 0.18, 0.22)),
                        ));
                    });
                panel.spawn((
                    ComboBadge,
                    Text::new(""),
                    TextFont { font_size: 20.0, ..default() },
                    TextColor(Color::srgb(1.0, 0.85, 0.25)),
                ));
            });

            // Bottom-left compact keyboard legend
            root.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    bottom: Val::Px(16.0),
                    left: Val::Px(20.0),
                    padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.03, 0.04, 0.08, 0.65)),
            ))
            .with_children(|leg| {
                leg.spawn((
                    Text::new("WASD: Move  |  J: Light  |  K: Heavy  |  Space: Dodge  |  Q/L: Dhyana Surge  |  R: Restart"),
                    TextFont { font_size: 13.0, ..default() },
                    TextColor(Color::srgb(0.80, 0.84, 0.92)),
                ));
            });
        });

    // 4. 7-CHAKRA KUNDALINI RAIL (right side during KundaliniVision)
    let chakra_colors = [
        Color::srgb(0.95, 0.18, 0.18), // Root
        Color::srgb(0.98, 0.48, 0.12), // Sacral
        Color::srgb(0.98, 0.85, 0.15), // Solar Plexus
        Color::srgb(0.18, 0.85, 0.38), // Heart
        Color::srgb(0.20, 0.72, 0.98), // Throat
        Color::srgb(0.45, 0.32, 0.95), // Third Eye
        Color::srgb(0.95, 0.75, 1.00), // Crown
    ];
    commands
        .spawn((
            ChakraRail,
            Node {
                position_type: PositionType::Absolute,
                right: Val::Px(34.0),
                top: Val::Percent(22.0),
                flex_direction: FlexDirection::ColumnReverse,
                row_gap: Val::Px(14.0),
                padding: UiRect::all(Val::Px(12.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.03, 0.04, 0.09, 0.65)),
            Visibility::Hidden,
        ))
        .with_children(|rail| {
            for (idx, col) in chakra_colors.iter().enumerate() {
                rail.spawn((
                    ChakraOrb(idx),
                    Node {
                        width: Val::Px(22.0),
                        height: Val::Px(22.0),
                        border: UiRect::all(Val::Px(2.0)),
                        ..default()
                    },
                    BackgroundColor(col.with_alpha(0.18)),
                    BorderColor(*col),
                ));
            }
        });

    // 5. SLOW-MO QTE PROMPT OVERLAY
    commands
        .spawn((
            QteOverlay,
            Node {
                position_type: PositionType::Absolute,
                top: Val::Percent(36.0),
                left: Val::Percent(34.0),
                width: Val::Percent(32.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: Val::Px(10.0),
                padding: UiRect::all(Val::Px(20.0)),
                border: UiRect::all(Val::Px(3.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.08, 0.04, 0.02, 0.88)),
            BorderColor(Color::srgb(1.0, 0.78, 0.22)),
            Visibility::Hidden,
        ))
        .with_children(|qte| {
            qte.spawn((
                QteLabelText,
                Text::new("STRIKE!"),
                TextFont { font_size: 36.0, ..default() },
                TextColor(Color::srgb(1.0, 0.86, 0.28)),
            ));
            qte.spawn((
                Text::new("PRESS  [E]  OR  [SPACE]  NOW!"),
                TextFont { font_size: 18.0, ..default() },
                TextColor(Color::WHITE),
            ));
            qte.spawn((
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(12.0),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.25, 0.16, 0.08, 0.9)),
            ))
            .with_children(|bar| {
                bar.spawn((
                    QteBarFill,
                    Node {
                        width: Val::Percent(100.0),
                        height: Val::Percent(100.0),
                        ..default()
                    },
                    BackgroundColor(Color::srgb(1.0, 0.74, 0.18)),
                ));
            });
        });

    // 6. SUBTITLE BANNER (appears across intro, cutscenes, and combat story beats!)
    commands
        .spawn((
            SubtitleBox,
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(64.0),
                left: Val::Percent(12.0),
                width: Val::Percent(76.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Px(22.0), Val::Px(12.0)),
                border: UiRect::all(Val::Px(1.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.02, 0.03, 0.06, 0.82)),
            BorderColor(Color::srgba(1.0, 0.82, 0.36, 0.45)),
            Visibility::Hidden,
        ))
        .with_children(|sub| {
            sub.spawn((
                SubtitleText,
                Text::new(""),
                TextFont { font_size: 21.0, ..default() },
                TextColor(Color::srgb(0.98, 0.94, 0.82)),
            ));
        });

    // 7. SKIP INTRO HINT (top-right during intro cutscenes)
    commands.spawn((
        SkipHintText,
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(16.0),
            right: Val::Px(24.0),
            ..default()
        },
        Text::new("PRESS [TAB] TO SKIP INTRO"),
        TextFont { font_size: 14.0, ..default() },
        TextColor(Color::srgba(0.90, 0.86, 0.74, 0.85)),
        Visibility::Hidden,
    ));

    // 8. KNOCKOUT / VICTORY OVERLAY
    commands
        .spawn((
            KnockoutOverlay,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                row_gap: Val::Px(16.0),
                ..default()
            },
            BackgroundColor(Color::srgba(0.02, 0.03, 0.06, 0.65)),
            Visibility::Hidden,
        ))
        .with_children(|ko| {
            ko.spawn((
                Text::new("DHYANA AWAKENED  -  VICTORY"),
                TextFont { font_size: 46.0, ..default() },
                TextColor(Color::srgb(1.0, 0.84, 0.32)),
            ));
            ko.spawn((
                Text::new("PRESS  [R]  OR  [ENTER]  TO  PLAY  AGAIN"),
                TextFont { font_size: 22.0, ..default() },
                TextColor(Color::WHITE),
            ));
        });
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn update_native_hud(
    director: Res<GameDirector>,
    mut vis_q: ParamSet<(
        Query<&mut Visibility, With<TitleOverlay>>,
        Query<&mut Visibility, With<KnockoutOverlay>>,
        Query<&mut Visibility, With<CombatHudRoot>>,
        Query<&mut Visibility, With<SubtitleBox>>,
        Query<&mut Visibility, With<SkipHintText>>,
        Query<&mut Visibility, With<QteOverlay>>,
        Query<&mut Visibility, With<ChakraRail>>,
        Query<&mut Visibility, With<CinematicBar>>,
    )>,
    mut text_q: ParamSet<(
        Query<&mut Text, With<HeroHpText>>,
        Query<&mut Text, With<DhyanaText>>,
        Query<&mut Text, With<ComboBadge>>,
        Query<&mut Text, With<SubtitleText>>,
        Query<&mut Text, With<QteLabelText>>,
    )>,
    mut bar_q: ParamSet<(
        Query<&mut Node, With<HeroHpFill>>,
        Query<&mut Node, With<DhyanaFill>>,
        Query<&mut Node, With<RivalHpFill>>,
        Query<&mut Node, With<QteBarFill>>,
    )>,
    mut chakra_q: Query<(&ChakraOrb, &mut BackgroundColor, &BorderColor)>,
) {
    let p = director.phase;
    let is_title = p == StoryPhase::TitleScreen;
    let is_ko = p == StoryPhase::KnockoutOutro;
    let is_combat = matches!(p, StoryPhase::CombatLive | StoryPhase::QtePrompt);
    let is_intro = matches!(
        p,
        StoryPhase::IntroMeditation | StoryPhase::RivalReveal | StoryPhase::KundaliniVision
    );
    let is_cinematic = is_intro || matches!(p, StoryPhase::XRayImpact | StoryPhase::KnockoutOutro);

    for mut v in &mut vis_q.p0() {
        *v = if is_title { Visibility::Visible } else { Visibility::Hidden };
    }
    for mut v in &mut vis_q.p1() {
        *v = if is_ko { Visibility::Visible } else { Visibility::Hidden };
    }
    for mut v in &mut vis_q.p2() {
        *v = if is_combat { Visibility::Visible } else { Visibility::Hidden };
    }
    for mut v in &mut vis_q.p3() {
        *v = if !director.subtitle.is_empty() && !is_title {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
    }
    for mut v in &mut vis_q.p4() {
        *v = if is_intro { Visibility::Visible } else { Visibility::Hidden };
    }
    for mut v in &mut vis_q.p5() {
        *v = if p == StoryPhase::QtePrompt { Visibility::Visible } else { Visibility::Hidden };
    }
    for mut v in &mut vis_q.p6() {
        *v = if p == StoryPhase::KundaliniVision { Visibility::Visible } else { Visibility::Hidden };
    }
    for mut v in &mut vis_q.p7() {
        *v = if is_cinematic { Visibility::Visible } else { Visibility::Hidden };
    }

    // Update Texts
    if let Ok(mut t) = text_q.p0().get_single_mut() {
        t.0 = format!("{:.0}", director.hero_hp.max(0.0));
    }
    if let Ok(mut t) = text_q.p1().get_single_mut() {
        t.0 = format!("{:.0}%", director.dhyana_energy.clamp(0.0, 100.0));
    }
    if let Ok(mut t) = text_q.p2().get_single_mut() {
        if director.combo_count >= 2 {
            t.0 = format!("{}x COMBO!", director.combo_count);
        } else {
            t.0.clear();
        }
    }
    if let Ok(mut t) = text_q.p3().get_single_mut() {
        t.0 = director
            .subtitle
            .replace('—', " - ")
            .replace('–', " - ")
            .replace('Ā', "A")
            .replace('ā', "a");
    }
    if let Ok(mut t) = text_q.p4().get_single_mut() {
        t.0 = director.qte_kind.label().to_string();
    }

    // Update Bars
    let hero_pct = if director.hero_max_hp > 0.0 {
        (director.hero_hp / director.hero_max_hp * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    if let Ok(mut n) = bar_q.p0().get_single_mut() {
        n.width = Val::Percent(hero_pct);
    }
    if let Ok(mut n) = bar_q.p1().get_single_mut() {
        n.width = Val::Percent(director.dhyana_energy.clamp(0.0, 100.0));
    }
    let rival_pct = if director.rival_max_hp > 0.0 {
        (director.rival_hp / director.rival_max_hp * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    if let Ok(mut n) = bar_q.p2().get_single_mut() {
        n.width = Val::Percent(rival_pct);
    }
    let qte_pct = if p == StoryPhase::QtePrompt && director.qte_duration > 0.0 {
        ((1.0 - director.phase_timer / director.qte_duration) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    if let Ok(mut n) = bar_q.p3().get_single_mut() {
        n.width = Val::Percent(qte_pct);
    }

    // Update 7-Chakra orbs
    if p == StoryPhase::KundaliniVision {
        let lit_count = (director.kundalini_progress * 7.5).floor() as usize;
        for (orb, mut bg, border) in &mut chakra_q {
            let alpha = if orb.0 < lit_count { 0.95 } else { 0.16 };
            bg.0 = border.0.with_alpha(alpha);
        }
    }
}
