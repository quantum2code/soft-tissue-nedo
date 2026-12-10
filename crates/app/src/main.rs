mod camera;
mod renderer;

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use glam::{Mat4, Vec3};
use soft_core::{synthetic_bounce_matrices, AnatomicalRegion, BakedSoftBody, CapturePreset};
use soft_sim::{SimConfig, SoftTissueSim, SolverKind, StepMetrics};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, Modifiers, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::camera::{ray_triangle_intersect, OrbitCamera};
use crate::renderer::{heatmap_color, region_color, thickness_color, Renderer, VisMode};

const HISTORY_LEN: usize = 120;
const MAX_CACHE_FRAMES: usize = 360;
const FIXED_SIM_DT: f32 = 1.0 / 60.0;

#[derive(Clone)]
struct CachedFrame {
    sim_time: f32,
    positions: Vec<[f32; 3]>,
    displacements: Vec<f32>,
    slides: Vec<f32>,
    strains: Vec<f32>,
    metrics: StepMetrics,
}

#[derive(Default)]
struct SimCache {
    frames: Vec<CachedFrame>,
    /// `Some(idx)` when viewing/scrubbing a cached frame; `None` when running live at head.
    cursor: Option<usize>,
    /// When true and cache has frames, Play loops within cached frames instead of simulating past the end.
    loop_cached: bool,
    /// Automatically record newly simulated frames into cache while playing.
    auto_cache: bool,
}

impl SimCache {
    fn new() -> Self {
        Self {
            frames: Vec::new(),
            cursor: None,
            loop_cached: false,
            auto_cache: true,
        }
    }

    fn clear(&mut self) {
        self.frames.clear();
        self.cursor = None;
    }

    fn push(&mut self, sim_time: f32, sim: &SoftTissueSim, metrics: StepMetrics) {
        if self.frames.len() >= MAX_CACHE_FRAMES {
            // Ring-drop oldest frame to cap RAM (~240 MB max at 360 frames)
            self.frames.remove(0);
        }
        self.frames.push(CachedFrame {
            sim_time,
            positions: sim.positions().to_vec(),
            displacements: sim.displacements().to_vec(),
            slides: sim.slide_distances().to_vec(),
            strains: sim.vertex_strains().to_vec(),
            metrics,
        });
    }

    fn active_frame(&self) -> Option<&CachedFrame> {
        self.cursor.and_then(|idx| self.frames.get(idx))
    }

    fn approx_mb(&self) -> f32 {
        if let Some(f) = self.frames.first() {
            let per_frame = f.positions.len() * 12
                + f.displacements.len() * 4
                + f.slides.len() * 4
                + f.strains.len() * 4;
            (per_frame * self.frames.len()) as f32 / (1024.0 * 1024.0)
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MotionMode {
    Clip(usize),
    VerticalBounce,
    Static,
}

struct CliArgs {
    model_path: PathBuf,
    weights_path: Option<PathBuf>,
}

fn parse_cli() -> CliArgs {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut model_path: Option<PathBuf> = None;
    let mut weights_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--weights" | "-w" if i + 1 < args.len() => {
                weights_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            arg if !arg.starts_with('-') => {
                if model_path.is_none() {
                    model_path = Some(PathBuf::from(arg));
                } else if weights_path.is_none() {
                    weights_path = Some(PathBuf::from(arg));
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let model_path = model_path.unwrap_or_else(|| PathBuf::from("assets_baked.softbody"));
    let weights_path = weights_path.or_else(|| {
        let default_w = PathBuf::from("nedo_weights.bin");
        if default_w.exists() {
            Some(default_w)
        } else {
            None
        }
    });

    CliArgs {
        model_path,
        weights_path,
    }
}

struct PokeDrag {
    plane_point: Vec3,
    plane_normal: Vec3,
    last_world_pos: Vec3,
}

struct GpuState {
    window: Arc<Window>,
    renderer: Renderer,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
}

struct App {
    sim: SoftTissueSim,
    sim_config: SimConfig,
    motion_mode: MotionMode,
    vis_mode: VisMode,
    wireframe_overlay: bool,
    xray: bool,
    xray_alpha: f32,

    playing: bool,
    step_once: bool,
    bake_requested: bool,
    sim_cache: SimCache,
    speed: f32,
    sim_time: f32,
    clip_duration: f32,

    poke_radius: f32,
    poke_strength: f32,

    camera: OrbitCamera,
    modifiers: Modifiers,
    cursor_pos: (f32, f32),
    orbiting: bool,
    panning: bool,
    poke_drag: Option<PokeDrag>,

    last_frame_time: Instant,
    fps_ema: f32,
    last_metrics: StepMetrics,
    disp_history: VecDeque<f32>,
    energy_history: VecDeque<f32>,

    gpu: Option<GpuState>,
}

impl App {
    fn new(model: Arc<BakedSoftBody>, weights_path: Option<&PathBuf>) -> Self {
        let clip_duration = model
            .animations
            .first()
            .map(|c| (c.frames.len().max(1) as f32) / c.fps.max(1.0))
            .unwrap_or(2.0);
        let has_animation = model
            .animations
            .first()
            .map(|c| !c.frames.is_empty())
            .unwrap_or(false);

        let mut sim = SoftTissueSim::new(model);
        if let Some(wp) = weights_path {
            match sim.load_nedo_weights(wp) {
                Ok(()) => log::info!("Loaded NeDO GNN weights from {}", wp.display()),
                Err(e) => log::warn!("Could not load NeDO weights from {}: {e}", wp.display()),
            }
        }

        // Default to upgraded VBD solver (NeDO paused for now)
        let mut sim_config = SimConfig::default();
        sim_config.solver = SolverKind::Vbd;

        let motion_mode = if has_animation {
            MotionMode::Clip(0)
        } else {
            MotionMode::VerticalBounce
        };

        Self {
            sim,
            sim_config,
            motion_mode,
            vis_mode: VisMode::Skin,
            wireframe_overlay: false,
            xray: false,
            xray_alpha: 0.36,
            playing: true,
            step_once: false,
            bake_requested: false,
            sim_cache: SimCache::new(),
            speed: 1.0,
            sim_time: 0.0,
            clip_duration,
            poke_radius: 0.14,
            poke_strength: 1.8,
            camera: OrbitCamera::default(),
            modifiers: Modifiers::default(),
            cursor_pos: (0.0, 0.0),
            orbiting: false,
            panning: false,
            poke_drag: None,
            last_frame_time: Instant::now(),
            fps_ema: 60.0,
            last_metrics: StepMetrics {
                incremental_potential: 0.0,
                gradient_norm: 0.0,
                step_ms: 0.0,
                max_displacement_cm: 0.0,
                max_slide_cm: 0.0,
                max_strain: 0.0,
                inverted_tets: 0,
            },
            disp_history: VecDeque::with_capacity(HISTORY_LEN),
            energy_history: VecDeque::with_capacity(HISTORY_LEN),
            gpu: None,
        }
    }

    fn sample_skin_matrices(&self) -> Vec<Mat4> {
        let model = self.sim.model();
        match self.motion_mode {
            MotionMode::Clip(idx) => model.sample_skin_matrices(idx, self.sim_time),
            MotionMode::VerticalBounce => {
                synthetic_bounce_matrices(model.bones.len(), self.sim_time)
            }
            MotionMode::Static => vec![Mat4::IDENTITY; model.bones.len().max(1)],
        }
    }

    fn active_clip_duration(&self) -> f32 {
        match self.motion_mode {
            MotionMode::Clip(idx) => self
                .sim
                .model()
                .animations
                .get(idx)
                .map(|c| (c.frames.len().max(1) as f32) / c.fps.max(1.0))
                .unwrap_or(self.clip_duration),
            MotionMode::VerticalBounce => 2.5,
            MotionMode::Static => 1.5,
        }
    }

    fn reset_sim(&mut self) {
        self.sim_time = 0.0;
        self.sim.reset();
        self.sim_cache.clear();
        self.disp_history.clear();
        self.energy_history.clear();
    }

    fn bake_cache_loop(&mut self) {
        self.reset_sim();
        let dt = FIXED_SIM_DT;
        let bake_fps = 1.0 / dt;
        let total_dur = self.active_clip_duration().max(0.5);
        let n_frames = ((total_dur * bake_fps).round() as usize).clamp(30, MAX_CACHE_FRAMES);
        let mut cfg = self.sim_config.clone();
        cfg.dt = dt;

        for f in 0..n_frames {
            self.sim_time = ((f + 1) as f32) * dt;
            let mats = self.sample_skin_matrices();
            let m = self.sim.step(&mats, &cfg);
            self.sim_cache.push(self.sim_time, &self.sim, m.clone());
            self.last_metrics = m;
        }
        self.sim_cache.cursor = Some(0);
        self.sim_cache.loop_cached = true;
        self.sim_time = self.sim_cache.frames[0].sim_time;
        self.playing = true;
    }

    /// Raycast against outer skin triangles and return `(hit_pos, distance)` of closest hit.
    fn raycast_outer_skin(&self, origin: Vec3, dir: Vec3) -> Option<(Vec3, f32)> {
        let model = self.sim.model();
        let positions = self.sim.positions();
        let mut best_t = f32::INFINITY;

        for tri in &model.outer_triangles {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 < positions.len() && i1 < positions.len() && i2 < positions.len() {
                let v0 = Vec3::from_array(positions[i0]);
                let v1 = Vec3::from_array(positions[i1]);
                let v2 = Vec3::from_array(positions[i2]);
                if let Some(t) = ray_triangle_intersect(origin, dir, v0, v1, v2) {
                    if t < best_t {
                        best_t = t;
                    }
                }
            }
        }

        if best_t.is_finite() {
            Some((origin + dir * best_t, best_t))
        } else {
            None
        }
    }

    fn handle_poke_press(&mut self) {
        let Some(gpu) = &self.gpu else { return };
        let w = gpu.renderer.config.width as f32;
        let h = gpu.renderer.config.height as f32;
        let (origin, dir) = self.camera.screen_ray(self.cursor_pos.0, self.cursor_pos.1, w, h);

        if let Some((hit_pos, _dist)) = self.raycast_outer_skin(origin, dir) {
            // Apply an immediate subtle inward poke along the viewing ray
            let impulse = dir * (0.45 * self.poke_strength);
            self.sim
                .apply_poke_impulse(hit_pos, impulse, self.poke_radius);

            let plane_normal = -self.camera.forward();
            self.poke_drag = Some(PokeDrag {
                plane_point: hit_pos,
                plane_normal,
                last_world_pos: hit_pos,
            });
        }
    }

    fn handle_poke_drag(&mut self) {
        let Some(gpu) = &self.gpu else { return };
        let Some(drag) = &mut self.poke_drag else {
            return;
        };
        let w = gpu.renderer.config.width as f32;
        let h = gpu.renderer.config.height as f32;
        let (origin, dir) = self.camera.screen_ray(self.cursor_pos.0, self.cursor_pos.1, w, h);

        let denom = dir.dot(drag.plane_normal);
        if denom.abs() > 1e-5 {
            let t = (drag.plane_point - origin).dot(drag.plane_normal) / denom;
            if t > 0.0 {
                let new_pos = origin + dir * t;
                let delta = new_pos - drag.last_world_pos;
                if delta.length_squared() > 1e-8 {
                    // Convert world drag displacement into a clamped velocity impulse
                    let raw_vel = delta * (18.0 * self.poke_strength);
                    let max_speed = 6.0 * self.poke_strength;
                    let vel = if raw_vel.length() > max_speed {
                        raw_vel.normalize() * max_speed
                    } else {
                        raw_vel
                    };
                    self.sim
                        .apply_poke_impulse(new_pos, vel, self.poke_radius);
                    drag.last_world_pos = new_pos;
                }
            }
        }
    }

    fn build_ui(&mut self, ctx: &egui::Context) {
        let has_weights = self.sim.has_nedo_weights();
        let num_verts = self.sim.model().num_verts();
        let num_tets = self.sim.model().tets.len();

        egui::SidePanel::left("control_panel")
            .resizable(true)
            .default_width(295.0)
            .min_width(260.0)
            .max_width(400.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Soft-Tissue Human");
                    ui.label(
                        egui::RichText::new(format!(
                            "{} verts  |  {} tets",
                            num_verts, num_tets
                        ))
                        .small()
                        .weak(),
                    );
                    ui.separator();

                    // --- Solver Selector ---
                    ui.label(egui::RichText::new("Solver").strong());
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut self.sim_config.solver,
                            SolverKind::Vbd,
                            "VBD (Accelerated)",
                        );
                        ui.selectable_value(
                            &mut self.sim_config.solver,
                            SolverKind::Rigid,
                            "Rigid (No Soft Tissue)",
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut self.sim_config.solver,
                            SolverKind::Nedo,
                            "NeDO (Paused)",
                        );
                        if has_weights {
                            ui.label(
                                egui::RichText::new("[Weights Loaded]")
                                    .small()
                                    .weak(),
                            );
                        }
                    });

                    ui.separator();

                    // --- Real-Capture Material Preset ---
                    ui.label(egui::RichText::new("Capture Material Preset").strong());
                    let prev_preset = self.sim_config.preset;
                    egui::ComboBox::from_id_salt("capture_preset_combo")
                        .selected_text(self.sim_config.preset.label())
                        .width(ui.available_width() - 8.0)
                        .show_ui(ui, |ui| {
                            for preset in CapturePreset::ALL {
                                ui.selectable_value(
                                    &mut self.sim_config.preset,
                                    preset,
                                    preset.label(),
                                );
                            }
                        });
                    if self.sim_config.preset != prev_preset {
                        self.sim_config.fascia_slip = self.sim_config.preset.default_fascia_slip();
                    }
                    ui.label(
                        egui::RichText::new(self.sim_config.preset.summary())
                            .small()
                            .weak(),
                    );

                    ui.separator();

                    // --- Motion Mode ---
                    ui.label(egui::RichText::new("Motion").strong());
                    let clip_names: Vec<String> = self
                        .sim
                        .model()
                        .animations
                        .iter()
                        .map(|c| format!("{} (FBX)", c.name))
                        .collect();
                    let current_motion_label = match self.motion_mode {
                        MotionMode::Clip(idx) => clip_names
                            .get(idx)
                            .cloned()
                            .unwrap_or_else(|| format!("Clip {idx}")),
                        MotionMode::VerticalBounce => "Vertical Bounce".to_string(),
                        MotionMode::Static => "Static (Poke Test)".to_string(),
                    };
                    let prev_mode = self.motion_mode;
                    egui::ComboBox::from_id_salt("motion_mode_combo")
                        .selected_text(current_motion_label)
                        .width(ui.available_width() - 8.0)
                        .show_ui(ui, |ui| {
                            for (idx, name) in clip_names.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.motion_mode,
                                    MotionMode::Clip(idx),
                                    name,
                                );
                            }
                            ui.separator();
                            ui.selectable_value(
                                &mut self.motion_mode,
                                MotionMode::VerticalBounce,
                                "Vertical Bounce",
                            );
                            ui.selectable_value(
                                &mut self.motion_mode,
                                MotionMode::Static,
                                "Static (Poke Test)",
                            );
                        });
                    if self.motion_mode != prev_mode {
                        self.reset_sim();
                    }

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let play_label = if self.playing { "Pause" } else { "Play" };
                        if ui.button(play_label).clicked() {
                            self.playing = !self.playing;
                        }
                        if ui.button("Reset").clicked() {
                            self.reset_sim();
                        }
                        if ui.button("Reset Cam").clicked() {
                            self.camera.reset();
                        }
                    });

                    ui.add(egui::Slider::new(&mut self.speed, 0.05..=2.5).text("Speed"));

                    ui.separator();

                    // --- Sim Cache Timeline (Houdini-style) ---
                    let cache_len = self.sim_cache.frames.len();
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Sim Cache Timeline").strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if let Some(idx) = self.sim_cache.cursor {
                                ui.label(
                                    egui::RichText::new(format!("[CACHED {}/{}]", idx + 1, cache_len))
                                        .small()
                                        .color(egui::Color32::from_rgb(90, 190, 255)),
                                );
                            } else {
                                ui.label(
                                    egui::RichText::new(format!("[LIVE | {}f]", cache_len))
                                        .small()
                                        .color(egui::Color32::from_rgb(100, 225, 130)),
                                );
                            }
                        });
                    });

                    if cache_len > 0 {
                        let max_idx = cache_len - 1;
                        let mut cur_idx = self.sim_cache.cursor.unwrap_or(max_idx).min(max_idx);
                        let t_cur = self.sim_cache.frames[cur_idx].sim_time;
                        let slider_resp = ui.add(
                            egui::Slider::new(&mut cur_idx, 0..=max_idx)
                                .text(format!("{t_cur:.2}s")),
                        );
                        if slider_resp.changed() || slider_resp.dragged() {
                            self.playing = false;
                            self.sim_cache.cursor = Some(cur_idx);
                            self.sim_time = self.sim_cache.frames[cur_idx].sim_time;
                            self.last_metrics = self.sim_cache.frames[cur_idx].metrics.clone();
                        }

                        // Houdini-style blue cache progress bar
                        let bar_size = egui::vec2(ui.available_width().max(120.0), 6.0);
                        let (bar_rect, _) = ui.allocate_exact_size(bar_size, egui::Sense::hover());
                        let painter = ui.painter();
                        painter.rect_filled(
                            bar_rect,
                            2.0,
                            egui::Color32::from_rgba_unmultiplied(30, 35, 45, 220),
                        );
                        let fill_frac = (cache_len as f32 / MAX_CACHE_FRAMES as f32).clamp(0.0, 1.0);
                        let fill_rect = egui::Rect::from_min_max(
                            bar_rect.min,
                            egui::pos2(
                                bar_rect.left() + bar_rect.width() * fill_frac,
                                bar_rect.bottom(),
                            ),
                        );
                        painter.rect_filled(
                            fill_rect,
                            2.0,
                            egui::Color32::from_rgb(55, 150, 235),
                        );
                        let playhead_x = bar_rect.left()
                            + bar_rect.width()
                                * ((cur_idx as f32 + 0.5) / MAX_CACHE_FRAMES as f32).clamp(0.0, 1.0);
                        painter.line_segment(
                            [
                                egui::pos2(playhead_x, bar_rect.top() - 1.0),
                                egui::pos2(playhead_x, bar_rect.bottom() + 1.0),
                            ],
                            egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
                        );
                    } else {
                        ui.label(egui::RichText::new("No cached frames yet").small().weak());
                    }

                    ui.horizontal(|ui| {
                        if ui.button("<< -1f").clicked() && cache_len > 0 {
                            self.playing = false;
                            let cur = self.sim_cache.cursor.unwrap_or(cache_len - 1);
                            let prev = cur.saturating_sub(1);
                            self.sim_cache.cursor = Some(prev);
                            self.sim_time = self.sim_cache.frames[prev].sim_time;
                            self.last_metrics = self.sim_cache.frames[prev].metrics.clone();
                        }
                        if ui.button("+1f >>").clicked() {
                            self.playing = false;
                            if let Some(cur) = self.sim_cache.cursor {
                                if cur + 1 < cache_len {
                                    let next = cur + 1;
                                    self.sim_cache.cursor = Some(next);
                                    self.sim_time = self.sim_cache.frames[next].sim_time;
                                    self.last_metrics = self.sim_cache.frames[next].metrics.clone();
                                } else {
                                    self.sim_cache.cursor = None;
                                    self.step_once = true;
                                }
                            } else {
                                self.step_once = true;
                            }
                        }
                        if ui.button("Bake Loop").clicked() {
                            self.bake_requested = true;
                        }
                        if ui.button("Clear").clicked() {
                            self.sim_cache.clear();
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut self.sim_cache.auto_cache, "Auto-Cache");
                        ui.checkbox(&mut self.sim_cache.loop_cached, "Loop Cache");
                        ui.label(
                            egui::RichText::new(format!("{:.0} MB", self.sim_cache.approx_mb()))
                                .small()
                                .weak(),
                        );
                    });

                    ui.separator();

                    // --- Visualization ---
                    ui.label(egui::RichText::new("Visualization").strong());
                    egui::ComboBox::from_id_salt("vis_mode_combo")
                        .selected_text(self.vis_mode.label())
                        .width(ui.available_width() - 8.0)
                        .show_ui(ui, |ui| {
                            for mode in VisMode::ALL {
                                ui.selectable_value(&mut self.vis_mode, mode, mode.label());
                            }
                        });

                    draw_vis_legend(ui, self.vis_mode);

                    ui.add_space(4.0);
                    ui.checkbox(&mut self.wireframe_overlay, "Wireframe Overlay (W)");
                    ui.checkbox(&mut self.xray, "X-Ray / Cutaway (Show Inner Core)");
                    if self.xray {
                        ui.add(
                            egui::Slider::new(&mut self.xray_alpha, 0.12..=0.85)
                                .text("Skin Opacity"),
                        );
                    }

                    ui.separator();

                    // --- Physics Controls ---
                    egui::CollapsingHeader::new(egui::RichText::new("Physics & Poke").strong())
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Slider::new(&mut self.sim_config.stiffness_scale, 0.1..=5.0)
                                    .logarithmic(true)
                                    .text("Adipose Stiffness"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.sim_config.dermal_membrane_scale,
                                    0.0..=3.0,
                                )
                                .text("Dermal Membrane"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.sim_config.fascia_slip, 0.0..=1.0)
                                    .text("Fascia Slip (Skin Slide)"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.sim_config.damping_scale, 0.1..=5.0)
                                    .logarithmic(true)
                                    .text("Damping"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.sim_config.chebyshev_rho, 0.0..=0.95)
                                    .text("Chebyshev rho"),
                            );
                            ui.checkbox(
                                &mut self.sim_config.adaptive_init,
                                "Adaptive Init (Chen et al. 2024)",
                            );
                            ui.checkbox(
                                &mut self.sim_config.gravity_preload_compensation,
                                "Gravity Preload Comp. (Kim 2017)",
                            );
                            ui.add(
                                egui::Slider::new(&mut self.sim_config.gravity[1], -20.0..=0.0)
                                    .text("Gravity Y"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.sim_config.substeps, 1..=8)
                                    .text("Substeps"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.sim_config.iterations, 1..=20)
                                    .text("Iterations K"),
                            );
                            ui.add_space(4.0);
                            ui.add(
                                egui::Slider::new(&mut self.poke_radius, 0.05..=0.35)
                                    .text("Poke Radius (m)"),
                            );
                            ui.add(
                                egui::Slider::new(&mut self.poke_strength, 0.2..=5.0)
                                    .text("Poke Strength"),
                            );
                        });

                    ui.separator();

                    // --- Live Telemetry ---
                    ui.label(egui::RichText::new("Live Telemetry").strong());
                    egui::Grid::new("telemetry_grid")
                        .num_columns(2)
                        .spacing([12.0, 3.0])
                        .show(ui, |ui| {
                            ui.label("FPS:");
                            ui.monospace(format!("{:.1}", self.fps_ema));
                            ui.end_row();

                            ui.label("Step Time:");
                            ui.monospace(format!("{:.2} ms", self.last_metrics.step_ms));
                            ui.end_row();

                            ui.label("Potential E:");
                            ui.monospace(format!("{:.4}", self.last_metrics.incremental_potential));
                            ui.end_row();

                            ui.label("||grad E||:");
                            ui.monospace(format!("{:.4}", self.last_metrics.gradient_norm));
                            ui.end_row();

                            ui.label("Max Disp:");
                            ui.monospace(format!("{:.2} cm", self.last_metrics.max_displacement_cm));
                            ui.end_row();

                            ui.label("Fascia Slide:");
                            ui.monospace(format!("{:.2} cm", self.last_metrics.max_slide_cm));
                            ui.end_row();

                            ui.label("Max Strain:");
                            ui.monospace(format!("{:.3}", self.last_metrics.max_strain));
                            ui.end_row();

                            ui.label("Inverted Tets:");
                            let inv = self.last_metrics.inverted_tets;
                            let inv_color = if inv == 0 {
                                egui::Color32::from_rgb(100, 215, 130)
                            } else {
                                egui::Color32::from_rgb(245, 100, 90)
                            };
                            ui.label(
                                egui::RichText::new(format!("{inv}"))
                                    .monospace()
                                    .color(inv_color),
                            );
                            ui.end_row();
                        });

                    ui.add_space(4.0);
                    draw_sparkline(
                        ui,
                        "Max Displacement (cm)",
                        &self.disp_history,
                        egui::Color32::from_rgb(80, 200, 255),
                    );
                    ui.add_space(4.0);
                    draw_sparkline(
                        ui,
                        "Incremental Potential E",
                        &self.energy_history,
                        egui::Color32::from_rgb(255, 175, 80),
                    );

                    ui.separator();
                    ui.label(
                        egui::RichText::new(
                            "Left-drag: Poke tissue | Right or Alt+Left: Orbit\n\
                             Middle-drag: Pan | Scroll: Zoom\n\
                             Space: Play/Pause | R: Reset | W: Wire | M: Mesh | X: X-Ray | C: Cam",
                        )
                        .small()
                        .weak(),
                    );
                });
            });
    }
}

fn draw_vis_legend(ui: &mut egui::Ui, vis_mode: VisMode) {
    match vis_mode {
        VisMode::Skin | VisMode::MeshShaded | VisMode::Wireframe => {}
        VisMode::Displacement | VisMode::FasciaSlide | VisMode::Strain | VisMode::Thickness => {
            let (left_lbl, right_lbl, is_thick) = match vis_mode {
                VisMode::Displacement => ("0 cm", "3.5+ cm", false),
                VisMode::FasciaSlide => ("0 cm", "2.5+ cm", false),
                VisMode::Strain => ("0.0", "0.35+", false),
                VisMode::Thickness => ("0 cm", "7.0+ cm", true),
                _ => unreachable!(),
            };
            let desired = egui::vec2(ui.available_width().max(120.0), 12.0);
            let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
            let painter = ui.painter();
            let steps = 40;
            let step_w = rect.width() / steps as f32;
            for i in 0..steps {
                let t = (i as f32 + 0.5) / steps as f32;
                let c = if is_thick {
                    thickness_color(t)
                } else {
                    heatmap_color(t)
                };
                let color = egui::Color32::from_rgb(
                    (c[0] * 255.0) as u8,
                    (c[1] * 255.0) as u8,
                    (c[2] * 255.0) as u8,
                );
                let r = egui::Rect::from_min_max(
                    egui::pos2(rect.left() + i as f32 * step_w, rect.top()),
                    egui::pos2(rect.left() + (i + 1) as f32 * step_w + 0.5, rect.bottom()),
                );
                painter.rect_filled(r, 0.0, color);
            }
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(left_lbl).small().weak());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(right_lbl).small().weak());
                });
            });
        }
        VisMode::Region => {
            let regions = [
                (AnatomicalRegion::Abdomen, "Abdomen"),
                (AnatomicalRegion::Chest, "Chest"),
                (AnatomicalRegion::HipGlute, "Hip/Glute"),
                (AnatomicalRegion::Thigh, "Thigh"),
                (AnatomicalRegion::UpperArm, "Upper Arm"),
                (AnatomicalRegion::Forearm, "Forearm"),
                (AnatomicalRegion::Shin, "Shin"),
                (AnatomicalRegion::HeadNeck, "Head/Neck"),
                (AnatomicalRegion::HandFoot, "Hand/Foot"),
            ];
            ui.horizontal_wrapped(|ui| {
                for (reg, name) in regions {
                    let c = region_color(reg);
                    let col = egui::Color32::from_rgb(
                        (c[0] * 255.0) as u8,
                        (c[1] * 255.0) as u8,
                        (c[2] * 255.0) as u8,
                    );
                    ui.label(egui::RichText::new("■").color(col));
                    ui.label(egui::RichText::new(name).small());
                }
            });
        }
    }
}

fn draw_sparkline(
    ui: &mut egui::Ui,
    label: &str,
    values: &VecDeque<f32>,
    color: egui::Color32,
) {
    let max_val = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0f32, f32::max)
        .max(1e-4);

    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).small().weak());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(format!("peak {max_val:.3}"))
                    .small()
                    .weak(),
            );
        });
    });

    let size = egui::vec2(ui.available_width().max(120.0), 36.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 3.0, egui::Color32::from_rgba_unmultiplied(20, 24, 32, 220));
    painter.rect_stroke(
        rect,
        3.0,
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(55, 62, 76)),
    );

    if values.len() >= 2 {
        let n = values.len();
        let pts: Vec<egui::Pos2> = values
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let x = rect.left() + (i as f32 / (n - 1) as f32) * rect.width();
                let norm_y = if v.is_finite() {
                    (v / max_val).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let y = rect.bottom() - 2.0 - norm_y * (rect.height() - 4.0);
                egui::pos2(x, y)
            })
            .collect();
        painter.add(egui::Shape::line(pts, egui::Stroke::new(1.6_f32, color)));
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Soft-Tissue Human — Layered FEM / VBD / NeDO Viewer")
            .with_inner_size(LogicalSize::new(1360.0, 860.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create window"),
        );

        let renderer = Renderer::new(window.clone(), self.sim.model())
            .expect("Failed to initialize wgpu renderer");
        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        self.gpu = Some(GpuState {
            window,
            renderer,
            egui_ctx,
            egui_state,
        });
        self.last_frame_time = Instant::now();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let egui_consumed = if let Some(gpu) = &mut self.gpu {
            gpu.egui_state.on_window_event(&gpu.window, &event).consumed
        } else {
            false
        };

        let pointer_over_ui = self
            .gpu
            .as_ref()
            .map(|g| g.egui_ctx.is_pointer_over_area() || g.egui_ctx.wants_pointer_input())
            .unwrap_or(false);
        let ui_wants_keyboard = self
            .gpu
            .as_ref()
            .map(|g| g.egui_ctx.wants_keyboard_input())
            .unwrap_or(false);

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.renderer.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::ModifiersChanged(new_mods) => {
                self.modifiers = new_mods;
            }
            WindowEvent::KeyboardInput { event, .. } if !ui_wants_keyboard => {
                if event.state == ElementState::Pressed && !event.repeat {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        match code {
                            KeyCode::Space => self.playing = !self.playing,
                            KeyCode::KeyR => self.reset_sim(),
                            KeyCode::KeyW => self.wireframe_overlay = !self.wireframe_overlay,
                            KeyCode::KeyM => {
                                self.vis_mode = if self.vis_mode == VisMode::MeshShaded {
                                    VisMode::Skin
                                } else {
                                    VisMode::MeshShaded
                                };
                            }
                            KeyCode::KeyX => self.xray = !self.xray,
                            KeyCode::KeyC => self.camera.reset(),
                            KeyCode::Escape => event_loop.exit(),
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match state {
                ElementState::Pressed if !egui_consumed && !pointer_over_ui => match button {
                    MouseButton::Right => self.orbiting = true,
                    MouseButton::Middle => self.panning = true,
                    MouseButton::Left => {
                        if self.modifiers.state().alt_key() {
                            self.orbiting = true;
                        } else {
                            self.handle_poke_press();
                        }
                    }
                    _ => {}
                },
                ElementState::Released => match button {
                    MouseButton::Right => self.orbiting = false,
                    MouseButton::Middle => self.panning = false,
                    MouseButton::Left => {
                        self.orbiting = false;
                        self.poke_drag = None;
                    }
                    _ => {}
                },
                _ => {}
            },
            WindowEvent::CursorMoved { position, .. } => {
                let new_pos = (position.x as f32, position.y as f32);
                let dx = new_pos.0 - self.cursor_pos.0;
                let dy = new_pos.1 - self.cursor_pos.1;
                self.cursor_pos = new_pos;

                if self.orbiting {
                    self.camera.orbit(dx, dy);
                } else if self.panning {
                    self.camera.pan(dx, dy);
                } else if self.poke_drag.is_some() {
                    self.handle_poke_drag();
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !egui_consumed && !pointer_over_ui => {
                let scroll_y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.04,
                };
                self.camera.zoom(scroll_y);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let raw_dt = (now - self.last_frame_time).as_secs_f32().clamp(1e-4, 0.1);
                self.last_frame_time = now;
                let inst_fps = 1.0 / raw_dt;
                self.fps_ema = self.fps_ema * 0.90 + inst_fps * 0.10;

                // Handle one-click Bake Loop request
                if self.bake_requested {
                    self.bake_requested = false;
                    self.bake_cache_loop();
                }

                // If user pokes the mesh while viewing a cached frame, jump back to live sim
                if self.poke_drag.is_some() && self.sim_cache.cursor.is_some() {
                    self.sim_cache.cursor = None;
                }

                // Advance cached playback (time-synced with `speed`) OR live real-time simulation
                if self.sim_cache.cursor.is_some() {
                    if self.playing && !self.sim_cache.frames.is_empty() {
                        let first_t = self.sim_cache.frames[0].sim_time;
                        let last_t = self.sim_cache.frames.last().unwrap().sim_time;
                        self.sim_time += raw_dt * self.speed;
                        if self.sim_time > last_t {
                            if self.sim_cache.loop_cached {
                                let span = (last_t - first_t).max(FIXED_SIM_DT);
                                self.sim_time =
                                    first_t + (self.sim_time - first_t).rem_euclid(span);
                            } else {
                                // Reached end of cache: seamlessly resume live simulation
                                self.sim_time = last_t;
                                self.sim_cache.cursor = None;
                            }
                        }
                        if self.sim_cache.cursor.is_some() {
                            let idx = self
                                .sim_cache
                                .frames
                                .partition_point(|f| f.sim_time < self.sim_time)
                                .min(self.sim_cache.frames.len() - 1);
                            self.sim_cache.cursor = Some(idx);
                            self.last_metrics = self.sim_cache.frames[idx].metrics.clone();
                        }
                    }
                }

                if self.sim_cache.cursor.is_none()
                    && (self.playing || self.step_once || self.poke_drag.is_some())
                {
                    // Use the exact same fixed physics timestep `FIXED_SIM_DT` as `bake_cache_loop`
                    // so live simulation and baked cache are bit-for-bit identical!
                    let step_dt = FIXED_SIM_DT;
                    if self.playing || self.step_once {
                        self.sim_time += step_dt;
                    }
                    self.step_once = false;

                    let skin_mats = self.sample_skin_matrices();
                    let mut cfg = self.sim_config.clone();
                    cfg.dt = step_dt;
                    let metrics = self.sim.step(&skin_mats, &cfg);
                    let max_disp = metrics.max_displacement_cm;
                    let energy = metrics.incremental_potential;

                    if self.sim_cache.auto_cache {
                        self.sim_cache.push(self.sim_time, &self.sim, metrics.clone());
                    }
                    self.last_metrics = metrics;

                    if self.disp_history.len() >= HISTORY_LEN {
                        self.disp_history.pop_front();
                    }
                    self.disp_history.push_back(max_disp);

                    if self.energy_history.len() >= HISTORY_LEN {
                        self.energy_history.pop_front();
                    }
                    self.energy_history.push_back(energy);
                }

                // Update GPU mesh vertices (from active cached frame if scrubbed, else live sim)
                let Some(mut gpu) = self.gpu.take() else {
                    return;
                };

                if let Some(cached) = self.sim_cache.active_frame() {
                    gpu.renderer.update_meshes_from_slices(
                        self.sim.model(),
                        &cached.positions,
                        &cached.displacements,
                        &cached.slides,
                        &cached.strains,
                        self.vis_mode,
                        self.xray,
                    );
                } else {
                    gpu.renderer
                        .update_meshes(&self.sim, self.vis_mode, self.xray);
                }

                let raw_input = gpu.egui_state.take_egui_input(&gpu.window);
                let egui_ctx = gpu.egui_ctx.clone();
                let full_output = egui_ctx.run(raw_input, |ctx| {
                    self.build_ui(ctx);
                });

                gpu.egui_state
                    .handle_platform_output(&gpu.window, full_output.platform_output);

                let pixels_per_point = gpu.window.scale_factor() as f32;
                let paint_jobs =
                    gpu.egui_ctx
                        .tessellate(full_output.shapes, pixels_per_point);

                if let Err(e) = gpu.renderer.render(
                    &self.camera,
                    self.vis_mode,
                    self.wireframe_overlay,
                    self.xray,
                    self.xray_alpha,
                    &paint_jobs,
                    &full_output.textures_delta,
                    pixels_per_point,
                ) {
                    log::error!("Render error: {e}");
                }

                self.gpu = Some(gpu);
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(gpu) = &self.gpu {
            gpu.window.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let cli = parse_cli();
    log::info!("Loading baked soft-body model from {}", cli.model_path.display());
    let model = Arc::new(
        BakedSoftBody::load_from_file(&cli.model_path)
            .with_context(|| format!("Failed to load {}", cli.model_path.display()))?,
    );
    log::info!(
        "Loaded model: {} surface verts ({} total), {} tets, {} bones, {} animation clips",
        model.num_surface_verts,
        model.num_verts(),
        model.tets.len(),
        model.bones.len(),
        model.animations.len()
    );

    let event_loop = EventLoop::new().context("Failed to create winit event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new(model, cli.weights_path.as_ref());
    event_loop.run_app(&mut app).context("Event loop error")?;
    Ok(())
}
