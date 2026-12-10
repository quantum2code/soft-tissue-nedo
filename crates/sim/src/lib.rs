pub mod fascia;
pub mod fem;
pub mod nedo;
pub mod vbd;

use crate::fascia::SlidingFascia;
use crate::fem::{
    compute_strains_and_inversions, enforce_penetration_constraints, incremental_potential,
    unpinned_grad_and_diag_hess, FemMesh,
};
use crate::nedo::NedoSolver;
use crate::vbd::VbdSolver;
use anyhow::Result;
use glam::{Mat4, Vec3};
use rayon::prelude::*;
use soft_core::{BakedSoftBody, CapturePreset};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    Vbd,
    Nedo,
    Rigid,
}

#[derive(Debug, Clone)]
pub struct SimConfig {
    pub solver: SolverKind,
    pub preset: CapturePreset,
    pub dt: f32,
    pub substeps: usize,
    pub iterations: usize,
    pub stiffness_scale: f32,
    pub damping_scale: f32,
    pub dermal_membrane_scale: f32,
    /// Sliding superficial-fascia inner boundary mobility in `[0.0, 1.0]` (`0.0` = rigidly bonded core).
    pub fascia_slip: f32,
    pub chebyshev_rho: f32,
    pub adaptive_init: bool,
    pub gravity_preload_compensation: bool,
    pub gravity: [f32; 3],
    pub core_penetration_eps: f32,
    pub floor_y: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            solver: SolverKind::Vbd,
            preset: CapturePreset::default(),
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 8,
            stiffness_scale: 1.0,
            damping_scale: 1.0,
            dermal_membrane_scale: 1.0,
            fascia_slip: CapturePreset::default().default_fascia_slip(),
            chebyshev_rho: 0.80,
            adaptive_init: true,
            gravity_preload_compensation: true,
            gravity: [0.0, -9.81, 0.0],
            core_penetration_eps: 0.002,
            floor_y: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StepMetrics {
    pub incremental_potential: f32,
    pub gradient_norm: f32,
    pub step_ms: f32,
    pub max_displacement_cm: f32,
    pub max_slide_cm: f32,
    pub max_strain: f32,
    pub inverted_tets: usize,
}

pub struct SoftTissueSim {
    model: Arc<BakedSoftBody>,
    pub mesh: FemMesh,
    pub fascia: SlidingFascia,
    pub vbd: VbdSolver,
    pub nedo: NedoSolver,
    active_preset: CapturePreset,
    x: Vec<Vec3>,
    core_x: Vec<Vec3>,
    velocities: Vec<Vec3>,
    prev_accel: Vec<Vec3>,
    inner_normals: Vec<Vec3>,
    positions_arr: Vec<[f32; 3]>,
    displacements: Vec<f32>,
    vertex_strains: Vec<f32>,
    initialized_pose: bool,
}

impl SoftTissueSim {
    pub fn new(model: Arc<BakedSoftBody>) -> Self {
        let mesh = FemMesh::from_baked(&model);
        let fascia = SlidingFascia::new(&model, &mesh);
        let vbd = VbdSolver::new(&mesh);
        let nedo = NedoSolver::new(&model, &mesh);

        let n = model.num_verts();
        let num_surf = model.num_surface_verts;
        let x: Vec<Vec3> = model
            .rest_positions
            .iter()
            .map(|&p| Vec3::from_array(p))
            .collect();
        let core_x: Vec<Vec3> = x[..num_surf].to_vec();
        let inner_normals: Vec<Vec3> = model
            .inner_rest_normals
            .iter()
            .map(|&n| Vec3::from_array(n).normalize_or_zero())
            .collect();
        let positions_arr = model.rest_positions.clone();

        Self {
            model,
            mesh,
            fascia,
            vbd,
            nedo,
            active_preset: CapturePreset::default(),
            x,
            core_x,
            velocities: vec![Vec3::ZERO; n],
            prev_accel: vec![Vec3::ZERO; n],
            inner_normals,
            positions_arr,
            displacements: vec![0.0; n],
            vertex_strains: vec![0.0; n],
            initialized_pose: false,
        }
    }

    pub fn active_preset(&self) -> CapturePreset {
        self.active_preset
    }

    pub fn load_nedo_weights<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        self.nedo.load_weights(path)
    }

    pub fn has_nedo_weights(&self) -> bool {
        self.nedo.has_loaded_weights
    }

    pub fn reset(&mut self) {
        for (i, &p) in self.model.rest_positions.iter().enumerate() {
            self.x[i] = Vec3::from_array(p);
            self.positions_arr[i] = p;
            self.velocities[i] = Vec3::ZERO;
            self.prev_accel[i] = Vec3::ZERO;
            self.displacements[i] = 0.0;
            self.vertex_strains[i] = 0.0;
        }
        for (i, &n) in self.model.inner_rest_normals.iter().enumerate() {
            self.inner_normals[i] = Vec3::from_array(n).normalize_or_zero();
        }
        let num_surf = self.model.num_surface_verts;
        self.core_x.copy_from_slice(&self.x[..num_surf]);
        self.fascia.reset(&self.core_x, &self.inner_normals);
        self.initialized_pose = false;
    }

    pub fn step(&mut self, skin_mats: &[Mat4], config: &SimConfig) -> StepMetrics {
        let t0 = Instant::now();
        let n = self.model.num_verts();
        let num_surf = self.model.num_surface_verts;

        // Compute target LBS-skinned positions and inner core normals
        let x_skinned: Vec<Vec3> = (0..n)
            .into_par_iter()
            .map(|v| self.model.skin_vertex(v, skin_mats))
            .collect();
        let n_skinned: Vec<Vec3> = (0..num_surf)
            .into_par_iter()
            .map(|i| self.model.skin_inner_normal(i, skin_mats))
            .collect();

        // On the very first step, align mesh to initial posed frame without inducing teleport velocity
        if !self.initialized_pose {
            self.x.copy_from_slice(&x_skinned);
            self.core_x.copy_from_slice(&x_skinned[..num_surf]);
            self.mesh.skinned_targets.copy_from_slice(&x_skinned);
            self.inner_normals.copy_from_slice(&n_skinned);
            self.fascia.reset(&self.core_x, &self.inner_normals);
            self.initialized_pose = true;
        }

        if config.solver == SolverKind::Rigid {
            let dt = config.dt.max(1e-5);
            for v in 0..n {
                self.velocities[v] = (x_skinned[v] - self.x[v]) / dt;
                self.x[v] = x_skinned[v];
                self.positions_arr[v] = x_skinned[v].to_array();
                self.displacements[v] = 0.0;
            }
            self.core_x.copy_from_slice(&x_skinned[..num_surf]);
            self.inner_normals.copy_from_slice(&n_skinned);
            self.fascia.reset(&self.core_x, &self.inner_normals);
            let (max_strain, inverted_tets) =
                compute_strains_and_inversions(&self.mesh, &self.x, &mut self.vertex_strains);
            return StepMetrics {
                incremental_potential: 0.0,
                gradient_norm: 0.0,
                step_ms: t0.elapsed().as_secs_f32() * 1000.0,
                max_displacement_cm: 0.0,
                max_slide_cm: 0.0,
                max_strain,
                inverted_tets,
            };
        }

        // Apply capture preset live if changed, and sync dermal membrane scale
        if config.preset != self.active_preset {
            self.mesh.apply_preset(config.preset);
            self.active_preset = config.preset;
        }
        self.mesh.membrane_scale = config.dermal_membrane_scale.max(0.0);
        // Engage nonlinear collagen/fascial stiffening beyond physiological slack radius
        self.mesh.fascial_stiffness = 2_500.0 * config.stiffness_scale.max(0.2);

        let substeps = config.substeps.max(1);
        let h = config.dt.max(1e-5) / (substeps as f32);
        let gravity = Vec3::from_array(config.gravity);
        let mass_damping = self.mesh.membrane_params.mass_damping * config.damping_scale.max(0.0);
        let vel_damp_factor = 1.0 / (1.0 + mass_damping * h);

        let use_fascia = config.solver == SolverKind::Vbd
            && config.fascia_slip > 1e-4
            && !self.fascia.sliding_verts.is_empty();

        // Precompute rest-pose gravity rotated by each dynamic vertex's skinned bone frame
        // for Kim et al. (2017) gravity preload compensation.
        let rest_gravity = Vec3::new(0.0, -9.81, 0.0);
        let eff_gravity: Vec<Vec3> = if config.gravity_preload_compensation {
            (0..n)
                .into_par_iter()
                .map(|v| {
                    let is_dynamic = !self.mesh.is_pinned[v] || (use_fascia && self.fascia.is_sliding[v]);
                    if !is_dynamic || skin_mats.is_empty() {
                        Vec3::ZERO
                    } else {
                        let sw = self.model.skin_weights[v];
                        let mut rot_g = Vec3::ZERO;
                        let mut w_sum = 0.0f32;
                        for k in 0..4 {
                            let w = sw.weights[k];
                            if w > 1e-6 {
                                let b = sw.bones[k] as usize;
                                if b < skin_mats.len() {
                                    rot_g += skin_mats[b].transform_vector3(rest_gravity) * w;
                                    w_sum += w;
                                }
                            }
                        }
                        let g_rest_world = if w_sum > 1e-6 {
                            rot_g / w_sum
                        } else {
                            rest_gravity
                        };
                        gravity - g_rest_world
                    }
                })
                .collect()
        } else {
            vec![gravity; n]
        };

        let x_pinned_start = self.x.clone();
        let core_start = self.core_x.clone();
        let x_target_start = self.mesh.skinned_targets.clone();
        let n_start = self.inner_normals.clone();
        let mut x_tilde = vec![Vec3::ZERO; n];
        let mut core_sub = vec![Vec3::ZERO; num_surf];
        let mut last_prev_tets = Vec::new();

        for s in 0..substeps {
            let alpha = (s + 1) as f32 / (substeps as f32);
            let x_prev = self.x.clone();
            let v_prev = self.velocities.clone();
            let prev_tets = self.mesh.snapshot_prev_state(&x_prev);

            // Interpolate pinned kinematic vertices, skinned targets, core surface, and inner normals smoothly
            for v in 0..n {
                self.mesh.skinned_targets[v] = x_target_start[v].lerp(x_skinned[v], alpha);
                let is_sliding_v = use_fascia && self.fascia.is_sliding[v];
                if self.mesh.is_pinned[v] && !is_sliding_v {
                    self.x[v] = x_pinned_start[v].lerp(x_skinned[v], alpha);
                }
            }
            for i in 0..num_surf {
                core_sub[i] = core_start[i].lerp(x_skinned[i], alpha);
                let ni = n_start[i].lerp(n_skinned[i], alpha);
                self.inner_normals[i] = if ni.length_squared() > 1e-8 {
                    ni.normalize()
                } else {
                    n_skinned[i]
                };
            }

            // Inertial prediction + Chen et al. (2024) adaptive initialization for unpinned outer vertices
            for &v in &self.mesh.unpinned_verts {
                let v_damped = v_prev[v] * vel_damp_factor;
                let g_v = eff_gravity[v];
                let xt = x_prev[v] + v_damped * h + g_v * (h * h);
                x_tilde[v] = xt;

                if config.adaptive_init {
                    let g2 = g_v.length_squared();
                    let a_factor = if g2 > 1e-6 {
                        (self.prev_accel[v].dot(g_v) / g2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    self.x[v] = x_prev[v] + v_damped * h + g_v * (a_factor * h * h);
                } else {
                    self.x[v] = xt;
                }
            }

            // Inertial prediction + surface anchor sync for sliding inner fascia vertices
            if use_fascia {
                for &v in &self.fascia.sliding_verts {
                    let v_damped = v_prev[v] * vel_damp_factor;
                    let n_v = self.inner_normals[v];
                    let g_v = eff_gravity[v];
                    let g_tan = g_v - n_v * g_v.dot(n_v);
                    let xt = x_prev[v] + v_damped * h + g_tan * (h * h);
                    x_tilde[v] = xt;
                    self.x[v] = xt;
                }
                self.fascia.sync_to_core(&self.x, &core_sub, &self.inner_normals);
                self.fascia.project_onto_core(&mut self.x, &core_sub, &self.inner_normals);
            }

            let pen_normals = if use_fascia {
                &self.fascia.anchor_normal
            } else {
                &self.inner_normals
            };
            enforce_penetration_constraints(
                &mut self.x,
                num_surf,
                &self.mesh.is_pinned,
                pen_normals,
                config.core_penetration_eps,
                config.floor_y,
            );

            match config.solver {
                SolverKind::Vbd => {
                    if use_fascia {
                        self.vbd.solve_with_fascia(
                            &self.mesh,
                            &mut self.fascia,
                            &mut self.x,
                            &x_tilde,
                            &core_sub,
                            &self.inner_normals,
                            Some(&prev_tets),
                            h,
                            config.iterations,
                            config.stiffness_scale,
                            config.damping_scale,
                            config.core_penetration_eps,
                            config.floor_y,
                            config.chebyshev_rho,
                            config.fascia_slip,
                        );
                    } else {
                        self.vbd.solve_accelerated(
                            &self.mesh,
                            &mut self.x,
                            &x_tilde,
                            Some(&prev_tets),
                            &self.inner_normals,
                            h,
                            config.iterations,
                            config.stiffness_scale,
                            config.damping_scale,
                            config.core_penetration_eps,
                            config.floor_y,
                            config.chebyshev_rho,
                        );
                    }
                }
                SolverKind::Nedo => {
                    self.nedo.solve(
                        &self.mesh,
                        &mut self.x,
                        &x_tilde,
                        &self.velocities,
                        Some(&prev_tets),
                        &self.inner_normals,
                        h,
                        config.iterations,
                        config.stiffness_scale,
                        config.damping_scale,
                        config.core_penetration_eps,
                        config.floor_y,
                    );
                }
                SolverKind::Rigid => unreachable!(),
            }

            // Update velocities & previous acceleration (for adaptive initialization)
            const MAX_VEL: f32 = 50.0;
            for v in 0..n {
                let mut vel = (self.x[v] - x_prev[v]) / h;
                let vlen2 = vel.length_squared();
                if vlen2 > MAX_VEL * MAX_VEL {
                    vel *= MAX_VEL / vlen2.sqrt();
                }
                self.prev_accel[v] = (vel - v_prev[v]) / h;
                self.velocities[v] = vel;
            }

            if s + 1 == substeps {
                last_prev_tets = prev_tets;
            }
        }

        self.core_x.copy_from_slice(&x_skinned[..num_surf]);
        let max_slide_m = if use_fascia {
            self.fascia.update_slide_distances(&self.x, &self.core_x)
        } else {
            self.fascia.slide_distances.fill(0.0);
            0.0
        };

        // Sync output arrays & compute metrics
        let mut max_disp = 0.0f32;
        for v in 0..n {
            self.positions_arr[v] = self.x[v].to_array();
            if self.mesh.is_pinned[v] {
                self.displacements[v] = 0.0;
            } else {
                let d = (self.x[v] - x_skinned[v]).length();
                self.displacements[v] = d;
                if d > max_disp {
                    max_disp = d;
                }
            }
        }

        let inc_pot = incremental_potential(
            &self.mesh,
            &self.x,
            &x_tilde,
            Some(&last_prev_tets),
            h,
            config.stiffness_scale,
            config.damping_scale,
        ) + if use_fascia {
            self.fascia
                .energy(&self.mesh, &self.x, &self.core_x, config.fascia_slip) as f32
        } else {
            0.0
        };
        let (grads, _) = unpinned_grad_and_diag_hess(
            &self.mesh,
            &self.x,
            &x_tilde,
            Some(&last_prev_tets),
            h,
            config.stiffness_scale,
            config.damping_scale,
        );
        let grad_norm = grads
            .iter()
            .map(|g| g.length_squared() as f64)
            .sum::<f64>()
            .sqrt() as f32;

        let (max_strain, inverted_tets) =
            compute_strains_and_inversions(&self.mesh, &self.x, &mut self.vertex_strains);

        StepMetrics {
            incremental_potential: inc_pot,
            gradient_norm: grad_norm,
            step_ms: t0.elapsed().as_secs_f32() * 1000.0,
            max_displacement_cm: max_disp * 100.0,
            max_slide_cm: max_slide_m * 100.0,
            max_strain,
            inverted_tets,
        }
    }

    pub fn apply_poke_impulse(&mut self, hit_pos: Vec3, impulse_vel: Vec3, radius: f32) {
        if radius <= 1e-6 {
            return;
        }
        for &v in &self.mesh.unpinned_verts {
            let dist = (self.x[v] - hit_pos).length();
            if dist < radius {
                let u = 1.0 - dist / radius;
                let w = u * u;
                self.velocities[v] += impulse_vel * w;
            }
        }
        // Also impart a gentle tangential shear impulse to sliding inner fascia under the poke
        for &v in &self.fascia.sliding_verts {
            let dist = (self.x[v] - hit_pos).length();
            if dist < radius {
                let u = 1.0 - dist / radius;
                let w = 0.5 * u * u;
                let n = self.fascia.anchor_normal[v];
                let tan_imp = impulse_vel - n * impulse_vel.dot(n);
                self.velocities[v] += tan_imp * w;
            }
        }
    }

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions_arr
    }

    pub fn displacements(&self) -> &[f32] {
        &self.displacements
    }

    pub fn slide_distances(&self) -> &[f32] {
        &self.fascia.slide_distances
    }

    pub fn vertex_strains(&self) -> &[f32] {
        &self.vertex_strains
    }

    pub fn model(&self) -> &BakedSoftBody {
        &self.model
    }
}
