pub mod fem;
pub mod nedo;
pub mod vbd;

use crate::fem::{
    compute_strains_and_inversions, enforce_penetration_constraints, incremental_potential,
    unpinned_grad_and_diag_hess, FemMesh,
};
use crate::nedo::NedoSolver;
use crate::vbd::VbdSolver;
use anyhow::Result;
use glam::{Mat4, Vec3};
use rayon::prelude::*;
use soft_core::BakedSoftBody;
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
    pub dt: f32,
    pub substeps: usize,
    pub iterations: usize,
    pub stiffness_scale: f32,
    pub damping_scale: f32,
    pub gravity: [f32; 3],
    pub core_penetration_eps: f32,
    pub floor_y: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            solver: SolverKind::Vbd,
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 6,
            stiffness_scale: 1.0,
            damping_scale: 1.0,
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
    pub max_strain: f32,
    pub inverted_tets: usize,
}

pub struct SoftTissueSim {
    model: Arc<BakedSoftBody>,
    pub mesh: FemMesh,
    pub vbd: VbdSolver,
    pub nedo: NedoSolver,
    x: Vec<Vec3>,
    velocities: Vec<Vec3>,
    inner_normals: Vec<Vec3>,
    positions_arr: Vec<[f32; 3]>,
    displacements: Vec<f32>,
    vertex_strains: Vec<f32>,
    initialized_pose: bool,
}

impl SoftTissueSim {
    pub fn new(model: Arc<BakedSoftBody>) -> Self {
        let mesh = FemMesh::from_baked(&model);
        let vbd = VbdSolver::new(&mesh);
        let nedo = NedoSolver::new(&model, &mesh);

        let n = model.num_verts();
        let x: Vec<Vec3> = model
            .rest_positions
            .iter()
            .map(|&p| Vec3::from_array(p))
            .collect();
        let inner_normals: Vec<Vec3> = model
            .inner_rest_normals
            .iter()
            .map(|&n| Vec3::from_array(n).normalize_or_zero())
            .collect();
        let positions_arr = model.rest_positions.clone();

        Self {
            model,
            mesh,
            vbd,
            nedo,
            x,
            velocities: vec![Vec3::ZERO; n],
            inner_normals,
            positions_arr,
            displacements: vec![0.0; n],
            vertex_strains: vec![0.0; n],
            initialized_pose: false,
        }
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
            self.displacements[i] = 0.0;
            self.vertex_strains[i] = 0.0;
        }
        for (i, &n) in self.model.inner_rest_normals.iter().enumerate() {
            self.inner_normals[i] = Vec3::from_array(n).normalize_or_zero();
        }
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
            self.inner_normals.copy_from_slice(&n_skinned);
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
            self.inner_normals.copy_from_slice(&n_skinned);
            let (max_strain, inverted_tets) =
                compute_strains_and_inversions(&self.mesh, &self.x, &mut self.vertex_strains);
            return StepMetrics {
                incremental_potential: 0.0,
                gradient_norm: 0.0,
                step_ms: t0.elapsed().as_secs_f32() * 1000.0,
                max_displacement_cm: 0.0,
                max_strain,
                inverted_tets,
            };
        }

        let substeps = config.substeps.max(1);
        let h = config.dt.max(1e-5) / (substeps as f32);
        let gravity = Vec3::from_array(config.gravity);

        let x_pinned_start = self.x.clone();
        let n_start = self.inner_normals.clone();
        let mut x_tilde = vec![Vec3::ZERO; n];
        let mut last_prev_tets = Vec::new();

        for s in 0..substeps {
            let alpha = (s + 1) as f32 / (substeps as f32);
            let x_prev = self.x.clone();
            let prev_tets = self.mesh.snapshot_prev_state(&x_prev);

            // Interpolate pinned kinematic vertices and inner normals smoothly across substeps
            for v in 0..n {
                if self.mesh.is_pinned[v] {
                    self.x[v] = x_pinned_start[v].lerp(x_skinned[v], alpha);
                }
            }
            for i in 0..num_surf {
                let ni = n_start[i].lerp(n_skinned[i], alpha);
                self.inner_normals[i] = if ni.length_squared() > 1e-8 {
                    ni.normalize()
                } else {
                    n_skinned[i]
                };
            }

            // Inertial prediction + warm start for unpinned vertices
            for &v in &self.mesh.unpinned_verts {
                let xt = x_prev[v] + self.velocities[v] * h + gravity * (h * h);
                x_tilde[v] = xt;
                self.x[v] = xt;
            }

            enforce_penetration_constraints(
                &mut self.x,
                num_surf,
                &self.mesh.is_pinned,
                &self.inner_normals,
                config.core_penetration_eps,
                config.floor_y,
            );

            match config.solver {
                SolverKind::Vbd => {
                    self.vbd.solve(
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
                    );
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

            // Update velocities with safety clamp
            const MAX_VEL: f32 = 50.0;
            for v in 0..n {
                let mut vel = (self.x[v] - x_prev[v]) / h;
                let vlen2 = vel.length_squared();
                if vlen2 > MAX_VEL * MAX_VEL {
                    vel *= MAX_VEL / vlen2.sqrt();
                }
                self.velocities[v] = vel;
            }

            if s + 1 == substeps {
                last_prev_tets = prev_tets;
            }
        }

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
        );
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
    }

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions_arr
    }

    pub fn displacements(&self) -> &[f32] {
        &self.displacements
    }

    pub fn vertex_strains(&self) -> &[f32] {
        &self.vertex_strains
    }

    pub fn model(&self) -> &BakedSoftBody {
        &self.model
    }
}
