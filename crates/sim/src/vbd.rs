use crate::fascia::SlidingFascia;
use crate::fem::{
    enforce_penetration_constraints, enforce_penetration_constraints_tracked, solve_spd_3x3,
    vertex_grad_hess, FemMesh, TetPrevState,
};
use glam::Vec3;
use rayon::prelude::*;

/// Vertex Block Descent (VBD) parallel Gauss-Seidel solver using greedy graph coloring.
#[derive(Debug, Clone)]
pub struct VbdSolver {
    /// Unpinned global vertex indices partitioned into independent color sets.
    /// No two vertices in the same color group share a tetrahedron, so they can be
    /// updated in parallel without data races.
    pub color_groups: Vec<Vec<usize>>,
    /// Maximum displacement magnitude (meters) allowed in a single block Newton update.
    pub max_step: f32,
}

impl VbdSolver {
    /// Precompute greedy graph coloring over unpinned vertices.
    pub fn new(mesh: &FemMesh) -> Self {
        let num_unpinned = mesh.unpinned_verts.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_unpinned];

        for tet in &mesh.tets {
            let mut local_u = [None; 4];
            for (k, &v) in tet.verts.iter().enumerate() {
                local_u[k] = mesh.vert_to_unpinned[v];
            }
            for i in 0..4 {
                if let Some(ui) = local_u[i] {
                    for j in (i + 1)..4 {
                        if let Some(uj) = local_u[j] {
                            adj[ui].push(uj);
                            adj[uj].push(ui);
                        }
                    }
                }
            }
        }

        // Also include dermal skin membrane edges so color sweeps are conflict-free for both
        // volumetric tetrahedra and outer skin membrane springs.
        for edge in &mesh.membrane_edges {
            if let (Some(u0), Some(u1)) = (
                mesh.vert_to_unpinned[edge.v0],
                mesh.vert_to_unpinned[edge.v1],
            ) {
                adj[u0].push(u1);
                adj[u1].push(u0);
            }
        }

        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
        }

        // Greedy coloring (largest-degree-first ordering reduces number of colors)
        let mut order: Vec<usize> = (0..num_unpinned).collect();
        order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()));

        let mut colors = vec![usize::MAX; num_unpinned];
        let mut used = Vec::new();
        let mut num_colors = 0usize;

        for &u in &order {
            used.clear();
            for &nbr in &adj[u] {
                let c = colors[nbr];
                if c != usize::MAX {
                    if c >= used.len() {
                        used.resize(c + 1, false);
                    }
                    used[c] = true;
                }
            }
            let mut chosen = 0;
            while chosen < used.len() && used[chosen] {
                chosen += 1;
            }
            colors[u] = chosen;
            if chosen + 1 > num_colors {
                num_colors = chosen + 1;
            }
        }

        let mut color_groups = vec![Vec::new(); num_colors];
        for (u, &c) in colors.iter().enumerate() {
            color_groups[c].push(mesh.unpinned_verts[u]);
        }

        Self {
            color_groups,
            max_step: 0.05,
        }
    }

    pub fn num_colors(&self) -> usize {
        self.color_groups.len()
    }

    /// Perform one full VBD Gauss-Seidel sweep across all color groups, followed by
    /// inner-core penetration truncation and floor clamping.
    #[allow(clippy::too_many_arguments)]
    pub fn step_iteration(
        &self,
        mesh: &FemMesh,
        x: &mut [Vec3],
        x_tilde: &[Vec3],
        prev_tets: Option<&[TetPrevState]>,
        inner_skinned_normals: &[Vec3],
        dt: f32,
        stiffness_scale: f32,
        damping_scale: f32,
        core_penetration_eps: f32,
        floor_y: f32,
    ) {
        let max_step_sq = self.max_step * self.max_step;

        for group in &self.color_groups {
            let updates: Vec<(usize, Vec3)> = group
                .par_iter()
                .map(|&v| {
                    let (g, h) = vertex_grad_hess(
                        mesh,
                        v,
                        x,
                        x_tilde,
                        prev_tets,
                        dt,
                        stiffness_scale,
                        damping_scale,
                    );
                    let mut dx = solve_spd_3x3(h, -g);
                    let len2 = dx.length_squared();
                    if len2 > max_step_sq {
                        dx *= self.max_step / len2.sqrt();
                    }
                    (v, x[v] + dx)
                })
                .collect();

            for (v, new_pos) in updates {
                x[v] = new_pos;
            }
        }

        enforce_penetration_constraints(
            x,
            mesh.num_surface_verts,
            &mesh.is_pinned,
            inner_skinned_normals,
            core_penetration_eps,
            floor_y,
        );
    }

    /// Run `iterations` full VBD iterations (plain Gauss-Seidel without Chebyshev).
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &self,
        mesh: &FemMesh,
        x: &mut [Vec3],
        x_tilde: &[Vec3],
        prev_tets: Option<&[TetPrevState]>,
        inner_skinned_normals: &[Vec3],
        dt: f32,
        iterations: usize,
        stiffness_scale: f32,
        damping_scale: f32,
        core_penetration_eps: f32,
        floor_y: f32,
    ) {
        self.solve_accelerated(
            mesh,
            x,
            x_tilde,
            prev_tets,
            inner_skinned_normals,
            dt,
            iterations,
            stiffness_scale,
            damping_scale,
            core_penetration_eps,
            floor_y,
            0.0,
        );
    }

    /// Run `iterations` VBD iterations with Chen et al. (SIGGRAPH 2024) collision-safe
    /// Chebyshev semi-iterative acceleration (`chebyshev_rho` in `[0.0, 0.96]`; `0.0` disables).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_accelerated(
        &self,
        mesh: &FemMesh,
        x: &mut [Vec3],
        x_tilde: &[Vec3],
        prev_tets: Option<&[TetPrevState]>,
        inner_skinned_normals: &[Vec3],
        dt: f32,
        iterations: usize,
        stiffness_scale: f32,
        damping_scale: f32,
        core_penetration_eps: f32,
        floor_y: f32,
        chebyshev_rho: f32,
    ) {
        let rho = chebyshev_rho.clamp(0.0, 0.96);
        let use_cheb = rho > 1e-4 && iterations > 1;

        if !use_cheb {
            for _ in 0..iterations {
                self.step_iteration(
                    mesh,
                    x,
                    x_tilde,
                    prev_tets,
                    inner_skinned_normals,
                    dt,
                    stiffness_scale,
                    damping_scale,
                    core_penetration_eps,
                    floor_y,
                );
            }
            return;
        }

        let max_step_sq = self.max_step * self.max_step;
        let rho2 = rho * rho;
        let mut omega = 1.0f32;
        let mut x_prev_iter = x.to_vec();
        let mut x_before_sweep = x.to_vec();
        let mut collided = vec![false; x.len()];

        for iter in 0..iterations {
            x_before_sweep.copy_from_slice(x);

            for group in &self.color_groups {
                let updates: Vec<(usize, Vec3)> = group
                    .par_iter()
                    .map(|&v| {
                        let (g, h) = vertex_grad_hess(
                            mesh,
                            v,
                            x,
                            x_tilde,
                            prev_tets,
                            dt,
                            stiffness_scale,
                            damping_scale,
                        );
                        let mut dx = solve_spd_3x3(h, -g);
                        let len2 = dx.length_squared();
                        if len2 > max_step_sq {
                            dx *= self.max_step / len2.sqrt();
                        }
                        (v, x[v] + dx)
                    })
                    .collect();

                for (v, new_pos) in updates {
                    x[v] = new_pos;
                }
            }

            // Chebyshev recurrence (Wang 2015 / Chen et al. SIGGRAPH 2024):
            //   iter 0: omega = 1
            //   iter 1: omega = 2 / (2 - rho^2)
            //   iter k: omega = 4 / (4 - rho^2 * omega_{k-1})
            // Skip Chebyshev on vertices that underwent collision clamping on the previous iteration.
            omega = if iter == 0 {
                1.0
            } else if iter == 1 {
                2.0 / (2.0 - rho2)
            } else {
                4.0 / (4.0 - rho2 * omega)
            };

            if iter >= 1 && omega > 1.0 {
                let alpha = omega - 1.0;
                for &v in &mesh.unpinned_verts {
                    if !collided[v] {
                        let delta = x[v] - x_prev_iter[v];
                        let extra = delta * alpha;
                        let extra_len2 = extra.length_squared();
                        let clamped_extra = if extra_len2 > max_step_sq {
                            extra * (self.max_step / extra_len2.sqrt())
                        } else {
                            extra
                        };
                        x[v] += clamped_extra;
                    }
                }
            }

            enforce_penetration_constraints_tracked(
                x,
                mesh.num_surface_verts,
                &mesh.is_pinned,
                inner_skinned_normals,
                core_penetration_eps,
                floor_y,
                &mut collided,
            );

            x_prev_iter.copy_from_slice(&x_before_sweep);
        }
    }

    /// Run `iterations` VBD iterations with Chebyshev acceleration AND sliding superficial-fascia
    /// inner boundary coupling (local mesh-walk surface projection + tangential fascial tether).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_with_fascia(
        &self,
        mesh: &FemMesh,
        fascia: &mut SlidingFascia,
        x: &mut [Vec3],
        x_tilde: &[Vec3],
        core_x: &[Vec3],
        core_normals: &[Vec3],
        prev_tets: Option<&[TetPrevState]>,
        dt: f32,
        iterations: usize,
        stiffness_scale: f32,
        damping_scale: f32,
        core_penetration_eps: f32,
        floor_y: f32,
        chebyshev_rho: f32,
        fascia_slip: f32,
    ) {
        if fascia_slip <= 1e-4 || fascia.sliding_verts.is_empty() {
            self.solve_accelerated(
                mesh,
                x,
                x_tilde,
                prev_tets,
                core_normals,
                dt,
                iterations,
                stiffness_scale,
                damping_scale,
                core_penetration_eps,
                floor_y,
                chebyshev_rho,
            );
            return;
        }

        let rho = chebyshev_rho.clamp(0.0, 0.96);
        let use_cheb = rho > 1e-4 && iterations > 1;
        let max_step_sq = self.max_step * self.max_step;
        let inner_max_step = (self.max_step * 0.4).max(0.015);
        let inner_max_step_sq = inner_max_step * inner_max_step;
        let rho2 = rho * rho;
        let mut omega = 1.0f32;
        let mut x_prev_iter = x.to_vec();
        let mut x_before_sweep = x.to_vec();
        let mut collided = vec![false; x.len()];

        for iter in 0..iterations {
            if use_cheb {
                x_before_sweep.copy_from_slice(x);
            }

            // 1. Solve outer unpinned skin vertices (parallel graph-colored VBD)
            for group in &self.color_groups {
                let updates: Vec<(usize, Vec3)> = group
                    .par_iter()
                    .map(|&v| {
                        let (g, h) = vertex_grad_hess(
                            mesh,
                            v,
                            x,
                            x_tilde,
                            prev_tets,
                            dt,
                            stiffness_scale,
                            damping_scale,
                        );
                        let mut dx = solve_spd_3x3(h, -g);
                        let len2 = dx.length_squared();
                        if len2 > max_step_sq {
                            dx *= self.max_step / len2.sqrt();
                        }
                        (v, x[v] + dx)
                    })
                    .collect();

                for (v, new_pos) in updates {
                    x[v] = new_pos;
                }
            }

            // 2. Solve sliding inner fascia vertices (parallel graph-colored VBD)
            for group in &fascia.color_groups {
                let updates: Vec<(usize, Vec3)> = group
                    .par_iter()
                    .map(|&v| {
                        let (g, h) = fascia.vertex_grad_hess(
                            mesh,
                            v,
                            x,
                            x_tilde,
                            core_x,
                            prev_tets,
                            dt,
                            stiffness_scale,
                            damping_scale,
                            fascia_slip,
                        );
                        let mut dx = solve_spd_3x3(h, -g);
                        let len2 = dx.length_squared();
                        if len2 > inner_max_step_sq {
                            dx *= inner_max_step / len2.sqrt();
                        }
                        (v, x[v] + dx)
                    })
                    .collect();

                for (v, new_pos) in updates {
                    x[v] = new_pos;
                }
            }

            // 3. Collision-safe Chebyshev acceleration on outer skin vertices
            if use_cheb {
                omega = if iter == 0 {
                    1.0
                } else if iter == 1 {
                    2.0 / (2.0 - rho2)
                } else {
                    4.0 / (4.0 - rho2 * omega)
                };

                if iter >= 1 && omega > 1.0 {
                    let alpha = omega - 1.0;
                    for &v in &mesh.unpinned_verts {
                        if !collided[v] {
                            let delta = x[v] - x_prev_iter[v];
                            let extra = delta * alpha;
                            let extra_len2 = extra.length_squared();
                            let clamped_extra = if extra_len2 > max_step_sq {
                                extra * (self.max_step / extra_len2.sqrt())
                            } else {
                                extra
                            };
                            x[v] += clamped_extra;
                        }
                    }
                }
            }

            // 4. Strictly project sliding inner vertices back onto the skinned core surface
            //    (every 2nd iteration + final iteration; stiff normal penalty holds tangent plane in between)
            if iter % 2 == 1 || iter + 1 == iterations {
                fascia.project_onto_core(x, core_x, core_normals);
            }

            // 5. Enforce outer skin non-penetration against the slid inner boundary + floor
            enforce_penetration_constraints_tracked(
                x,
                mesh.num_surface_verts,
                &mesh.is_pinned,
                &fascia.anchor_normal,
                core_penetration_eps,
                floor_y,
                &mut collided,
            );

            if use_cheb {
                x_prev_iter.copy_from_slice(&x_before_sweep);
            }
        }
    }
}
