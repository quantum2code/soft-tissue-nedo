use crate::fem::{
    enforce_penetration_constraints, solve_spd_3x3, vertex_grad_hess, FemMesh, TetPrevState,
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

    /// Run `iterations` full VBD iterations.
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
    }
}
