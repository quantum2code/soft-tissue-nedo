use crate::fem::{outer_product, tet_vertex_grad_hess, FemMesh, TetPrevState};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use soft_core::{AnatomicalRegion, BakedSoftBody};
use std::collections::HashMap;

/// Exact closest point on triangle `(a, b, c)` to query point `p`
/// (Christer Ericson, *Real-Time Collision Detection*, Section 5.1.5).
/// Returns `(closest_point, barycentric_weights [u, v, w], dist_sq)`.
#[inline]
pub fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3], f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0], (p - a).length_squared());
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0], (p - b).length_squared());
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        let q = a + ab * v;
        return (q, [1.0 - v, v, 0.0], (p - q).length_squared());
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0], (p - c).length_squared());
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        let q = a + ac * w;
        return (q, [1.0 - w, 0.0, w], (p - q).length_squared());
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = ((d4 - d3) + (d5 - d6)).max(1e-12);
        let w = (d4 - d3) / denom;
        let q = b + (c - b) * w;
        return (q, [0.0, 1.0 - w, w], (p - q).length_squared());
    }

    let denom = (va + vb + vc).max(1e-12);
    let v = vb / denom;
    let w = vc / denom;
    let u = (1.0 - v - w).clamp(0.0, 1.0);
    let q = a + ab * v + ac * w;
    (q, [u, v, w], (p - q).length_squared())
}

/// Anatomical fascial attachment weight in `[0.0, 1.0]` for a body region.
/// Lower values allow freer tangential sliding (abdomen, chest/ribcage, thighs);
/// higher values represent tighter fascial tethering (forearms, shins, bony anchors).
#[inline]
fn region_fascia_attachment(region: AnatomicalRegion) -> f32 {
    match region {
        AnatomicalRegion::Abdomen => 0.15,
        AnatomicalRegion::Chest => 0.35,
        AnatomicalRegion::Thigh => 0.22,
        AnatomicalRegion::HipGlute => 0.25,
        AnatomicalRegion::UpperArm => 0.28,
        AnatomicalRegion::Forearm => 0.52,
        AnatomicalRegion::Shin => 0.58,
        AnatomicalRegion::HeadNeck | AnatomicalRegion::HandFoot | AnatomicalRegion::Other => 1.0,
    }
}

/// Sliding superficial-fascia inner boundary solver state.
///
/// Decouples eligible inner-core vertices of the volumetric tetrahedral shell so they can glide
/// tangentially along the skinned `base-g8` surface (Weta Tissue / Ziva VFX sliding fascia),
/// eliminating tet skew/inversion in thin areas while keeping volumetric fat jiggle intact.
#[derive(Debug, Clone)]
pub struct SlidingFascia {
    pub num_surface_verts: usize,
    pub inner_tris: Vec<[u32; 3]>,
    /// 3 edge-adjacent triangle indices per inner triangle (`u32::MAX` if boundary edge).
    pub inner_tri_adj: Vec<[u32; 3]>,
    /// Incident inner triangles per inner vertex (for corner-crossing during local mesh walks).
    pub vert_tris: Vec<Vec<u32>>,
    /// Global indices (`< num_surface_verts`) of inner vertices allowed to slide on the core.
    pub sliding_verts: Vec<usize>,
    /// Per-vertex flag (length `num_verts`) indicating whether vertex is a sliding inner vertex.
    pub is_sliding: Vec<bool>,
    /// Anatomical fascial attachment weight in `[0.0, 1.0]` per vertex.
    pub attachment: Vec<f32>,
    /// Physiological max tangential slide radius (meters) before nonlinear collagen lock engages.
    pub max_slide: Vec<f32>,
    /// Conflict-free greedy graph coloring over `sliding_verts` for parallel VBD sweeps.
    pub color_groups: Vec<Vec<usize>>,

    /// Current host triangle on the skinned `base-g8` surface per inner vertex.
    pub host_tri: Vec<u32>,
    /// Current closest-point anchor on the skinned `base-g8` surface per inner vertex.
    pub anchor_pos: Vec<Vec3>,
    /// Smoothly interpolated outward normal at `anchor_pos` per inner vertex.
    pub anchor_normal: Vec<Vec3>,
    /// Tangential slide distance (meters) per vertex (mirrored to outer counterpart for rendering).
    pub slide_distances: Vec<f32>,
}

/// Base normal contact stiffness multiplier (`k_n = NORMAL_STIFFNESS_FACTOR * m_v`).
pub const NORMAL_STIFFNESS_FACTOR: f32 = 200_000.0;
/// Base tangential fascial spring multiplier (`k_t = TANGENT_STIFFNESS_FACTOR * m_v * attachment * slip_scale`).
pub const TANGENT_STIFFNESS_FACTOR: f32 = 12_000.0;
/// Nonlinear collagen wall stiffness beyond `max_slide` (`k_wall = SLIDE_WALL_FACTOR * m_v`).
pub const SLIDE_WALL_FACTOR: f32 = 60_000.0;

impl SlidingFascia {
    pub fn new(model: &BakedSoftBody, mesh: &FemMesh) -> Self {
        let num_verts = model.num_verts();
        let num_surf = model.num_surface_verts;
        let inner_tris = model.inner_triangles.clone();

        // Build vertex -> incident inner triangles map and edge-adjacency table
        let mut vert_tris: Vec<Vec<u32>> = vec![Vec::new(); num_surf];
        let mut edge_map: HashMap<(u32, u32), Vec<(u32, usize)>> = HashMap::new();
        for (ti, tri) in inner_tris.iter().enumerate() {
            let ti_u32 = ti as u32;
            for &v in tri {
                if (v as usize) < num_surf {
                    vert_tris[v as usize].push(ti_u32);
                }
            }
            let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
            for (ei, &(a, b)) in edges.iter().enumerate() {
                let key = if a < b { (a, b) } else { (b, a) };
                edge_map.entry(key).or_default().push((ti_u32, ei));
            }
        }

        let mut inner_tri_adj = vec![[u32::MAX; 3]; inner_tris.len()];
        for entries in edge_map.values() {
            if entries.len() == 2 {
                let (t0, e0) = entries[0];
                let (t1, e1) = entries[1];
                inner_tri_adj[t0 as usize][e0] = t1;
                inner_tri_adj[t1 as usize][e1] = t0;
            }
        }

        // Build 1-ring inner vertex adjacency for smooth boundary falloff
        let mut inner_nbrs: Vec<Vec<usize>> = vec![Vec::new(); num_surf];
        for tri in &inner_tris {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if a < num_surf && b < num_surf && c < num_surf {
                inner_nbrs[a].extend_from_slice(&[b, c]);
                inner_nbrs[b].extend_from_slice(&[a, c]);
                inner_nbrs[c].extend_from_slice(&[a, b]);
            }
        }
        for nbrs in &mut inner_nbrs {
            nbrs.sort_unstable();
            nbrs.dedup();
        }

        // Determine which inner vertices are eligible to slide:
        // - belongs to at least one tet AND at least one inner triangle
        // - anatomical region is mobile (attachment < 0.95)
        // - outer counterpart is unpinned
        let mut is_sliding = vec![false; num_verts];
        let mut attachment = vec![1.0f32; num_verts];
        let mut max_slide = vec![0.02f32; num_verts];

        for i in 0..num_surf {
            let outer_v = i + num_surf;
            let region = model
                .surface_regions
                .get(i)
                .copied()
                .unwrap_or(AnatomicalRegion::Other);
            let base_att = region_fascia_attachment(region);
            attachment[i] = base_att;
            if outer_v < num_verts {
                attachment[outer_v] = base_att;
            }

            let has_tet = !mesh.vert_tets[i].is_empty();
            let has_tri = !vert_tris[i].is_empty();
            let outer_unpinned = outer_v < num_verts && !mesh.is_pinned[outer_v];
            if has_tet && has_tri && outer_unpinned && base_att < 0.95 {
                is_sliding[i] = true;
            }
        }

        // Smooth boundary transition: any sliding vertex touching a non-sliding inner neighbor
        // gets stronger attachment so sliding tapers cleanly into pinned zones (neck/wrists/ankles).
        let is_sliding_initial = is_sliding.clone();
        for i in 0..num_surf {
            if !is_sliding_initial[i] {
                continue;
            }
            let touches_fixed = inner_nbrs[i].iter().any(|&nb| !is_sliding_initial[nb]);
            if touches_fixed {
                attachment[i] = attachment[i].max(0.75);
            }
            // Physiological max tangential slide: ~2.0–3.5 cm (freer where attachment is lower)
            max_slide[i] = (0.036 - 0.020 * attachment[i]).clamp(0.012, 0.036);
        }

        let mut sliding_verts = Vec::new();
        let mut vert_to_sliding = vec![None; num_verts];
        for i in 0..num_surf {
            if is_sliding[i] {
                vert_to_sliding[i] = Some(sliding_verts.len());
                sliding_verts.push(i);
            }
        }

        // Greedy graph coloring over sliding_verts so no two vertices in the same color group
        // share a tetrahedron.
        let num_s = sliding_verts.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_s];
        for tet in &mesh.tets {
            let mut local_s = [None; 4];
            for (k, &v) in tet.verts.iter().enumerate() {
                local_s[k] = vert_to_sliding[v];
            }
            for a in 0..4 {
                if let Some(sa) = local_s[a] {
                    for b in (a + 1)..4 {
                        if let Some(sb) = local_s[b] {
                            adj[sa].push(sb);
                            adj[sb].push(sa);
                        }
                    }
                }
            }
        }
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
        }

        let mut order: Vec<usize> = (0..num_s).collect();
        order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()));

        let mut colors = vec![usize::MAX; num_s];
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
            color_groups[c].push(sliding_verts[u]);
        }

        // Initialize host triangle, anchor positions, and normals at rest pose
        let mut host_tri = vec![u32::MAX; num_surf];
        for i in 0..num_surf {
            if let Some(&t) = vert_tris[i].first() {
                host_tri[i] = t;
            }
        }
        let anchor_pos: Vec<Vec3> = (0..num_surf)
            .map(|i| Vec3::from_array(model.rest_positions[i]))
            .collect();
        let anchor_normal: Vec<Vec3> = (0..num_surf)
            .map(|i| Vec3::from_array(model.inner_rest_normals[i]).normalize_or_zero())
            .collect();

        Self {
            num_surface_verts: num_surf,
            inner_tris,
            inner_tri_adj,
            vert_tris,
            sliding_verts,
            is_sliding,
            attachment,
            max_slide,
            color_groups,
            host_tri,
            anchor_pos,
            anchor_normal,
            slide_distances: vec![0.0; num_verts],
        }
    }

    pub fn reset(&mut self, core_x: &[Vec3], core_normals: &[Vec3]) {
        for i in 0..self.num_surface_verts {
            if let Some(&t) = self.vert_tris[i].first() {
                self.host_tri[i] = t;
            }
            if i < core_x.len() {
                self.anchor_pos[i] = core_x[i];
            }
            if i < core_normals.len() {
                self.anchor_normal[i] = core_normals[i];
            }
        }
        self.slide_distances.fill(0.0);
    }

    /// Tangential spring stiffness factor given user `fascia_slip` in `[0.0, 1.0]`.
    /// Smooth log-linear compliance: `slip=0` -> near-bonded (`200_000`), `slip=0.5` -> `20_000`, `slip=1.0` -> `2_000`.
    #[inline]
    pub fn tangent_stiffness(mass: f32, attachment: f32, fascia_slip: f32) -> f32 {
        let slip = fascia_slip.clamp(0.0, 1.0);
        let factor = 200_000.0 * 10.0f32.powf(-2.0 * slip);
        factor * mass.max(1e-4) * attachment
    }

    /// Bounded local mesh walk on the skinned inner core starting from `start_tri`.
    /// Returns `(best_tri, closest_point, interpolated_unit_normal)`.
    #[inline]
    pub fn closest_point_local_walk(
        &self,
        p: Vec3,
        start_tri: u32,
        core_x: &[Vec3],
        core_normals: &[Vec3],
        max_hops: usize,
    ) -> (u32, Vec3, Vec3) {
        if start_tri == u32::MAX || (start_tri as usize) >= self.inner_tris.len() {
            return (start_tri, p, Vec3::Y);
        }

        let eval_tri = |ti: u32| -> (Vec3, [f32; 3], f32) {
            let tri = self.inner_tris[ti as usize];
            closest_point_on_triangle(
                p,
                core_x[tri[0] as usize],
                core_x[tri[1] as usize],
                core_x[tri[2] as usize],
            )
        };

        let mut best_tri = start_tri;
        let (mut best_q, mut best_bary, mut best_d2) = eval_tri(best_tri);

        for _ in 0..max_hops {
            let cur_tri = best_tri;
            let mut improved = false;

            // 1. Check the 3 edge-adjacent triangles
            for &nb in &self.inner_tri_adj[cur_tri as usize] {
                if nb == u32::MAX {
                    continue;
                }
                let (q, bary, d2) = eval_tri(nb);
                if d2 + 1e-12 < best_d2 {
                    best_tri = nb;
                    best_q = q;
                    best_bary = bary;
                    best_d2 = d2;
                    improved = true;
                }
            }

            // 2. If closest point landed on a triangle vertex, also check that vertex's 1-ring
            // so the walk can cross corners smoothly.
            if !improved {
                let tri = self.inner_tris[cur_tri as usize];
                let corner_v = if best_bary[0] > 0.999 {
                    Some(tri[0] as usize)
                } else if best_bary[1] > 0.999 {
                    Some(tri[1] as usize)
                } else if best_bary[2] > 0.999 {
                    Some(tri[2] as usize)
                } else {
                    None
                };

                if let Some(cv) = corner_v {
                    if cv < self.vert_tris.len() {
                        for &nb in &self.vert_tris[cv] {
                            if nb == cur_tri {
                                continue;
                            }
                            let (q, bary, d2) = eval_tri(nb);
                            if d2 + 1e-12 < best_d2 {
                                best_tri = nb;
                                best_q = q;
                                best_bary = bary;
                                best_d2 = d2;
                                improved = true;
                            }
                        }
                    }
                }
            }

            if !improved {
                break;
            }
        }

        let tri = self.inner_tris[best_tri as usize];
        let n_interp = core_normals[tri[0] as usize] * best_bary[0]
            + core_normals[tri[1] as usize] * best_bary[1]
            + core_normals[tri[2] as usize] * best_bary[2];
        let normal = if n_interp.length_squared() > 1e-8 {
            n_interp.normalize()
        } else {
            let a = core_x[tri[0] as usize];
            let b = core_x[tri[1] as usize];
            let c = core_x[tri[2] as usize];
            (b - a).cross(c - a).normalize_or_zero()
        };

        (best_tri, best_q, normal)
    }

    /// Refresh `(host_tri, anchor_pos, anchor_normal)` for all inner vertices against the
    /// current substep's skinned kinematic core (does NOT modify `x`).
    pub fn sync_to_core(&mut self, x: &[Vec3], core_x: &[Vec3], core_normals: &[Vec3]) {
        // First copy core positions/normals for non-sliding inner vertices
        for i in 0..self.num_surface_verts {
            if !self.is_sliding[i] {
                self.anchor_pos[i] = core_x[i];
                self.anchor_normal[i] = core_normals[i];
            }
        }

        // Parallel local mesh walk for all sliding vertices
        let updates: Vec<(usize, u32, Vec3, Vec3)> = self
            .sliding_verts
            .par_iter()
            .map(|&v| {
                let (tri, q, n) =
                    self.closest_point_local_walk(x[v], self.host_tri[v], core_x, core_normals, 4);
                (v, tri, q, n)
            })
            .collect();

        for (v, tri, q, n) in updates {
            self.host_tri[v] = tri;
            self.anchor_pos[v] = q;
            self.anchor_normal[v] = n;
        }
    }

    /// Strictly project all sliding inner vertices onto the skinned `base-g8` surface
    /// via local mesh walk, updating `x[v]`, `host_tri[v]`, `anchor_pos[v]`, and `anchor_normal[v]`.
    pub fn project_onto_core(&mut self, x: &mut [Vec3], core_x: &[Vec3], core_normals: &[Vec3]) {
        let updates: Vec<(usize, u32, Vec3, Vec3)> = self
            .sliding_verts
            .par_iter()
            .map(|&v| {
                let (tri, q, n) =
                    self.closest_point_local_walk(x[v], self.host_tri[v], core_x, core_normals, 4);
                (v, tri, q, n)
            })
            .collect();

        for (v, tri, q, n) in updates {
            self.host_tri[v] = tri;
            self.anchor_pos[v] = q;
            self.anchor_normal[v] = n;
            x[v] = q;
        }
    }

    /// Gradient and 3x3 SPD Hessian block for a single sliding inner fascia vertex `v`.
    /// Combines:
    /// 1. Inertia `(m / dt^2) * (x[v] - x_tilde[v])`
    /// 2. Incident volumetric FEM tetrahedra
    /// 3. Normal surface contact penalty onto `(anchor_pos[v], anchor_normal[v])`
    /// 4. Tangential fascial attachment tether toward `core_x[v]` + nonlinear max-slide wall
    #[allow(clippy::too_many_arguments)]
    pub fn vertex_grad_hess(
        &self,
        mesh: &FemMesh,
        v: usize,
        x: &[Vec3],
        x_tilde: &[Vec3],
        core_x: &[Vec3],
        prev_tets: Option<&[TetPrevState]>,
        dt: f32,
        stiffness_scale: f32,
        damping_scale: f32,
        fascia_slip: f32,
    ) -> (Vec3, Mat3) {
        let inv_h2 = 1.0 / (dt * dt);
        let m = mesh.masses[v];
        let m_inv_h2 = m * inv_h2;

        let mut g = (x[v] - x_tilde[v]) * m_inv_h2;
        let mut h = Mat3::from_diagonal(Vec3::splat(m_inv_h2));

        // Volumetric FEM tets pulling on this inner fascia vertex
        for &(tet_idx, local_idx) in &mesh.vert_tets[v] {
            let tet = &mesh.tets[tet_idx];
            let prev = prev_tets.map(|s| &s[tet_idx]);
            let (gt, ht) = tet_vertex_grad_hess(
                x,
                tet,
                local_idx as usize,
                prev,
                stiffness_scale,
                damping_scale,
                dt,
            );
            g += gt;
            h += ht;
        }

        // Surface normal contact penalty + tangential fascial tether
        let q = self.anchor_pos[v];
        let n = self.anchor_normal[v];
        let nn = outer_product(n, n);
        let pt = Mat3::IDENTITY - nn;

        // 1. Normal contact penalty: 0.5 * k_n * ((x - q) . n)^2
        let k_n = NORMAL_STIFFNESS_FACTOR * m.max(1e-4);
        let dn = (x[v] - q).dot(n);
        g += n * (k_n * dn);
        h += nn * k_n;

        // 2. Tangential fascial attachment tether toward anatomical rest point core_x[v]
        let diff = x[v] - core_x[v];
        let dt_vec = diff - n * diff.dot(n);
        let k_t = Self::tangent_stiffness(m, self.attachment[v], fascia_slip);
        g += dt_vec * k_t;
        h += pt * k_t;

        // 3. Nonlinear physiological max-slide collagen lock
        let slide_len = dt_vec.length();
        let max_r = self.max_slide[v];
        if slide_len > max_r && slide_len > 1e-8 {
            let dir = dt_vec / slide_len;
            let excess = slide_len - max_r;
            let k_wall = SLIDE_WALL_FACTOR * m.max(1e-4);
            g += dir * (k_wall * excess);
            let dd = outer_product(dir, dir);
            let transverse = (1.0 - max_r / slide_len).max(0.0);
            h += dd * k_wall + (pt - dd) * (k_wall * transverse);
        }

        (g, h)
    }

    /// Exact fascia contact + tangential tether energy for all sliding inner vertices
    /// (for FD verification and incremental potential tracking).
    pub fn energy(&self, mesh: &FemMesh, x: &[Vec3], core_x: &[Vec3], fascia_slip: f32) -> f64 {
        self.sliding_verts
            .par_iter()
            .map(|&v| {
                let m = mesh.masses[v].max(1e-4) as f64;
                let q = self.anchor_pos[v];
                let n = self.anchor_normal[v];

                let dn = (x[v] - q).dot(n) as f64;
                let e_n = 0.5 * (NORMAL_STIFFNESS_FACTOR as f64) * m * dn * dn;

                let diff = x[v] - core_x[v];
                let dt_vec = diff - n * diff.dot(n);
                let k_t = Self::tangent_stiffness(mesh.masses[v], self.attachment[v], fascia_slip)
                    as f64;
                let e_t = 0.5 * k_t * (dt_vec.length_squared() as f64);

                let slide_len = dt_vec.length();
                let max_r = self.max_slide[v];
                let e_w = if slide_len > max_r {
                    let excess = (slide_len - max_r) as f64;
                    0.5 * (SLIDE_WALL_FACTOR as f64) * m * excess * excess
                } else {
                    0.0
                };

                e_n + e_t + e_w
            })
            .sum()
    }

    /// Update `slide_distances` for visualization and return maximum slide distance (meters).
    pub fn update_slide_distances(&mut self, x: &[Vec3], core_x: &[Vec3]) -> f32 {
        self.slide_distances.fill(0.0);
        let mut max_slide = 0.0f32;
        let num_surf = self.num_surface_verts;
        for &v in &self.sliding_verts {
            let d = (x[v] - core_x[v]).length();
            self.slide_distances[v] = d;
            if v + num_surf < self.slide_distances.len() {
                self.slide_distances[v + num_surf] = d;
            }
            if d > max_slide {
                max_slide = d;
            }
        }
        max_slide
    }
}
