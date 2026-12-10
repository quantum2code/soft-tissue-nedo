use glam::{Mat3, Vec3};
use rayon::prelude::*;
use soft_core::{BakedSoftBody, MaterialParams};

/// Precomputed rest-pose geometry and material data for a single tetrahedron.
#[derive(Debug, Clone)]
pub struct TetRestData {
    pub verts: [usize; 4],
    pub dm_inv: Mat3,
    /// Shape function gradient vectors `b[a]` such that `F = sum_{a=0..4} x[verts[a]] * b[a]^T`.
    pub b: [Vec3; 4],
    pub rest_volume: f32,
    pub material: MaterialParams,
}

/// Snapshot of a tetrahedron's deformation state at the beginning of a substep,
/// used for consistent stiffness-proportional Rayleigh damping.
#[derive(Debug, Clone, Copy)]
pub struct TetPrevState {
    pub f_prev: Mat3,
    pub j_prev: f32,
}

/// Precomputed volumetric FEM mesh representation.
#[derive(Debug, Clone)]
pub struct FemMesh {
    pub num_verts: usize,
    pub num_surface_verts: usize,
    pub is_pinned: Vec<bool>,
    /// Global indices of all unpinned vertices.
    pub unpinned_verts: Vec<usize>,
    /// Maps global vertex index -> index in `unpinned_verts`, or `None` if pinned.
    pub vert_to_unpinned: Vec<Option<usize>>,
    pub tets: Vec<TetRestData>,
    /// Per-vertex incident tetrahedra: `(tet_idx, local_vertex_index 0..4)`.
    pub vert_tets: Vec<Vec<(usize, u8)>>,
    /// Lumped vertex masses `m_i = sum_{e ni i} 0.25 * rho_e * V_e`.
    pub masses: Vec<f32>,
    pub inv_masses: Vec<f32>,
}

impl FemMesh {
    pub fn from_baked(model: &BakedSoftBody) -> Self {
        let num_verts = model.num_verts();
        let num_surface_verts = model.num_surface_verts;
        let is_pinned = model.is_pinned.clone();

        let mut unpinned_verts = Vec::new();
        let mut vert_to_unpinned = vec![None; num_verts];
        for (v, &pinned) in is_pinned.iter().enumerate() {
            if !pinned {
                vert_to_unpinned[v] = Some(unpinned_verts.len());
                unpinned_verts.push(v);
            }
        }

        let mut tets = Vec::with_capacity(model.tets.len());
        let mut vert_tets = vec![Vec::new(); num_verts];
        let mut masses = vec![0.0f32; num_verts];

        for (i, tet_u32) in model.tets.iter().enumerate() {
            let mut verts = [
                tet_u32[0] as usize,
                tet_u32[1] as usize,
                tet_u32[2] as usize,
                tet_u32[3] as usize,
            ];
            let p0 = Vec3::from_array(model.rest_positions[verts[0]]);
            let p1 = Vec3::from_array(model.rest_positions[verts[1]]);
            let p2 = Vec3::from_array(model.rest_positions[verts[2]]);
            let p3 = Vec3::from_array(model.rest_positions[verts[3]]);

            let mut dm = Mat3::from_cols(p1 - p0, p2 - p0, p3 - p0);
            let mut det = dm.determinant();
            if det.abs() < 1e-12 {
                // Skip degenerate zero-volume tetrahedra
                continue;
            }
            if det < 0.0 {
                // Flip orientation so rest volume is strictly positive
                verts.swap(2, 3);
                dm = Mat3::from_cols(
                    Vec3::from_array(model.rest_positions[verts[1]]) - p0,
                    Vec3::from_array(model.rest_positions[verts[2]]) - p0,
                    Vec3::from_array(model.rest_positions[verts[3]]) - p0,
                );
                det = dm.determinant();
            }

            let rest_volume = det / 6.0;
            let dm_inv = dm.inverse();
            let dm_inv_t = dm_inv.transpose();
            let b1 = dm_inv_t.x_axis;
            let b2 = dm_inv_t.y_axis;
            let b3 = dm_inv_t.z_axis;
            let b0 = -(b1 + b2 + b3);

            let region = model
                .tet_regions
                .get(i)
                .copied()
                .unwrap_or(soft_core::AnatomicalRegion::Other);
            let material = region.default_material();

            let tet_idx = tets.len();
            let lump_m = 0.25 * material.density * rest_volume;
            for (local_idx, &v) in verts.iter().enumerate() {
                vert_tets[v].push((tet_idx, local_idx as u8));
                masses[v] += lump_m;
            }

            tets.push(TetRestData {
                verts,
                dm_inv,
                b: [b0, b1, b2, b3],
                rest_volume,
                material,
            });
        }

        // Guard against isolated vertices with zero mass
        let mut inv_masses = vec![0.0f32; num_verts];
        for v in 0..num_verts {
            if masses[v] < 1e-5 {
                masses[v] = 1e-5;
            }
            inv_masses[v] = if is_pinned[v] { 0.0 } else { 1.0 / masses[v] };
        }

        Self {
            num_verts,
            num_surface_verts,
            is_pinned,
            unpinned_verts,
            vert_to_unpinned,
            tets,
            vert_tets,
            masses,
            inv_masses,
        }
    }

    /// Snapshot deformation gradients and Jacobians at the start of a substep.
    pub fn snapshot_prev_state(&self, x: &[Vec3]) -> Vec<TetPrevState> {
        self.tets
            .par_iter()
            .map(|tet| {
                let f_prev = deformation_gradient(x, tet);
                let j_prev = f_prev.determinant();
                TetPrevState { f_prev, j_prev }
            })
            .collect()
    }
}

/// Outer product `a * b^T`.
#[inline]
pub fn outer_product(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Cofactor matrix `cof(F) = d(det F) / dF = [f1 x f2, f2 x f0, f0 x f1]`.
#[inline]
pub fn cofactor(f: Mat3) -> Mat3 {
    let f0 = f.x_axis;
    let f1 = f.y_axis;
    let f2 = f.z_axis;
    Mat3::from_cols(f1.cross(f2), f2.cross(f0), f0.cross(f1))
}

/// Deformation gradient `F = Ds * Dm_inv`.
#[inline]
pub fn deformation_gradient(x: &[Vec3], tet: &TetRestData) -> Mat3 {
    let x0 = x[tet.verts[0]];
    let ds = Mat3::from_cols(
        x[tet.verts[1]] - x0,
        x[tet.verts[2]] - x0,
        x[tet.verts[3]] - x0,
    );
    ds * tet.dm_inv
}

/// Inversion-safe Stable Neo-Hookean energy density (Smith et al. 2018):
/// `Psi(F) = 0.5 * mu * (I_C - 3) + 0.5 * lambda * (J - alpha)^2 - 0.5 * mu^2 / lambda`
/// where `alpha = 1 + mu / lambda`.
///
/// Algebraically equivalent to `0.5 * mu * (I_C - 3) - mu * (J - 1) + 0.5 * lambda * (J - 1)^2`:
/// - Zero energy and zero stress at `F = I`.
/// - Smooth and well-behaved for inverted elements (`J <= 0`).
///
/// Returns `(psi, i_c, j)`.
#[inline]
pub fn stable_neohookean_energy_density(f: Mat3, mu: f32, lambda: f32) -> (f32, f32, f32) {
    let i_c = f.x_axis.length_squared() + f.y_axis.length_squared() + f.z_axis.length_squared();
    let j = f.determinant();
    let j1 = j - 1.0;
    let psi = 0.5 * mu * (i_c - 3.0) - mu * j1 + 0.5 * lambda * j1 * j1;
    (psi, i_c, j)
}

/// First Piola-Kirchhoff stress tensor `P(F) = dPsi/dF` for Stable Neo-Hookean elasticity.
/// Returns `(P, cof(F), J)`.
#[inline]
pub fn stable_neohookean_pk1(f: Mat3, mu: f32, lambda: f32) -> (Mat3, Mat3, f32) {
    let c = cofactor(f);
    let j = f.determinant();
    let alpha = 1.0 + mu / lambda;
    let p = f * mu + c * (lambda * (j - alpha));
    (p, c, j)
}

/// Elastic + Rayleigh damping energy for a single tetrahedron.
#[inline]
pub fn tet_energy(
    x: &[Vec3],
    tet: &TetRestData,
    prev: Option<&TetPrevState>,
    stiffness_scale: f32,
    damping_scale: f32,
    dt: f32,
) -> f32 {
    let f = deformation_gradient(x, tet);
    let (mu, lambda) = tet.material.lame(stiffness_scale);
    let (psi, _ic, j) = stable_neohookean_energy_density(f, mu, lambda);
    let mut energy = tet.rest_volume * psi;

    if let Some(p) = prev {
        if damping_scale > 0.0 && dt > 0.0 {
            let gamma = (tet.material.rayleigh_damping * damping_scale) / dt;
            let df = f - p.f_prev;
            let df_norm2 = df.x_axis.length_squared()
                + df.y_axis.length_squared()
                + df.z_axis.length_squared();
            let dj = j - p.j_prev;
            energy += 0.5 * gamma * tet.rest_volume * (mu * df_norm2 + lambda * dj * dj);
        }
    }
    energy
}

/// Exact nodal gradient `g_a` and exact 3x3 diagonal block Hessian `H_aa` for local vertex
/// `local_idx` (`0..4`) of a tetrahedron, including elastic and Rayleigh damping terms.
///
/// Note: Because `J = det(F)` is affine in any single vertex `x_a`, `d^2 J / dx_a^2 == 0`
/// identically. Therefore `H_aa = V_e * (mu * ||b_a||^2 * I + lambda * c_a * c_a^T)` is both
/// exact and guaranteed symmetric positive definite even when `J <= 0`.
#[inline]
pub fn tet_vertex_grad_hess(
    x: &[Vec3],
    tet: &TetRestData,
    local_idx: usize,
    prev: Option<&TetPrevState>,
    stiffness_scale: f32,
    damping_scale: f32,
    dt: f32,
) -> (Vec3, Mat3) {
    let f = deformation_gradient(x, tet);
    let (mu, lambda) = tet.material.lame(stiffness_scale);
    let (p, c, j) = stable_neohookean_pk1(f, mu, lambda);

    let b_a = tet.b[local_idx];
    let c_a = c * b_a;
    let ve = tet.rest_volume;

    let mut g = (p * b_a) * ve;
    let mut h_el = Mat3::from_diagonal(Vec3::splat(ve * mu * b_a.length_squared()))
        + outer_product(c_a, c_a) * (ve * lambda);

    if let Some(prev_state) = prev {
        if damping_scale > 0.0 && dt > 0.0 {
            let gamma = (tet.material.rayleigh_damping * damping_scale) / dt;
            let df = f - prev_state.f_prev;
            let dj = j - prev_state.j_prev;
            let g_damp = (((df * b_a) * mu) + c_a * (lambda * dj)) * (ve * gamma);
            g += g_damp;
            h_el = h_el * (1.0 + gamma);
        }
    }

    (g, h_el)
}

/// Local vertex incremental potential gradient and 3x3 diagonal Hessian (inertial + all incident tets).
#[inline]
pub fn vertex_grad_hess(
    mesh: &FemMesh,
    v: usize,
    x: &[Vec3],
    x_tilde: &[Vec3],
    prev_tets: Option<&[TetPrevState]>,
    dt: f32,
    stiffness_scale: f32,
    damping_scale: f32,
) -> (Vec3, Mat3) {
    let inv_h2 = 1.0 / (dt * dt);
    let m_h2 = mesh.masses[v] * inv_h2;
    let mut g = (x[v] - x_tilde[v]) * m_h2;
    let mut h = Mat3::from_diagonal(Vec3::splat(m_h2));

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

    (g, h)
}

/// Evaluate total incremental potential `E(x) = E_inertia(x) + E_elastic(x) + E_damping(x)`.
pub fn incremental_potential(
    mesh: &FemMesh,
    x: &[Vec3],
    x_tilde: &[Vec3],
    prev_tets: Option<&[TetPrevState]>,
    dt: f32,
    stiffness_scale: f32,
    damping_scale: f32,
) -> f32 {
    let inv_h2 = 1.0 / (dt * dt);
    let e_inertia: f64 = mesh
        .unpinned_verts
        .par_iter()
        .map(|&v| {
            let d = x[v] - x_tilde[v];
            0.5 * (mesh.masses[v] as f64) * (inv_h2 as f64) * (d.length_squared() as f64)
        })
        .sum();

    let e_tets: f64 = mesh
        .tets
        .par_iter()
        .enumerate()
        .map(|(i, tet)| {
            let prev = prev_tets.map(|s| &s[i]);
            tet_energy(x, tet, prev, stiffness_scale, damping_scale, dt) as f64
        })
        .sum();

    (e_inertia + e_tets) as f32
}

/// Compute gradient and 3x3 diagonal block Hessian for every unpinned vertex in parallel.
/// Returned vectors are indexed by `0..mesh.unpinned_verts.len()`.
pub fn unpinned_grad_and_diag_hess(
    mesh: &FemMesh,
    x: &[Vec3],
    x_tilde: &[Vec3],
    prev_tets: Option<&[TetPrevState]>,
    dt: f32,
    stiffness_scale: f32,
    damping_scale: f32,
) -> (Vec<Vec3>, Vec<Mat3>) {
    let results: Vec<(Vec3, Mat3)> = mesh
        .unpinned_verts
        .par_iter()
        .map(|&v| {
            vertex_grad_hess(
                mesh,
                v,
                x,
                x_tilde,
                prev_tets,
                dt,
                stiffness_scale,
                damping_scale,
            )
        })
        .collect();

    let mut grads = Vec::with_capacity(results.len());
    let mut hessians = Vec::with_capacity(results.len());
    for (g, h) in results {
        grads.push(g);
        hessians.push(h);
    }
    (grads, hessians)
}

/// Solve a 3x3 symmetric positive definite linear system `H * dx = rhs`
/// with tiny Tikhonov regularization for numerical safety.
#[inline]
pub fn solve_spd_3x3(h: Mat3, rhs: Vec3) -> Vec3 {
    let trace = h.x_axis.x + h.y_axis.y + h.z_axis.z;
    let reg = (1e-6 * trace.abs()).max(1e-8);
    let h_reg = h + Mat3::from_diagonal(Vec3::splat(reg));
    let det = h_reg.determinant();
    if det.abs() > 1e-18 && det.is_finite() {
        let dx = h_reg.inverse() * rhs;
        if dx.is_finite() {
            return dx;
        }
    }
    // Fallback to diagonal preconditioner if severely ill-conditioned
    Vec3::new(
        rhs.x / (h_reg.x_axis.x.abs().max(1e-6)),
        rhs.y / (h_reg.y_axis.y.abs().max(1e-6)),
        rhs.z / (h_reg.z_axis.z.abs().max(1e-6)),
    )
}

/// Enforce inner-core non-penetration and floor collision constraints on all unpinned outer vertices:
/// - `(x[o] - x[i]).dot(n_skinned[i]) >= core_penetration_eps`
/// - `x[o].y >= floor_y`
pub fn enforce_penetration_constraints(
    x: &mut [Vec3],
    num_surface_verts: usize,
    is_pinned: &[bool],
    inner_skinned_normals: &[Vec3],
    core_penetration_eps: f32,
    floor_y: f32,
) {
    if num_surface_verts == 0 || x.len() < 2 * num_surface_verts {
        // Fallback: still enforce floor clamp on any unpinned vertices
        for (v, pos) in x.iter_mut().enumerate() {
            if !is_pinned[v] && pos.y < floor_y {
                pos.y = floor_y;
            }
        }
        return;
    }

    let (inner, outer) = x.split_at_mut(num_surface_verts);
    let outer_pinned = &is_pinned[num_surface_verts..2 * num_surface_verts];

    outer
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, xo)| {
            if outer_pinned[i] {
                return;
            }
            let xi = inner[i];
            let n = inner_skinned_normals[i];
            let signed_dist = (*xo - xi).dot(n);
            if signed_dist < core_penetration_eps {
                *xo += n * (core_penetration_eps - signed_dist);
            }
            if xo.y < floor_y {
                xo.y = floor_y;
            }
        });
}

/// Compute per-vertex Green-Lagrange strain magnitude and count inverted tetrahedra (`J <= 0`).
/// Returns `(max_strain, inverted_tets)`.
pub fn compute_strains_and_inversions(
    mesh: &FemMesh,
    x: &[Vec3],
    out_vertex_strains: &mut [f32],
) -> (f32, usize) {
    out_vertex_strains.fill(0.0);
    if mesh.tets.is_empty() {
        return (0.0, 0);
    }

    let tet_stats: Vec<(f32, bool)> = mesh
        .tets
        .par_iter()
        .map(|tet| {
            let f = deformation_gradient(x, tet);
            let j = f.determinant();
            // Rotation-invariant Green-Lagrange strain: E = 0.5 * (F^T F - I)
            let ftf = f.transpose() * f;
            let e = ftf - Mat3::IDENTITY;
            let frob2 = e.x_axis.length_squared()
                + e.y_axis.length_squared()
                + e.z_axis.length_squared();
            let strain = 0.5 * frob2.sqrt();
            (strain, j <= 0.0)
        })
        .collect();

    let mut counts = vec![0u32; mesh.num_verts];
    let mut inverted = 0usize;
    let mut max_strain = 0.0f32;

    for (tet_idx, &(strain, is_inv)) in tet_stats.iter().enumerate() {
        if is_inv {
            inverted += 1;
        }
        if strain > max_strain {
            max_strain = strain;
        }
        for &v in &mesh.tets[tet_idx].verts {
            out_vertex_strains[v] += strain;
            counts[v] += 1;
        }
    }

    for v in 0..mesh.num_verts {
        if counts[v] > 0 {
            out_vertex_strains[v] /= counts[v] as f32;
        }
    }

    (max_strain, inverted)
}
