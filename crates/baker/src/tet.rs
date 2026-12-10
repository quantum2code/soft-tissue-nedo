use crate::obj::SubD0Mesh;
use glam::Vec3;
use soft_core::AnatomicalRegion;

pub struct TetShellResult {
    /// Length = 2 * num_surface_verts: [0..N) inner, [N..2N) outer (with min 3mm offset on tet verts)
    pub rest_positions: Vec<[f32; 3]>,
    /// Length = 2 * num_surface_verts: inner all true, outer from SubD0Mesh::outer_is_pinned
    pub is_pinned: Vec<bool>,
    /// Full exterior outer skin triangles (indices in [N..2N))
    pub outer_triangles: Vec<[u32; 3]>,
    /// Full exterior inner core triangles (indices in [0..N))
    pub inner_triangles: Vec<[u32; 3]>,
    /// Positively oriented volumetric tetrahedra (indices in [0..2N))
    pub tets: Vec<[u32; 4]>,
    /// Anatomical region per tetrahedron
    pub tet_regions: Vec<AnatomicalRegion>,
    pub min_tet_volume: f32,
    pub max_tet_volume: f32,
    pub skipped_degenerate_tets: usize,
    pub pushed_outer_verts: usize,
}

#[inline]
fn signed_tet_volume(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> f32 {
    (p1 - p0).cross(p2 - p0).dot(p3 - p0) / 6.0
}

/// Split a triangular prism with inner triangle `(b0, b1, b2)` and outer triangle `(t0, t1, t2)`
/// (where `t_k = b_k + N`) into 3 conformal tetrahedra using Dompierre et al. (1999)
/// globally consistent vertex-index diagonalization.
///
/// Every shared quad face `(b_u, b_v, t_v, t_u)` is diagonalized by connecting
/// `min(b_u, b_v)` on the inner layer to `max(b_u, b_v) + N` on the outer layer,
/// guaranteeing zero T-junctions across adjacent prisms.
fn split_prism_dompierre(tri: [u32; 3], n_offset: u32) -> [[u32; 4]; 3] {
    // Cyclically permute tri so that b0 is the smallest vertex index (preserves orientation).
    let [mut b0, mut b1, mut b2] = tri;
    if b1 < b0 && b1 < b2 {
        let tmp = b0;
        b0 = b1;
        b1 = b2;
        b2 = tmp;
    } else if b2 < b0 && b2 < b1 {
        let tmp = b2;
        b2 = b1;
        b1 = b0;
        b0 = tmp;
    }

    let t0 = b0 + n_offset;
    let t1 = b1 + n_offset;
    let t2 = b2 + n_offset;

    if b1 < b2 {
        // Diagonals: (b0, t1), (b0, t2), (b1, t2)
        [
            [b0, b1, b2, t2],
            [b0, b1, t2, t1],
            [b0, t1, t2, t0],
        ]
    } else {
        // Diagonals: (b0, t1), (b0, t2), (b2, t1)
        [
            [b0, b1, b2, t1],
            [b0, t1, b2, t2],
            [b0, t1, t2, t0],
        ]
    }
}

pub fn build_tet_shell(mesh: &SubD0Mesh) -> TetShellResult {
    let n = mesh.num_surface_verts;
    let n_u32 = n as u32;

    let mut inner_triangles = Vec::with_capacity(mesh.quads.len() * 2);
    let mut outer_triangles = Vec::with_capacity(mesh.quads.len() * 2);
    let mut dynamic_tris: Vec<([u32; 3], AnatomicalRegion)> = Vec::new();
    let mut participates_in_tet = vec![false; n];

    for q in &mesh.quads {
        if q.is_internal_mouth {
            continue;
        }
        let [a, b, c, d] = q.verts;
        let tris = [[a, b, c], [a, c, d]];
        for tri in tris {
            inner_triangles.push(tri);
            outer_triangles.push([tri[0] + n_u32, tri[1] + n_u32, tri[2] + n_u32]);

            let has_unpinned = !mesh.outer_is_pinned[tri[0] as usize]
                || !mesh.outer_is_pinned[tri[1] as usize]
                || !mesh.outer_is_pinned[tri[2] as usize];
            if has_unpinned {
                dynamic_tris.push((tri, q.region));
                participates_in_tet[tri[0] as usize] = true;
                participates_in_tet[tri[1] as usize] = true;
                participates_in_tet[tri[2] as usize] = true;
            }
        }
    }

    // Build combined rest_positions [0..N) inner, [N..2N) outer.
    // Push outer vertices that participate in any tet outward by at least 3mm along inner_rest_normals
    // whenever `(outer - inner) . normal < 0.003` m so every tet has strictly positive rest volume.
    const MIN_TET_THICKNESS: f32 = 0.003;
    let mut positions_vec3 = Vec::with_capacity(2 * n);
    positions_vec3.extend_from_slice(&mesh.inner_positions);

    let mut pushed_outer_verts = 0usize;
    for i in 0..n {
        let p_in = mesh.inner_positions[i];
        let mut p_out = mesh.outer_positions_raw[i];
        if participates_in_tet[i] {
            let normal = mesh.inner_rest_normals[i];
            let delta = p_out - p_in;
            let proj = delta.dot(normal);
            if proj < MIN_TET_THICKNESS {
                p_out += normal * (MIN_TET_THICKNESS - proj);
                pushed_outer_verts += 1;
            }
        }
        positions_vec3.push(p_out);
    }

    let mut tets = Vec::with_capacity(dynamic_tris.len() * 3);
    let mut tet_regions = Vec::with_capacity(dynamic_tris.len() * 3);
    let mut min_vol = f32::INFINITY;
    let mut max_vol = 0.0f32;
    let mut skipped = 0usize;

    for (tri, region) in dynamic_tris {
        let prism_tets = split_prism_dompierre(tri, n_u32);
        for mut tet in prism_tets {
            let p0 = positions_vec3[tet[0] as usize];
            let p1 = positions_vec3[tet[1] as usize];
            let p2 = positions_vec3[tet[2] as usize];
            let p3 = positions_vec3[tet[3] as usize];

            let mut vol = signed_tet_volume(p0, p1, p2, p3);
            if vol < 0.0 {
                tet.swap(2, 3);
                vol = -vol;
            }
            if !vol.is_finite() || vol <= 1e-11 {
                skipped += 1;
                continue;
            }
            min_vol = min_vol.min(vol);
            max_vol = max_vol.max(vol);
            tets.push(tet);
            tet_regions.push(region);
        }
    }

    if tets.is_empty() {
        min_vol = 0.0;
    }

    let rest_positions: Vec<[f32; 3]> = positions_vec3.iter().map(|p| p.to_array()).collect();
    let mut is_pinned = Vec::with_capacity(2 * n);
    is_pinned.resize(n, true); // all inner vertices are kinematically driven (pinned)
    is_pinned.extend_from_slice(&mesh.outer_is_pinned);

    log::info!(
        "Built tetrahedral shell: {} tets (skipped {} degenerate), {} exterior tris/layer, {} pushed outer verts, vol=[{:.3e}, {:.3e}] m^3",
        tets.len(),
        skipped,
        outer_triangles.len(),
        pushed_outer_verts,
        min_vol,
        max_vol
    );

    TetShellResult {
        rest_positions,
        is_pinned,
        outer_triangles,
        inner_triangles,
        tets,
        tet_regions,
        min_tet_volume: min_vol,
        max_tet_volume: max_vol,
        skipped_degenerate_tets: skipped,
        pushed_outer_verts,
    }
}
