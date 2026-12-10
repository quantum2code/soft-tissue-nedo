use glam::{Mat3, Mat4, Quat, Vec3};
use soft_core::{AnatomicalRegion, BakedSoftBody, Bone, SkinWeight};
use soft_sim::fem::{
    deformation_gradient, enforce_penetration_constraints, incremental_potential,
    stable_neohookean_energy_density, tet_energy, tet_vertex_grad_hess,
    unpinned_grad_and_diag_hess, FemMesh,
};
use soft_sim::nedo::{
    backward_train, build_features, forward_infer, forward_train, AdamOptimizer, NedoGraph,
    NedoWeights,
};
use soft_sim::vbd::VbdSolver;
use soft_sim::{SimConfig, SoftTissueSim, SolverKind};
use std::sync::Arc;

/// Build a small synthetic layered prism (inner core + outer skin) baked soft body.
/// Inner layer: 4 vertices on y = 0.2 (pinned).
/// Outer layer: 4 vertices on y = 0.25 (unpinned), connected by a layer of tetrahedra.
fn make_synthetic_soft_body() -> BakedSoftBody {
    let inner = [
        [0.0, 0.20, 0.0],
        [0.1, 0.20, 0.0],
        [0.1, 0.20, 0.1],
        [0.0, 0.20, 0.1],
    ];
    let outer = [
        [0.0, 0.25, 0.0],
        [0.1, 0.25, 0.0],
        [0.1, 0.25, 0.1],
        [0.0, 0.25, 0.1],
    ];

    let mut rest_positions = Vec::with_capacity(8);
    rest_positions.extend_from_slice(&inner);
    rest_positions.extend_from_slice(&outer);

    let is_pinned = vec![true, true, true, true, false, false, false, false];
    let surface_thickness = vec![0.05; 4];
    let surface_regions = vec![AnatomicalRegion::Abdomen; 4];
    let inner_rest_normals = vec![[0.0, 1.0, 0.0]; 4];

    let inner_triangles = vec![[0, 1, 2], [0, 2, 3]];
    let outer_triangles = vec![[4, 5, 6], [4, 6, 7]];

    // Split the cube into 5 positively oriented tetrahedra
    // Inner: 0=(0,0,0), 1=(1,0,0), 2=(1,0,1), 3=(0,0,1)
    // Outer: 4=(0,1,0), 5=(1,1,0), 6=(1,1,1), 7=(0,1,1)
    let tets = vec![
        [0, 1, 3, 4],
        [1, 2, 3, 6],
        [4, 5, 6, 1],
        [4, 6, 7, 3],
        [1, 3, 4, 6],
    ];
    let tet_regions = vec![AnatomicalRegion::Abdomen; tets.len()];

    let skin_weights = vec![
        SkinWeight {
            bones: [0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        8
    ];
    let bones = vec![Bone {
        name: "root".to_string(),
        parent: None,
        rest_local: Mat4::IDENTITY.to_cols_array(),
        inv_bind_world: Mat4::IDENTITY.to_cols_array(),
    }];

    BakedSoftBody {
        num_surface_verts: 4,
        rest_positions,
        is_pinned,
        surface_thickness,
        surface_regions,
        inner_rest_normals,
        outer_triangles,
        inner_triangles,
        tets,
        tet_regions,
        skin_weights,
        bones,
        animations: vec![],
    }
}

fn verify_tet_fd(
    mesh: &FemMesh,
    x: &[Vec3],
    prev: Option<&soft_sim::fem::TetPrevState>,
    damping_scale: f32,
    dt: f32,
    label: &str,
) {
    let tet = &mesh.tets[0];
    let eps = 1e-4f32;
    let stiffness = 1.0;

    for local_a in 0..4 {
        let va = tet.verts[local_a];
        let (g_analytic, h_analytic) =
            tet_vertex_grad_hess(x, tet, local_a, prev, stiffness, damping_scale, dt);

        // Verify symmetry of H_aa
        let h_asym = (h_analytic - h_analytic.transpose())
            .abs()
            .to_cols_array()
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(
            h_asym < 1e-4,
            "[{label}] Hessian not symmetric for vertex {local_a}: max asym = {h_asym}"
        );

        // Verify H_aa is strictly SPD (Sylvester's criterion on leading principal minors)
        let a00 = h_analytic.x_axis.x;
        let det2 = h_analytic.x_axis.x * h_analytic.y_axis.y
            - h_analytic.x_axis.y * h_analytic.y_axis.x;
        let det3 = h_analytic.determinant();
        assert!(
            a00 > 0.0 && det2 > 0.0 && det3 > 0.0,
            "[{label}] Hessian not SPD for vertex {local_a}: a00={a00}, det2={det2}, det3={det3}"
        );

        // Finite-difference check of gradient and Hessian
        let mut g_fd = Vec3::ZERO;
        let mut h_fd_cols = [Vec3::ZERO; 3];
        let dirs = [Vec3::X, Vec3::Y, Vec3::Z];

        for c in 0..3 {
            let mut xp = x.to_vec();
            let mut xm = x.to_vec();
            xp[va] += dirs[c] * eps;
            xm[va] -= dirs[c] * eps;

            let ep = tet_energy(&xp, tet, prev, stiffness, damping_scale, dt);
            let em = tet_energy(&xm, tet, prev, stiffness, damping_scale, dt);
            g_fd[c] = (ep - em) / (2.0 * eps);

            let (gp, _) =
                tet_vertex_grad_hess(&xp, tet, local_a, prev, stiffness, damping_scale, dt);
            let (gm, _) =
                tet_vertex_grad_hess(&xm, tet, local_a, prev, stiffness, damping_scale, dt);
            h_fd_cols[c] = (gp - gm) / (2.0 * eps);
        }

        let g_err = (g_analytic - g_fd).length();
        let g_scale = g_analytic.length().max(g_fd.length()).max(1.0);
        assert!(
            g_err / g_scale < 2e-2,
            "[{label}] Gradient FD mismatch for local vertex {local_a}: analytic={g_analytic:?}, fd={g_fd:?}, rel={}",
            g_err / g_scale
        );

        let h_fd = Mat3::from_cols(h_fd_cols[0], h_fd_cols[1], h_fd_cols[2]);
        let h_diff = (h_analytic - h_fd)
            .abs()
            .to_cols_array()
            .into_iter()
            .fold(0.0f32, f32::max);
        let h_scale = h_analytic
            .abs()
            .to_cols_array()
            .into_iter()
            .fold(1.0f32, f32::max);
        assert!(
            h_diff / h_scale < 2e-2,
            "[{label}] Hessian FD mismatch for local vertex {local_a}: max_rel={}",
            h_diff / h_scale
        );
    }
}

#[test]
fn test_stable_neohookean_grad_and_hessian_fd() {
    let model = make_synthetic_soft_body();
    let mesh = FemMesh::from_baked(&model);
    let rest_x: Vec<Vec3> = model
        .rest_positions
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();

    // 1. Undeformed rest pose: zero energy, zero stress/gradient
    let tet = &mesh.tets[0];
    let f_rest = deformation_gradient(&rest_x, tet);
    let (mu, lambda) = tet.material.lame(1.0);
    let (psi_id, _, j_id) = stable_neohookean_energy_density(Mat3::IDENTITY, mu, lambda);
    assert_eq!(psi_id, 0.0);
    assert_eq!(j_id, 1.0);
    let (psi_rest, _, j_rest) = stable_neohookean_energy_density(f_rest, mu, lambda);
    assert!(
        psi_rest.abs() / mu < 1e-5,
        "Rest energy density should be ~0 relative to mu, got psi={psi_rest}, mu={mu}"
    );
    assert!((j_rest - 1.0).abs() < 1e-5, "Rest J should be 1, got {j_rest}");
    for a in 0..4 {
        let (g, _) = tet_vertex_grad_hess(&rest_x, tet, a, None, 1.0, 0.0, 0.01);
        assert!(g.length() < 1e-3, "Rest gradient should be ~0, got {g:?}");
    }
    verify_tet_fd(&mesh, &rest_x, None, 0.0, 0.01, "undeformed");

    // 2. Stretched & rotated tet (elastic only and with Rayleigh damping)
    let rot = Mat3::from_quat(Quat::from_euler(glam::EulerRot::XYZ, 0.4, -0.3, 0.25));
    let stretch = Mat3::from_diagonal(Vec3::new(1.25, 0.85, 1.15));
    let x_def: Vec<Vec3> = rest_x.iter().map(|&p| rot * (stretch * p)).collect();
    verify_tet_fd(&mesh, &x_def, None, 0.0, 0.01, "stretched_rotated");

    let prev_states = mesh.snapshot_prev_state(&rest_x);
    verify_tet_fd(
        &mesh,
        &x_def,
        Some(&prev_states[0]),
        1.0,
        0.01,
        "stretched_rotated_damped",
    );

    // 3. Inverted tet (J < 0): mirror Y coordinate of apex vertex so tet flips inside-out
    let mut x_inv = rest_x.clone();
    let v3 = tet.verts[3];
    let v0 = tet.verts[0];
    x_inv[v3] = x_inv[v0] - (x_inv[v3] - x_inv[v0]);
    let f_inv = deformation_gradient(&x_inv, tet);
    assert!(
        f_inv.determinant() < 0.0,
        "Test tet should be inverted, J={}",
        f_inv.determinant()
    );
    verify_tet_fd(&mesh, &x_inv, None, 0.0, 0.01, "inverted");
}

#[test]
fn test_vbd_strictly_decreases_incremental_potential() {
    let model = make_synthetic_soft_body();
    let mesh = FemMesh::from_baked(&model);
    let vbd = VbdSolver::new(&mesh);

    // Verify graph coloring validity: no two vertices in the same color share a tet
    for group in &vbd.color_groups {
        for tet in &mesh.tets {
            let count = tet.verts.iter().filter(|v| group.contains(v)).count();
            assert!(
                count <= 1,
                "Invalid graph coloring: {count} vertices of a tet share a color!"
            );
        }
    }

    let x_prev: Vec<Vec3> = model
        .rest_positions
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();
    let prev_tets = mesh.snapshot_prev_state(&x_prev);
    let inner_normals: Vec<Vec3> = model
        .inner_rest_normals
        .iter()
        .map(|&n| Vec3::from_array(n))
        .collect();

    // Deform outer vertices significantly
    let mut x = x_prev.clone();
    let mut x_tilde = x_prev.clone();
    for (k, &v) in mesh.unpinned_verts.iter().enumerate() {
        let offset = Vec3::new(0.015 * ((k % 2) as f32 - 0.5), 0.025, 0.012);
        x[v] += offset;
        x_tilde[v] += offset * 0.5;
    }

    let dt = 1.0 / 120.0;
    let mut prev_e = incremental_potential(&mesh, &x, &x_tilde, Some(&prev_tets), dt, 1.0, 1.0);
    let init_e = prev_e;

    for iter in 0..8 {
        vbd.step_iteration(
            &mesh,
            &mut x,
            &x_tilde,
            Some(&prev_tets),
            &inner_normals,
            dt,
            1.0,
            1.0,
            0.002,
            0.0,
        );
        let cur_e = incremental_potential(&mesh, &x, &x_tilde, Some(&prev_tets), dt, 1.0, 1.0);
        assert!(
            cur_e <= prev_e + 1e-5,
            "VBD failed to decrease energy at iter {iter}: prev={prev_e}, cur={cur_e}"
        );
        prev_e = cur_e;
    }

    assert!(
        prev_e < init_e * 0.5,
        "VBD should significantly reduce potential: init={init_e}, final={prev_e}"
    );
}

#[test]
fn test_penetration_truncation_and_floor_clamp() {
    let model = make_synthetic_soft_body();
    let mut x: Vec<Vec3> = model
        .rest_positions
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();
    let inner_normals: Vec<Vec3> = model
        .inner_rest_normals
        .iter()
        .map(|&n| Vec3::from_array(n))
        .collect();

    // Push outer vertices inside the inner core and below the floor
    x[4] = Vec3::new(0.0, 0.15, 0.0); // penetrates inner y=0.20 (n=+Y)
    x[5] = Vec3::new(0.1, -0.05, 0.0); // penetrates inner AND below floor_y=0.0
    x[6] = Vec3::new(0.1, 0.2005, 0.1); // closer than eps=0.005
    // Also place inner vertex 3 below floor to verify floor clamp overrides
    x[3] = Vec3::new(0.0, -0.10, 0.1);
    x[7] = Vec3::new(0.0, -0.08, 0.1);

    let eps = 0.005;
    let floor_y = 0.0;
    enforce_penetration_constraints(
        &mut x,
        model.num_surface_verts,
        &model.is_pinned,
        &inner_normals,
        eps,
        floor_y,
    );

    // Verify all unpinned outer vertices satisfy both constraints
    for i in 0..model.num_surface_verts {
        let o = i + model.num_surface_verts;
        if !model.is_pinned[o] {
            let signed_dist = (x[o] - x[i]).dot(inner_normals[i]);
            assert!(
                signed_dist >= eps - 1e-6,
                "Outer vertex {o} violated core penetration constraint: dist={signed_dist} < {eps}"
            );
            assert!(
                x[o].y >= floor_y - 1e-6,
                "Outer vertex {o} violated floor constraint: y={} < {floor_y}",
                x[o].y
            );
        }
    }
    // Pinned inner vertex 3 should remain untouched
    assert!((x[3].y - (-0.10)).abs() < 1e-6);
}

#[test]
fn test_nedo_gradient_fd_and_unsupervised_training() {
    let model = make_synthetic_soft_body();
    let mesh = FemMesh::from_baked(&model);
    let graph = NedoGraph::from_model(&model, &mesh);

    let x_prev: Vec<Vec3> = model
        .rest_positions
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();
    let prev_tets = mesh.snapshot_prev_state(&x_prev);
    let velocities = vec![Vec3::new(0.1, -0.4, 0.05); model.num_verts()];

    let mut x0 = x_prev.clone();
    let mut x_tilde = x_prev.clone();
    for (k, &v) in mesh.unpinned_verts.iter().enumerate() {
        let off = Vec3::new(0.008 * ((k % 2) as f32 - 0.5), 0.015, -0.006);
        x0[v] += off;
        x_tilde[v] += off * 0.4;
    }
    let dt = 1.0 / 120.0;

    // Use a compact hidden_dim=8 for fast exact FD checking across all layer types
    let mut weights = NedoWeights::new_random(8, 7);
    let feats = build_features(
        &mesh,
        &graph,
        &x0,
        &x_tilde,
        &velocities,
        Some(&prev_tets),
        dt,
        1.0,
        1.0,
    );

    // 1. Exact reverse-mode gradient check against central finite differences of L(theta) = E(x0 + GNN(x0; theta))
    let (dx, cache) = forward_train(&weights, &graph, &feats);
    let mut x1 = x0.clone();
    for (u, &step) in dx.iter().enumerate() {
        x1[mesh.unpinned_verts[u]] += step;
    }
    let (g_end, _) =
        unpinned_grad_and_diag_hess(&mesh, &x1, &x_tilde, Some(&prev_tets), dt, 1.0, 1.0);
    let mut analytic_grads = weights.zeros_like();
    backward_train(&weights, &graph, &feats, &cache, &g_end, &mut analytic_grads);

    let flat_params = weights.to_flat_vec();
    let flat_grads = analytic_grads.to_flat_vec();
    assert_eq!(flat_params.len(), flat_grads.len());

    // Sample parameters spanning enc1, enc2, mp_layers, head1, head2
    let step_idx = (flat_params.len() / 24).max(1);
    let eps = 5e-4f32;
    let mut checked = 0usize;
    for idx in (0..flat_params.len()).step_by(step_idx) {
        let mut p_plus = flat_params.clone();
        let mut p_minus = flat_params.clone();
        p_plus[idx] += eps;
        p_minus[idx] -= eps;

        let mut w_tmp = weights.clone();
        w_tmp.from_flat_slice(&p_plus);
        let dx_p = forward_infer(&w_tmp, &graph, &feats);
        let mut xp = x0.clone();
        for (u, &s) in dx_p.iter().enumerate() {
            xp[mesh.unpinned_verts[u]] += s;
        }
        let ep = incremental_potential(&mesh, &xp, &x_tilde, Some(&prev_tets), dt, 1.0, 1.0);

        w_tmp.from_flat_slice(&p_minus);
        let dx_m = forward_infer(&w_tmp, &graph, &feats);
        let mut xm = x0.clone();
        for (u, &s) in dx_m.iter().enumerate() {
            xm[mesh.unpinned_verts[u]] += s;
        }
        let em = incremental_potential(&mesh, &xm, &x_tilde, Some(&prev_tets), dt, 1.0, 1.0);

        let fd = (ep - em) / (2.0 * eps);
        let ag = flat_grads[idx];
        let denom = ag.abs().max(fd.abs()).max(1e-2);
        let rel_err = (ag - fd).abs() / denom;
        assert!(
            rel_err < 5e-2,
            "NeDO param[{idx}] FD mismatch: analytic={ag}, fd={fd}, rel_err={rel_err}"
        );
        checked += 1;
    }
    assert!(checked >= 20);

    // 2. Verify unsupervised training strictly decreases physical incremental potential E(x^(2))
    let eval_2step = |w: &NedoWeights| -> f32 {
        let mut x = x0.clone();
        for _ in 0..2 {
            let f = build_features(
                &mesh,
                &graph,
                &x,
                &x_tilde,
                &velocities,
                Some(&prev_tets),
                dt,
                1.0,
                1.0,
            );
            let d = forward_infer(w, &graph, &f);
            for (u, &s) in d.iter().enumerate() {
                x[mesh.unpinned_verts[u]] += s;
            }
        }
        incremental_potential(&mesh, &x, &x_tilde, Some(&prev_tets), dt, 1.0, 1.0)
    };

    let loss_before = eval_2step(&weights);
    let mut adam = AdamOptimizer::new(weights.param_count(), 1e-2);
    let mut grads = weights.zeros_like();

    for _epoch in 0..25 {
        grads.zero_out();
        let mut x = x0.clone();
        for _ in 0..2 {
            let f = build_features(
                &mesh,
                &graph,
                &x,
                &x_tilde,
                &velocities,
                Some(&prev_tets),
                dt,
                1.0,
                1.0,
            );
            let (d, c) = forward_train(&weights, &graph, &f);
            for (u, &s) in d.iter().enumerate() {
                x[mesh.unpinned_verts[u]] += s;
            }
            let (g_next, _) =
                unpinned_grad_and_diag_hess(&mesh, &x, &x_tilde, Some(&prev_tets), dt, 1.0, 1.0);
            backward_train(&weights, &graph, &f, &c, &g_next, &mut grads);
        }
        adam.step(&mut weights, &grads);
    }

    let loss_after = eval_2step(&weights);
    assert!(
        loss_after < loss_before,
        "Unsupervised NeDO training should decrease potential: before={loss_before}, after={loss_after}"
    );
}

#[test]
fn test_soft_tissue_sim_public_api() {
    let model = Arc::new(make_synthetic_soft_body());
    let mut sim = SoftTissueSim::new(model.clone());
    assert!(!sim.has_nedo_weights());
    assert_eq!(sim.model().num_verts(), 8);
    assert_eq!(sim.positions().len(), 8);
    assert_eq!(sim.displacements().len(), 8);
    assert_eq!(sim.vertex_strains().len(), 8);

    let mats = vec![Mat4::IDENTITY];

    // Test poke impulse + VBD step
    sim.apply_poke_impulse(Vec3::new(0.05, 0.25, 0.05), Vec3::new(0.0, 1.5, 0.0), 0.2);
    let cfg_vbd = SimConfig {
        solver: SolverKind::Vbd,
        ..Default::default()
    };
    let m_vbd = sim.step(&mats, &cfg_vbd);
    assert!(m_vbd.incremental_potential.is_finite());
    assert!(m_vbd.gradient_norm.is_finite());
    assert!(m_vbd.max_displacement_cm > 0.0);
    assert_eq!(m_vbd.inverted_tets, 0);

    // Test NeDO step
    let cfg_nedo = SimConfig {
        solver: SolverKind::Nedo,
        ..Default::default()
    };
    let m_nedo = sim.step(&mats, &cfg_nedo);
    assert!(m_nedo.incremental_potential.is_finite());
    assert!(m_nedo.gradient_norm.is_finite());

    // Test Rigid step
    let cfg_rigid = SimConfig {
        solver: SolverKind::Rigid,
        ..Default::default()
    };
    let m_rigid = sim.step(&mats, &cfg_rigid);
    assert_eq!(m_rigid.max_displacement_cm, 0.0);

    // Test reset
    sim.reset();
    assert_eq!(sim.positions()[4], model.rest_positions[4]);
}

#[test]
fn test_dermal_membrane_fd_and_chebyshev_vbd_presets() {
    use soft_core::CapturePreset;
    use soft_sim::fem::{membrane_edge_energy, membrane_edge_grad_hess};

    let model = make_synthetic_soft_body();
    let mesh = FemMesh::from_baked(&model);
    assert!(
        !mesh.membrane_edges.is_empty(),
        "Expected outer dermal membrane edges to be constructed"
    );

    // 1. Finite-difference verification of dermal membrane edge gradient & Hessian under tension
    let edge = mesh.membrane_edges[0];
    let params = mesh.membrane_params;
    let mut x: Vec<Vec3> = model
        .rest_positions
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();
    // Stretch strictly along edge direction + small transverse offset so len > rest_len (tension)
    let edge_dir = (x[edge.v0] - x[edge.v1]).normalize();
    x[edge.v0] += edge_dir * 0.02 + Vec3::new(0.003, 0.005, -0.004);

    let (g, h) = membrane_edge_grad_hess(x[edge.v0], x[edge.v1], &edge, &params, 1.0);
    let eps = 1e-4f32;
    for axis in 0..3 {
        let mut dir = Vec3::ZERO;
        dir[axis] = eps;

        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[edge.v0] += dir;
        xm[edge.v0] -= dir;

        let ep = membrane_edge_energy(&xp, &edge, &params, 1.0);
        let em = membrane_edge_energy(&xm, &edge, &params, 1.0);
        let fd_g = (ep - em) / (2.0 * eps);
        let denom = g[axis].abs().max(fd_g.abs()).max(1e-4);
        assert!(
            (g[axis] - fd_g).abs() / denom < 2e-2,
            "Membrane grad axis {axis} mismatch: analytic={}, fd={fd_g}",
            g[axis]
        );

        let (gp, _) = membrane_edge_grad_hess(xp[edge.v0], xp[edge.v1], &edge, &params, 1.0);
        let (gm, _) = membrane_edge_grad_hess(xm[edge.v0], xm[edge.v1], &edge, &params, 1.0);
        let fd_h = (gp - gm) / (2.0 * eps);
        let h_col = h.col(axis);
        for row in 0..3 {
            let d = h_col[row].abs().max(fd_h[row].abs()).max(1e-3);
            assert!(
                (h_col[row] - fd_h[row]).abs() / d < 3e-2,
                "Membrane Hessian ({row},{axis}) mismatch: analytic={}, fd={}",
                h_col[row],
                fd_h[row]
            );
        }
    }

    // 2. Verify all 4 real-capture presets step cleanly with Chebyshev VBD & gravity preload
    let model_arc = Arc::new(model);
    for preset in CapturePreset::ALL {
        let mut sim = SoftTissueSim::new(model_arc.clone());
        let cfg = SimConfig {
            solver: SolverKind::Vbd,
            preset,
            iterations: 8,
            chebyshev_rho: 0.85,
            adaptive_init: true,
            gravity_preload_compensation: true,
            ..Default::default()
        };
        let mats = vec![glam::Mat4::IDENTITY];
        let m0 = sim.step(&mats, &cfg);
        assert!(m0.incremental_potential.is_finite());
        assert_eq!(m0.inverted_tets, 0, "Preset {preset:?} produced inverted tets");
        // With gravity preload compensation at upright rest, sag should be near zero!
        assert!(
            m0.max_displacement_cm < 0.05,
            "Preset {preset:?} sagged {:.4} cm at upright rest despite gravity preload comp",
            m0.max_displacement_cm
        );
    }
}

#[test]
fn test_sliding_fascia_contact_and_glide() {
    use soft_sim::fascia::{closest_point_on_triangle, SlidingFascia};

    // 1. Closest-point-on-triangle sanity (interior, edge, vertex)
    let a = Vec3::new(0.0, 0.2, 0.0);
    let b = Vec3::new(0.1, 0.2, 0.0);
    let c = Vec3::new(0.0, 0.2, 0.1);
    let (q_int, bary_int, _) = closest_point_on_triangle(Vec3::new(0.02, 0.35, 0.03), a, b, c);
    assert!((q_int - Vec3::new(0.02, 0.2, 0.03)).length() < 1e-6);
    assert!((bary_int[0] + bary_int[1] + bary_int[2] - 1.0).abs() < 1e-5);
    let (q_vert, _, _) = closest_point_on_triangle(Vec3::new(-0.05, 0.25, -0.05), a, b, c);
    assert!((q_vert - a).length() < 1e-6);

    // 2. Finite-difference gradient check on SlidingFascia::vertex_grad_hess (contact + tangent tether)
    let model = make_synthetic_soft_body();
    let mesh = FemMesh::from_baked(&model);
    let fascia = SlidingFascia::new(&model, &mesh);
    assert!(
        !fascia.sliding_verts.is_empty(),
        "Synthetic Abdomen prism should have sliding inner vertices"
    );

    let core_x: Vec<Vec3> = model.rest_positions[..model.num_surface_verts]
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();
    let mut x: Vec<Vec3> = model
        .rest_positions
        .iter()
        .map(|&p| Vec3::from_array(p))
        .collect();
    let x_tilde = x.clone();
    let v = fascia.sliding_verts[0];
    // Perturb both tangentially (X/Z) and slightly off-plane (Y)
    x[v] += Vec3::new(0.012, 0.002, -0.006);

    let dt = 1.0 / 60.0;
    let slip = 0.75;
    let (g, h) = fascia.vertex_grad_hess(
        &mesh,
        v,
        &x,
        &x_tilde,
        &core_x,
        None,
        dt,
        1.0,
        0.0,
        slip,
    );
    // Verify Hessian symmetry
    let h_asym = (h - h.transpose())
        .abs()
        .to_cols_array()
        .into_iter()
        .fold(0.0f32, f32::max);
    assert!(h_asym < 1e-3, "Fascia Hessian not symmetric: {h_asym}");

    let total_e = |pos: &[Vec3]| -> f64 {
        let inv_h2 = 1.0 / (dt * dt);
        let e_in = 0.5
            * (mesh.masses[v] as f64)
            * (inv_h2 as f64)
            * ((pos[v] - x_tilde[v]).length_squared() as f64);
        let e_tets: f64 = mesh.vert_tets[v]
            .iter()
            .map(|&(ti, _)| tet_energy(pos, &mesh.tets[ti], None, 1.0, 0.0, dt) as f64)
            .sum();
        let e_f = fascia.energy(&mesh, pos, &core_x, slip);
        e_in + e_tets + e_f
    };

    let eps = 1e-4f32;
    for axis in 0..3 {
        let mut dir = Vec3::ZERO;
        dir[axis] = eps;
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[v] += dir;
        xm[v] -= dir;
        let fd_g = ((total_e(&xp) - total_e(&xm)) / (2.0 * eps as f64)) as f32;
        let denom = g[axis].abs().max(fd_g.abs()).max(1e-3);
        assert!(
            (g[axis] - fd_g).abs() / denom < 2e-2,
            "Fascia grad axis {axis} mismatch: analytic={}, fd={fd_g}",
            g[axis]
        );
    }

    // 3. End-to-end tangential poke: bonded (slip=0) vs sliding (slip=0.8)
    let model_arc = Arc::new(model);
    let mats = vec![glam::Mat4::IDENTITY];

    let mut sim_bonded = SoftTissueSim::new(model_arc.clone());
    let cfg_bonded = SimConfig {
        solver: SolverKind::Vbd,
        fascia_slip: 0.0,
        ..Default::default()
    };
    sim_bonded.step(&mats, &cfg_bonded);
    sim_bonded.apply_poke_impulse(Vec3::new(0.05, 0.25, 0.05), Vec3::new(1.5, 0.0, 0.5), 0.2);
    let m_bonded = sim_bonded.step(&mats, &cfg_bonded);
    assert_eq!(m_bonded.max_slide_cm, 0.0);

    let mut sim_slide = SoftTissueSim::new(model_arc);
    let cfg_slide = SimConfig {
        solver: SolverKind::Vbd,
        fascia_slip: 0.85,
        ..Default::default()
    };
    sim_slide.step(&mats, &cfg_slide);
    sim_slide.apply_poke_impulse(Vec3::new(0.05, 0.25, 0.05), Vec3::new(1.5, 0.0, 0.5), 0.2);
    let m_slide = sim_slide.step(&mats, &cfg_slide);
    assert!(
        m_slide.max_slide_cm > 0.05,
        "Expected tangential fascia slide > 0.05 cm under poke, got {:.4} cm",
        m_slide.max_slide_cm
    );
    assert_eq!(m_slide.inverted_tets, 0, "Sliding fascia caused tet inversions");
    // Verify all inner vertices remained strictly on the y = 0.20 core surface
    for i in 0..4 {
        let p = sim_slide.positions()[i];
        assert!(
            (p[1] - 0.20).abs() < 1e-4,
            "Inner vertex {i} left core surface plane y=0.20: y={}",
            p[1]
        );
    }
}
