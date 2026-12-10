use anyhow::Result;
use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use soft_core::{synthetic_bounce_matrices, BakedSoftBody};
use soft_sim::fem::{
    enforce_penetration_constraints, incremental_potential, unpinned_grad_and_diag_hess, FemMesh,
    TetPrevState,
};
use soft_sim::nedo::{
    backward_train, build_features, forward_infer, forward_train, AdamOptimizer, NedoGraph,
    NedoWeights, DEFAULT_HIDDEN_DIM,
};
use soft_sim::vbd::VbdSolver;
use std::time::Instant;

struct TrainingSample {
    x0: Vec<Vec3>,
    x_tilde: Vec<Vec3>,
    velocities: Vec<Vec3>,
    prev_tets: Vec<TetPrevState>,
    inner_normals: Vec<Vec3>,
    dt: f32,
}

fn build_training_samples(
    model: &BakedSoftBody,
    mesh: &FemMesh,
    num_samples: usize,
    dt: f32,
    core_eps: f32,
    floor_y: f32,
) -> Vec<TrainingSample> {
    let mut rng = StdRng::seed_from_u64(1337);
    let n = model.num_verts();
    let num_surf = model.num_surface_verts;
    let gravity = Vec3::new(0.0, -9.81, 0.0);

    let mut samples = Vec::with_capacity(num_samples);
    for s in 0..num_samples {
        let t_sec = (s as f32) * 0.12;
        let mats = if !model.animations.is_empty() && s % 2 == 0 {
            model.sample_skin_matrices(0, t_sec)
        } else {
            synthetic_bounce_matrices(model.bones.len(), t_sec)
        };

        let mut x_prev: Vec<Vec3> = (0..n).map(|v| model.skin_vertex(v, &mats)).collect();
        let inner_normals: Vec<Vec3> = (0..num_surf)
            .map(|i| model.skin_inner_normal(i, &mats))
            .collect();

        // Perturb unpinned vertices slightly to simulate realistic dynamic lag & secondary motion
        let mut velocities = vec![Vec3::ZERO; n];
        let global_vel = Vec3::new(
            rng.gen_range(-0.6..0.6),
            rng.gen_range(-2.5..1.5),
            rng.gen_range(-0.6..0.6),
        );
        for &v in &mesh.unpinned_verts {
            let jitter = Vec3::new(
                rng.gen_range(-0.004..0.004),
                rng.gen_range(-0.004..0.004),
                rng.gen_range(-0.004..0.004),
            );
            x_prev[v] += jitter;
            velocities[v] = global_vel
                + Vec3::new(
                    rng.gen_range(-0.4..0.4),
                    rng.gen_range(-0.4..0.4),
                    rng.gen_range(-0.4..0.4),
                );
        }

        let prev_tets = mesh.snapshot_prev_state(&x_prev);
        let mut x_tilde = x_prev.clone();
        let mut x0 = x_prev.clone();
        for &v in &mesh.unpinned_verts {
            let xt = x_prev[v] + velocities[v] * dt + gravity * (dt * dt);
            x_tilde[v] = xt;
            x0[v] = xt;
        }

        enforce_penetration_constraints(
            &mut x0,
            num_surf,
            &mesh.is_pinned,
            &inner_normals,
            core_eps,
            floor_y,
        );

        samples.push(TrainingSample {
            x0,
            x_tilde,
            velocities,
            prev_tets,
            inner_normals,
            dt,
        });
    }

    samples
}

fn evaluate_state(
    mesh: &FemMesh,
    x: &[Vec3],
    sample: &TrainingSample,
    stiffness_scale: f32,
    damping_scale: f32,
) -> (f32, f32) {
    let e = incremental_potential(
        mesh,
        x,
        &sample.x_tilde,
        Some(&sample.prev_tets),
        sample.dt,
        stiffness_scale,
        damping_scale,
    );
    let (grads, _) = unpinned_grad_and_diag_hess(
        mesh,
        x,
        &sample.x_tilde,
        Some(&sample.prev_tets),
        sample.dt,
        stiffness_scale,
        damping_scale,
    );
    let g_norm = grads
        .iter()
        .map(|g| g.length_squared() as f64)
        .sum::<f64>()
        .sqrt() as f32;
    (e, g_norm)
}

fn main() -> Result<()> {
    env_logger::init();

    let mut model_path = "assets_baked.softbody".to_string();
    let mut out_path = "nedo_weights.bin".to_string();
    let mut epochs: usize = 25;
    let mut unroll_steps: usize = 4;
    let mut num_samples: usize = 8;
    let mut lr: f32 = 3e-3;
    let mut eval_iters: usize = 6;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = args[i + 1].clone();
                i += 2;
            }
            "--epochs" if i + 1 < args.len() => {
                epochs = args[i + 1].parse()?;
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                unroll_steps = args[i + 1].parse()?;
                i += 2;
            }
            "--samples" if i + 1 < args.len() => {
                num_samples = args[i + 1].parse()?;
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse()?;
                i += 2;
            }
            "--eval-iters" if i + 1 < args.len() => {
                eval_iters = args[i + 1].parse()?;
                i += 2;
            }
            other => {
                // Allow positional model path as first argument
                if i == 1 && !other.starts_with("--") {
                    model_path = other.to_string();
                }
                i += 1;
            }
        }
    }

    println!("Loading baked soft-body model from `{model_path}`...");
    let model = BakedSoftBody::load_from_file(&model_path)?;
    let mesh = FemMesh::from_baked(&model);
    let graph = NedoGraph::from_model(&model, &mesh);
    let vbd = VbdSolver::new(&mesh);

    println!(
        "Loaded model: {} verts ({} unpinned), {} tets, {} GNN edges, {} VBD colors",
        mesh.num_verts,
        mesh.unpinned_verts.len(),
        mesh.tets.len(),
        graph.num_edges(),
        vbd.num_colors()
    );

    let dt = (1.0 / 60.0) / 2.0; // matches default 2 substeps @ 60 FPS
    let stiffness_scale = 1.0;
    let damping_scale = 1.0;
    let core_eps = 0.002;
    let floor_y = 0.0;

    let samples = build_training_samples(&model, &mesh, num_samples, dt, core_eps, floor_y);

    let mut weights = NedoWeights::new_random(DEFAULT_HIDDEN_DIM, 42);
    let mut grads = weights.zeros_like();
    let mut adam = AdamOptimizer::new(weights.param_count(), lr);
    println!(
        "Initialized NeDO GNN ({} parameters, hidden_dim={})",
        weights.param_count(),
        weights.hidden_dim
    );

    let train_t0 = Instant::now();
    for epoch in 0..epochs {
        let mut epoch_e = 0.0f32;
        let mut epoch_g = 0.0f32;

        for sample in &samples {
            grads.zero_out();
            let mut x = sample.x0.clone();

            for _k in 0..unroll_steps {
                let feats = build_features(
                    &mesh,
                    &graph,
                    &x,
                    &sample.x_tilde,
                    &sample.velocities,
                    Some(&sample.prev_tets),
                    sample.dt,
                    stiffness_scale,
                    damping_scale,
                );
                let (dx, cache) = forward_train(&weights, &graph, &feats);
                for (u, &step) in dx.iter().enumerate() {
                    let v = mesh.unpinned_verts[u];
                    x[v] += step;
                }
                enforce_penetration_constraints(
                    &mut x,
                    mesh.num_surface_verts,
                    &mesh.is_pinned,
                    &sample.inner_normals,
                    core_eps,
                    floor_y,
                );

                // Exact unsupervised physics gradient: dE/dx^{(k)}
                let (g_next, _) = unpinned_grad_and_diag_hess(
                    &mesh,
                    &x,
                    &sample.x_tilde,
                    Some(&sample.prev_tets),
                    sample.dt,
                    stiffness_scale,
                    damping_scale,
                );

                // Normalize loss gradient by number of unpinned vertices for stable step sizes
                let inv_n = 1.0 / (mesh.unpinned_verts.len().max(1) as f32);
                let scaled_g: Vec<Vec3> = g_next.iter().map(|&g| g * inv_n).collect();
                backward_train(&weights, &graph, &feats, &cache, &scaled_g, &mut grads);
            }

            adam.step(&mut weights, &grads);
            let (e_fin, g_fin) = evaluate_state(&mesh, &x, sample, stiffness_scale, damping_scale);
            epoch_e += e_fin;
            epoch_g += g_fin;
        }

        let avg_e = epoch_e / (samples.len() as f32);
        let avg_g = epoch_g / (samples.len() as f32);
        if epoch == 0 || (epoch + 1) % 5 == 0 || epoch + 1 == epochs {
            println!(
                "Epoch {:3}/{:3} | avg E(x^(K)) = {:12.4} | avg ||grad E|| = {:10.4}",
                epoch + 1,
                epochs,
                avg_e,
                avg_g
            );
        }
    }
    println!(
        "Training completed in {:.2}s. Saving weights to `{out_path}`...",
        train_t0.elapsed().as_secs_f32()
    );
    weights.save_to_file(&out_path)?;

    // Benchmark VBD vs Trained NeDO for equal iteration counts
    println!("\n=== Benchmark: VBD vs NeDO ({eval_iters} iterations, {} samples) ===", samples.len());
    let mut init_e_sum = 0.0f32;
    let mut init_g_sum = 0.0f32;
    let mut vbd_e_sum = 0.0f32;
    let mut vbd_g_sum = 0.0f32;
    let mut nedo_e_sum = 0.0f32;
    let mut nedo_g_sum = 0.0f32;
    let mut vbd_ms = 0.0f32;
    let mut nedo_ms = 0.0f32;

    for sample in &samples {
        let (e0, g0) = evaluate_state(&mesh, &sample.x0, sample, stiffness_scale, damping_scale);
        init_e_sum += e0;
        init_g_sum += g0;

        let mut x_vbd = sample.x0.clone();
        let t_vbd = Instant::now();
        vbd.solve(
            &mesh,
            &mut x_vbd,
            &sample.x_tilde,
            Some(&sample.prev_tets),
            &sample.inner_normals,
            sample.dt,
            eval_iters,
            stiffness_scale,
            damping_scale,
            core_eps,
            floor_y,
        );
        vbd_ms += t_vbd.elapsed().as_secs_f32() * 1000.0;
        let (ev, gv) = evaluate_state(&mesh, &x_vbd, sample, stiffness_scale, damping_scale);
        vbd_e_sum += ev;
        vbd_g_sum += gv;

        let mut x_nedo = sample.x0.clone();
        let t_nedo = Instant::now();
        for _ in 0..eval_iters {
            let feats = build_features(
                &mesh,
                &graph,
                &x_nedo,
                &sample.x_tilde,
                &sample.velocities,
                Some(&sample.prev_tets),
                sample.dt,
                stiffness_scale,
                damping_scale,
            );
            let dx = forward_infer(&weights, &graph, &feats);
            for (u, &step) in dx.iter().enumerate() {
                let v = mesh.unpinned_verts[u];
                x_nedo[v] += step;
            }
            enforce_penetration_constraints(
                &mut x_nedo,
                mesh.num_surface_verts,
                &mesh.is_pinned,
                &sample.inner_normals,
                core_eps,
                floor_y,
            );
        }
        nedo_ms += t_nedo.elapsed().as_secs_f32() * 1000.0;
        let (en, gn) = evaluate_state(&mesh, &x_nedo, sample, stiffness_scale, damping_scale);
        nedo_e_sum += en;
        nedo_g_sum += gn;
    }

    let ns = samples.len() as f32;
    println!(
        "{:<12} | {:>14} | {:>14} | {:>10}",
        "Solver", "Avg Potential E", "Avg ||grad E||", "Avg ms"
    );
    println!("{:-<12}-+-{:-<14}-+-{:-<14}-+-{:-<10}", "", "", "", "");
    println!(
        "{:<12} | {:>14.4} | {:>14.4} | {:>10}",
        "Initial",
        init_e_sum / ns,
        init_g_sum / ns,
        "-"
    );
    println!(
        "{:<12} | {:>14.4} | {:>14.4} | {:>10.2}",
        "VBD",
        vbd_e_sum / ns,
        vbd_g_sum / ns,
        vbd_ms / ns
    );
    println!(
        "{:<12} | {:>14.4} | {:>14.4} | {:>10.2}",
        "NeDO",
        nedo_e_sum / ns,
        nedo_g_sum / ns,
        nedo_ms / ns
    );

    Ok(())
}
