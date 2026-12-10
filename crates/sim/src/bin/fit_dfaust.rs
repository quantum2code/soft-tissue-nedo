use anyhow::Result;
use glam::{Mat3, Mat4, Vec3};
use serde::Deserialize;
use soft_core::{AnatomicalRegion, BakedSoftBody, CapturePreset};
use soft_sim::{SimConfig, SoftTissueSim, SolverKind};
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::sync::Arc;

#[derive(Debug, Deserialize)]
struct CalibrationFile {
    calibration_sequences: HashMap<String, SequenceData>,
}

#[derive(Debug, Deserialize)]
struct SequenceData {
    frames: usize,
    fps: f32,
    rotations: Vec<[[f32; 3]; 3]>,
    translations: Vec<[f32; 3]>,
    curves: HashMap<String, RegionCurve>,
}

#[derive(Debug, Deserialize)]
struct RegionCurve {
    dyn_y_m: Vec<f32>,
    #[allow(dead_code)]
    dyn_z_m: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
struct FitParams {
    e_abdomen: f32,
    e_chest: f32,
    e_dermal: f32,
    alpha_m: f32,
    beta_k: f32,
    fascia_slip: f32,
}

impl FitParams {
    fn clamp(self) -> Self {
        Self {
            e_abdomen: self.e_abdomen.clamp(400.0, 12_000.0),
            e_chest: self.e_chest.clamp(400.0, 14_000.0),
            e_dermal: self.e_dermal.clamp(5_000.0, 120_000.0),
            alpha_m: self.alpha_m.clamp(0.1, 8.0),
            beta_k: self.beta_k.clamp(0.0005, 0.03),
            fascia_slip: self.fascia_slip.clamp(0.0, 1.0),
        }
    }
}

#[derive(Debug, Clone)]
struct EvalResult {
    loss: f32,
    abd_rms_obs_cm: f32,
    abd_rms_sim_cm: f32,
    abd_peak_obs_cm: f32,
    abd_peak_sim_cm: f32,
    abd_corr: f32,
    chest_rms_obs_cm: f32,
    chest_rms_sim_cm: f32,
    chest_peak_obs_cm: f32,
    chest_peak_sim_cm: f32,
    chest_corr: f32,
    peak_slide_cm: f32,
    avg_inv_tets: f32,
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len()) as f64;
    if n < 2.0 {
        return 0.0;
    }
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut num = 0.0;
    let mut da2 = 0.0;
    let mut db2 = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x as f64 - ma;
        let dy = y as f64 - mb;
        num += dx * dy;
        da2 += dx * dx;
        db2 += dy * dy;
    }
    let denom = (da2 * db2).sqrt();
    if denom > 1e-12 {
        (num / denom) as f32
    } else {
        0.0
    }
}

fn rms(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return 0.0;
    }
    let s: f64 = xs.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (s / xs.len() as f64).sqrt() as f32
}

fn max_abs(xs: &[f32]) -> f32 {
    xs.iter().fold(0.0f32, |m, &v| m.max(v.abs()))
}

fn evaluate(
    model: &Arc<BakedSoftBody>,
    seq: &SequenceData,
    rigid_mats: &[Mat4],
    inv_rotations: &[Mat3],
    abd_verts: &[usize],
    chest_verts: &[usize],
    params: FitParams,
    n_frames: usize,
    iterations: usize,
) -> EvalResult {
    let mut sim = SoftTissueSim::new(model.clone());
    // Override per-tet materials and dermal membrane directly from candidate FitParams
    let ratio_hip = (params.e_abdomen * 1.25).clamp(500.0, 15_000.0);
    let ratio_thigh = (params.e_abdomen * 1.65).clamp(700.0, 18_000.0);
    let ratio_arm = (params.e_chest * 1.6).clamp(800.0, 20_000.0);
    for (tet, &reg) in sim.mesh.tets.iter_mut().zip(sim.mesh.tet_regions.iter()) {
        let e = match reg {
            AnatomicalRegion::Abdomen => params.e_abdomen,
            AnatomicalRegion::Chest => params.e_chest,
            AnatomicalRegion::HipGlute => ratio_hip,
            AnatomicalRegion::Thigh => ratio_thigh,
            AnatomicalRegion::UpperArm => ratio_arm,
            AnatomicalRegion::Forearm | AnatomicalRegion::Shin => 5_500.0,
            _ => 7_000.0,
        };
        tet.material.youngs_modulus = e;
        tet.material.poissons_ratio = 0.40;
        tet.material.density = 930.0;
        tet.material.rayleigh_damping = params.beta_k;
    }
    sim.mesh.membrane_params.youngs_modulus = params.e_dermal;
    sim.mesh.membrane_params.thickness = 0.0016;
    sim.mesh.membrane_params.mass_damping = params.alpha_m;

    let cfg = SimConfig {
        solver: SolverKind::Vbd,
        preset: CapturePreset::default(),
        dt: 1.0 / seq.fps.max(1.0),
        substeps: 2,
        iterations,
        stiffness_scale: 1.0,
        damping_scale: 1.0,
        dermal_membrane_scale: 1.0,
        fascia_slip: params.fascia_slip,
        chebyshev_rho: 0.80,
        adaptive_init: true,
        gravity_preload_compensation: true,
        ..Default::default()
    };

    let num_bones = model.bones.len().max(1);
    let mut sim_abd_y = Vec::with_capacity(n_frames);
    let mut sim_chest_y = Vec::with_capacity(n_frames);
    let mut peak_slide_cm = 0.0f32;
    let mut inv_tet_sum = 0usize;

    for f in 0..n_frames {
        let m = rigid_mats[f];
        let mats = vec![m; num_bones];
        let metrics = sim.step(&mats, &cfg);
        peak_slide_cm = peak_slide_cm.max(metrics.max_slide_cm);
        inv_tet_sum += metrics.inverted_tets;

        let pos = sim.positions();
        let inv_r = inv_rotations[f];

        // Mean torso-local vertical soft-tissue displacement relative to rigidly skinned outer target
        let mut abd_sum = 0.0f32;
        for &v in abd_verts {
            let p_sim = Vec3::from_array(pos[v]);
            let p_rig = m.transform_point3(Vec3::from_array(model.rest_positions[v]));
            let local_d = inv_r * (p_sim - p_rig);
            abd_sum += local_d.y;
        }
        sim_abd_y.push(abd_sum / abd_verts.len().max(1) as f32);

        let mut ch_sum = 0.0f32;
        for &v in chest_verts {
            let p_sim = Vec3::from_array(pos[v]);
            let p_rig = m.transform_point3(Vec3::from_array(model.rest_positions[v]));
            let local_d = inv_r * (p_sim - p_rig);
            ch_sum += local_d.y;
        }
        sim_chest_y.push(ch_sum / chest_verts.len().max(1) as f32);
    }

    // Remove DC mean from simulated curves (matching high-pass DC removal in DFAUST target)
    let skip = 15.min(n_frames / 4);
    let sa = &sim_abd_y[skip..];
    let sc = &sim_chest_y[skip..];
    let sa_mean = sa.iter().sum::<f32>() / sa.len() as f32;
    let sc_mean = sc.iter().sum::<f32>() / sc.len() as f32;
    let sa_ac: Vec<f32> = sa.iter().map(|&v| v - sa_mean).collect();
    let sc_ac: Vec<f32> = sc.iter().map(|&v| v - sc_mean).collect();

    let obs_abd = &seq.curves["Abdomen"].dyn_y_m[skip..n_frames];
    let obs_chest = &seq.curves["Chest"].dyn_y_m[skip..n_frames];

    let mse_abd: f32 = sa_ac
        .iter()
        .zip(obs_abd.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f32>()
        / sa_ac.len() as f32;
    let mse_chest: f32 = sc_ac
        .iter()
        .zip(obs_chest.iter())
        .map(|(&a, &b)| (a - b) * (a - b))
        .sum::<f32>()
        / sc_ac.len() as f32;

    let rms_obs_a = rms(obs_abd);
    let rms_sim_a = rms(&sa_ac);
    let rms_obs_c = rms(obs_chest);
    let rms_sim_c = rms(&sc_ac);

    let peak_obs_a = max_abs(obs_abd);
    let peak_sim_a = max_abs(&sa_ac);
    let peak_obs_c = max_abs(obs_chest);
    let peak_sim_c = max_abs(&sc_ac);

    let corr_a = pearson_corr(&sa_ac, obs_abd);
    let corr_c = pearson_corr(&sc_ac, obs_chest);

    // Composite objective: time-domain MSE + RMS amplitude match + peak amplitude match (in cm^2)
    let loss = (mse_abd + mse_chest) * 10_000.0
        + 1.5 * ((rms_sim_a - rms_obs_a) * 100.0).powi(2)
        + 1.5 * ((rms_sim_c - rms_obs_c) * 100.0).powi(2)
        + 0.5 * ((peak_sim_a - peak_obs_a) * 100.0).powi(2)
        + 0.5 * ((peak_sim_c - peak_obs_c) * 100.0).powi(2);

    EvalResult {
        loss,
        abd_rms_obs_cm: rms_obs_a * 100.0,
        abd_rms_sim_cm: rms_sim_a * 100.0,
        abd_peak_obs_cm: peak_obs_a * 100.0,
        abd_peak_sim_cm: peak_sim_a * 100.0,
        abd_corr: corr_a,
        chest_rms_obs_cm: rms_obs_c * 100.0,
        chest_rms_sim_cm: rms_sim_c * 100.0,
        chest_peak_obs_cm: peak_obs_c * 100.0,
        chest_peak_sim_cm: peak_sim_c * 100.0,
        chest_corr: corr_c,
        peak_slide_cm,
        avg_inv_tets: inv_tet_sum as f32 / n_frames.max(1) as f32,
    }
}

fn main() -> Result<()> {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "assets_baked.softbody".to_string());
    let targets_path = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "data/dfaust_calibration_targets.json".to_string());
    let seq_name = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "50004_jiggle_on_toes".to_string());

    let model = Arc::new(BakedSoftBody::load_from_file(&model_path)?);
    let cal: CalibrationFile = serde_json::from_reader(BufReader::new(File::open(&targets_path)?))?;
    let seq = cal
        .calibration_sequences
        .get(&seq_name)
        .ok_or_else(|| anyhow::anyhow!("Sequence `{seq_name}` not found in {targets_path}"))?;

    let n_frames = seq.frames.min(140);
    // Build rigid transforms relative to frame 0 so frame 0 is identity (matching rest pose)
    let r0 = Mat3::from_cols_array_2d(&seq.rotations[0]).transpose();
    let t0 = Vec3::from_array(seq.translations[0]);
    let mut rigid_mats = Vec::with_capacity(n_frames);
    let mut inv_rotations = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        // Note: numpy saved row-major 3x3; glam Mat3::from_cols_array_2d expects cols -> transpose!
        let rf = Mat3::from_cols_array_2d(&seq.rotations[f]).transpose();
        let tf = Vec3::from_array(seq.translations[f]);
        let r_rel = rf * r0.transpose();
        let t_rel = tf - r_rel * t0;
        let m = Mat4::from_mat3(r_rel) * Mat4::IDENTITY;
        let m = Mat4::from_cols(
            m.x_axis,
            m.y_axis,
            m.z_axis,
            t_rel.extend(1.0),
        );
        rigid_mats.push(m);
        inv_rotations.push(r_rel.transpose());
    }

    // Collect unpinned anterior outer vertices for Abdomen and Chest (matching DFAUST regions)
    let ns = model.num_surface_verts;
    let mut abd_verts = Vec::new();
    let mut chest_verts = Vec::new();
    for i in 0..ns {
        let o = i + ns;
        if model.is_pinned[o] {
            continue;
        }
        let p = model.rest_positions[o];
        if p[2] <= 0.02 {
            continue;
        }
        match model.surface_regions[i] {
            AnatomicalRegion::Abdomen => abd_verts.push(o),
            AnatomicalRegion::Chest => chest_verts.push(o),
            _ => {}
        }
    }
    println!(
        "Calibrating VBD on `{seq_name}` ({n_frames} frames @ {:.0} fps) | Abdomen verts: {}, Chest verts: {}",
        seq.fps,
        abd_verts.len(),
        chest_verts.len()
    );

    // Baseline comparison: previous bonded-core fit with fascia_slip=0.0
    let search_frames = n_frames.min(100);
    let search_iters = 6usize;
    let prev_bonded = FitParams {
        e_abdomen: 754.0,
        e_chest: 3_718.0,
        e_dermal: 59_700.0,
        alpha_m: 0.50,
        beta_k: 0.0017,
        fascia_slip: 0.0,
    };
    let prev_res = evaluate(
        &model,
        seq,
        &rigid_mats,
        &inv_rotations,
        &abd_verts,
        &chest_verts,
        prev_bonded,
        n_frames,
        8,
    );
    println!(
        "Bonded0  | loss={:.4} | Abd RMS={:.2}/{:.2}cm (r={:.2}) | Chest RMS={:.2}/{:.2}cm (r={:.2}) | inv={:.1}",
        prev_res.loss,
        prev_res.abd_rms_sim_cm,
        prev_res.abd_rms_obs_cm,
        prev_res.abd_corr,
        prev_res.chest_rms_sim_cm,
        prev_res.chest_rms_obs_cm,
        prev_res.chest_corr,
        prev_res.avg_inv_tets,
    );

    // Start 6-parameter joint search from physiological adipose + smooth sliding fascia
    let init = FitParams {
        e_abdomen: 1_200.0,
        e_chest: 3_600.0,
        e_dermal: 55_000.0,
        alpha_m: 0.60,
        beta_k: 0.0020,
        fascia_slip: 0.55,
    };

    let mut best_p = init;
    let mut best_r = evaluate(
        &model,
        seq,
        &rigid_mats,
        &inv_rotations,
        &abd_verts,
        &chest_verts,
        best_p,
        search_frames,
        search_iters,
    );
    println!(
        "Initial  | loss={:.4} | slip={:.2} | Abd RMS={:.2}/{:.2}cm (r={:.2}) | Chest RMS={:.2}/{:.2}cm (r={:.2}) | slide={:.2}cm inv={:.1}",
        best_r.loss,
        best_p.fascia_slip,
        best_r.abd_rms_sim_cm,
        best_r.abd_rms_obs_cm,
        best_r.abd_corr,
        best_r.chest_rms_sim_cm,
        best_r.chest_rms_obs_cm,
        best_r.chest_corr,
        best_r.peak_slide_cm,
        best_r.avg_inv_tets,
    );

    // Multi-scale coordinate pattern search over all 6 physical parameters
    // (log-space multipliers for moduli/damping, linear steps for fascia_slip in [0, 1])
    let scales = [(0.45f32, 0.20f32), (0.22, 0.10), (0.10, 0.05)];
    for (round, &(step, slip_step)) in scales.iter().enumerate() {
        // Optimize fascia_slip first each round so moduli adapt cleanly to the slip regime
        for dim in [5, 0, 1, 2, 3, 4] {
            let mut improved = false;
            for &dir in &[1.0f32, -1.0f32] {
                let mult = (step * dir).exp();
                let mut cand = best_p;
                match dim {
                    0 => cand.e_abdomen *= mult,
                    1 => cand.e_chest *= mult,
                    2 => cand.e_dermal *= mult,
                    3 => cand.alpha_m *= mult,
                    4 => cand.beta_k *= mult,
                    5 => cand.fascia_slip += slip_step * dir,
                    _ => unreachable!(),
                }
                cand = cand.clamp();
                if dim == 5 && (cand.fascia_slip - best_p.fascia_slip).abs() < 1e-4 {
                    continue;
                }
                let res = evaluate(
                    &model,
                    seq,
                    &rigid_mats,
                    &inv_rotations,
                    &abd_verts,
                    &chest_verts,
                    cand,
                    search_frames,
                    search_iters,
                );
                if res.loss < best_r.loss {
                    best_p = cand;
                    best_r = res;
                    improved = true;
                    println!(
                        "R{} d{}    | loss={:.4} | E_abd={:.0} E_ch={:.0} E_derm={:.0} aM={:.2} bK={:.4} slip={:.2} | Abd={:.2}/{:.2}cm(r={:.2}) Ch={:.2}/{:.2}cm(r={:.2}) | slide={:.2}cm",
                        round + 1,
                        dim,
                        best_r.loss,
                        best_p.e_abdomen,
                        best_p.e_chest,
                        best_p.e_dermal,
                        best_p.alpha_m,
                        best_p.beta_k,
                        best_p.fascia_slip,
                        best_r.abd_rms_sim_cm,
                        best_r.abd_rms_obs_cm,
                        best_r.abd_corr,
                        best_r.chest_rms_sim_cm,
                        best_r.chest_rms_obs_cm,
                        best_r.chest_corr,
                        best_r.peak_slide_cm,
                    );
                    break;
                }
            }
            let _ = improved;
        }
    }

    // Final full-horizon verification matching live soft_app (140 frames, 8 VBD iters)
    let final_r = evaluate(
        &model,
        seq,
        &rigid_mats,
        &inv_rotations,
        &abd_verts,
        &chest_verts,
        best_p,
        n_frames,
        8,
    );

    println!("\n=== DFAUST Calibrated VBD + Sliding Fascia Parameters ({seq_name}) ===");
    println!("  Abdomen E       : {:.0} Pa", best_p.e_abdomen);
    println!("  Chest E         : {:.0} Pa", best_p.e_chest);
    println!("  Dermal Membrane : {:.0} Pa (t = 1.6 mm)", best_p.e_dermal);
    println!("  Rayleigh alpha_M: {:.3} 1/s", best_p.alpha_m);
    println!("  Rayleigh beta_K : {:.5} s", best_p.beta_k);
    println!("  Fascia Slip     : {:.3}", best_p.fascia_slip);
    println!("  Peak Slide      : {:.2} cm | Avg Inv Tets: {:.1}", final_r.peak_slide_cm, final_r.avg_inv_tets);
    println!("  Loss (140f/8it) : {:.4} (vs bonded baseline {:.4})", final_r.loss, prev_res.loss);
    println!(
        "  Abdomen Match   : sim RMS={:.2}cm (obs {:.2}cm), peak={:.2}cm (obs {:.2}cm), corr r={:.3}",
        final_r.abd_rms_sim_cm,
        final_r.abd_rms_obs_cm,
        final_r.abd_peak_sim_cm,
        final_r.abd_peak_obs_cm,
        final_r.abd_corr
    );
    println!(
        "  Chest Match     : sim RMS={:.2}cm (obs {:.2}cm), peak={:.2}cm (obs {:.2}cm), corr r={:.3}",
        final_r.chest_rms_sim_cm,
        final_r.chest_rms_obs_cm,
        final_r.chest_peak_sim_cm,
        final_r.chest_peak_obs_cm,
        final_r.chest_corr
    );

    Ok(())
}
