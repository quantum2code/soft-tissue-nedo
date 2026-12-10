use anyhow::Result;
use soft_core::{BakedSoftBody, CapturePreset};
use soft_sim::{SimConfig, SoftTissueSim, SolverKind};
use std::sync::Arc;

fn main() -> Result<()> {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "assets_baked.softbody".to_string());
    let model = Arc::new(BakedSoftBody::load_from_file(&model_path)?);
    println!(
        "Loaded `{}`: {} verts ({} unpinned), {} tets, {} outer tris",
        model_path,
        model.num_verts(),
        model.is_pinned.iter().filter(|&&p| !p).count(),
        model.tets.len(),
        model.outer_triangles.len()
    );

    // 1. Plain VBD vs Chebyshev-Accelerated VBD on Joyful Jump (30 frames @ 60 Hz)
    println!("\n=== VBD Acceleration Benchmark (Joyful Jump, 30 frames, K=8, Kim2017Dyna) ===");
    println!(
        "{:<24} | {:>10} | {:>12} | {:>10} | {:>8} | {:>6}",
        "Mode", "Avg E", "Avg ||grad||", "Peak cm", "Avg ms", "Inv"
    );
    println!("{}", "-".repeat(84));

    for (label, rho, adaptive) in [
        ("Plain VBD (rho=0.0)", 0.0f32, false),
        ("Chebyshev VBD (rho=0.80)", 0.80f32, true),
        ("Chebyshev VBD (rho=0.85)", 0.85f32, true),
    ] {
        let mut sim = SoftTissueSim::new(model.clone());
        let cfg = SimConfig {
            solver: SolverKind::Vbd,
            preset: CapturePreset::Kim2017Dyna,
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 8,
            chebyshev_rho: rho,
            adaptive_init: adaptive,
            gravity_preload_compensation: true,
            ..Default::default()
        };

        let mut sum_e = 0.0f64;
        let mut sum_g = 0.0f64;
        let mut sum_ms = 0.0f64;
        let mut peak_disp = 0.0f32;
        let mut max_inv = 0usize;
        let n_frames = 30;
        for f in 0..n_frames {
            let t = (f as f32) * cfg.dt;
            let mats = model.sample_skin_matrices(0, t);
            let m = sim.step(&mats, &cfg);
            sum_e += m.incremental_potential as f64;
            sum_g += m.gradient_norm as f64;
            sum_ms += m.step_ms as f64;
            peak_disp = peak_disp.max(m.max_displacement_cm);
            max_inv = max_inv.max(m.inverted_tets);
        }
        println!(
            "{:<24} | {:>10.4} | {:>12.4} | {:>10.2} | {:>8.2} | {:>6}",
            label,
            sum_e / n_frames as f64,
            sum_g / n_frames as f64,
            peak_disp,
            sum_ms / n_frames as f64,
            max_inv
        );
    }

    // 2. Compare all 4 Real-Capture Presets on Joyful Jump
    println!("\n=== Real-Capture Material Presets (Joyful Jump, 45 frames, Chebyshev VBD K=8) ===");
    println!(
        "{:<26} | {:>10} | {:>10} | {:>10} | {:>8} | {:>6}",
        "Preset", "Peak cm", "Peak Str", "Avg ||g||", "Avg ms", "Inv"
    );
    println!("{}", "-".repeat(86));

    for preset in CapturePreset::ALL {
        let mut sim = SoftTissueSim::new(model.clone());
        let cfg = SimConfig {
            solver: SolverKind::Vbd,
            preset,
            dt: 1.0 / 60.0,
            substeps: 2,
            iterations: 8,
            chebyshev_rho: 0.85,
            adaptive_init: true,
            gravity_preload_compensation: true,
            ..Default::default()
        };

        let mut peak_disp = 0.0f32;
        let mut peak_strain = 0.0f32;
        let mut sum_g = 0.0f64;
        let mut sum_ms = 0.0f64;
        let mut max_inv = 0usize;
        let n_frames = 45;
        for f in 0..n_frames {
            let t = (f as f32) * cfg.dt;
            let mats = model.sample_skin_matrices(0, t);
            let m = sim.step(&mats, &cfg);
            peak_disp = peak_disp.max(m.max_displacement_cm);
            peak_strain = peak_strain.max(m.max_strain);
            sum_g += m.gradient_norm as f64;
            sum_ms += m.step_ms as f64;
            max_inv = max_inv.max(m.inverted_tets);
        }
        println!(
            "{:<26} | {:>10.2} | {:>10.3} | {:>10.4} | {:>8.2} | {:>6}",
            preset.label(),
            peak_disp,
            peak_strain,
            sum_g / n_frames as f64,
            sum_ms / n_frames as f64,
            max_inv
        );
    }

    Ok(())
}
