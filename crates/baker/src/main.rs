mod fbx;
mod obj;
mod tet;

use anyhow::Result;
use soft_core::BakedSoftBody;
use std::path::PathBuf;
use std::time::Instant;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let assets_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/home/qcode/houdini-test/assets"));
    let output_path = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("assets_baked.softbody"));
    let extra_fbx_dir = args
        .get(3)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data"));

    let base_obj = assets_dir.join("base-g8.obj");
    let fat_obj = assets_dir.join("fat-body-gen8.obj");
    let anim_fbx = assets_dir.join("Joyful Jump.fbx");

    // 1. Exact SubD-0 cage reconstruction from base-g8.obj + 1-to-1 fat-body-gen8.obj
    let subd0 = obj::load_subd0_pair(&base_obj, &fat_obj)?;

    // 2. Conformal volumetric tetrahedral shell (Dompierre et al. 1999)
    let shell = tet::build_tet_shell(&subd0);

    // 3. Binary FBX 7700 rig, skin weight transfer, and 30fps animation baking
    let mut fbx_data = fbx::load_fbx_rig_and_anim(
        &anim_fbx,
        &subd0.inner_positions,
        subd0.y_offset_meters,
    )?;
    if let Some(first) = fbx_data.animations.first_mut() {
        first.name = "Joyful Jump".to_string();
    }

    // 4. Scan extra FBX animations (e.g. ./data/*.fbx) and retarget onto Genesis 8 rig
    if extra_fbx_dir.is_dir() {
        let mut extra_paths: Vec<PathBuf> = std::fs::read_dir(&extra_fbx_dir)?
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("fbx"))
                    .unwrap_or(false)
            })
            .collect();
        extra_paths.sort();
        for extra_path in extra_paths {
            match fbx::load_extra_fbx_animation(
                &extra_path,
                &fbx_data.bones,
                subd0.y_offset_meters,
            ) {
                Ok(clip) => fbx_data.animations.push(clip),
                Err(e) => log::warn!("Skipping {:?}: {e}", extra_path),
            }
        }
    }

    let unpinned_outer = shell.is_pinned[subd0.num_surface_verts..]
        .iter()
        .filter(|&&p| !p)
        .count();

    let baked = BakedSoftBody {
        num_surface_verts: subd0.num_surface_verts,
        rest_positions: shell.rest_positions,
        is_pinned: shell.is_pinned,
        surface_thickness: subd0.surface_thickness,
        surface_regions: subd0.surface_regions,
        inner_rest_normals: subd0
            .inner_rest_normals
            .iter()
            .map(|n| n.to_array())
            .collect(),
        outer_triangles: shell.outer_triangles,
        inner_triangles: shell.inner_triangles,
        tets: shell.tets,
        tet_regions: shell.tet_regions,
        skin_weights: fbx_data.skin_weights,
        bones: fbx_data.bones,
        animations: fbx_data.animations,
    };

    log::info!("Saving baked asset to {:?}...", output_path);
    baked.save_to_file(&output_path)?;
    let file_size_mb = std::fs::metadata(&output_path)?.len() as f64 / (1024.0 * 1024.0);

    let num_frames = baked.animations.first().map(|c| c.frames.len()).unwrap_or(0);
    let fps = baked.animations.first().map(|c| c.fps).unwrap_or(30.0);

    println!("\n=== Soft-Tissue Human Bake Summary ===");
    println!(
        "Surface vertices (per layer): {} (total verts: {})",
        baked.num_surface_verts,
        baked.num_verts()
    );
    println!("Unpinned outer vertices:      {}", unpinned_outer);
    println!(
        "Exterior triangles (per layer): {}",
        baked.outer_triangles.len()
    );
    println!(
        "Tetrahedra:                   {} (skipped degenerate: {}, pushed outer verts: {})",
        baked.tets.len(),
        shell.skipped_degenerate_tets,
        shell.pushed_outer_verts
    );
    println!(
        "Tet volume range:             [{:.3e}, {:.3e}] m^3",
        shell.min_tet_volume, shell.max_tet_volume
    );
    println!("FBX bones (LimbNode):         {}", baked.bones.len());
    println!("Animations ({}):", baked.animations.len());
    for (idx, clip) in baked.animations.iter().enumerate() {
        println!(
            "  [{idx}] {:24} {} frames @ {:.1} fps ({:.2} s)",
            clip.name,
            clip.frames.len(),
            clip.fps,
            (clip.frames.len() as f32) / clip.fps.max(1.0)
        );
    }
    println!(
        "Skin-weight match error:      avg = {:.3} mm, max = {:.3} mm",
        fbx_data.avg_weight_match_mm, fbx_data.max_weight_match_mm
    );
    println!(
        "Output file:                  {:?} ({:.2} MB) in {:.2} s",
        output_path,
        file_size_mb,
        t0.elapsed().as_secs_f32()
    );

    Ok(())
}
