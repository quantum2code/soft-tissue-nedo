use anyhow::{bail, Context, Result};
use glam::Vec3;
use soft_core::AnatomicalRegion;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct SubD0Quad {
    pub verts: [u32; 4],
    pub group: String,
    pub region: AnatomicalRegion,
    pub is_internal_mouth: bool,
}

#[derive(Debug)]
pub struct SubD0Mesh {
    pub num_surface_verts: usize,
    /// Inner core rest positions in meters, Y-up, shifted so min Y == 0.0.
    pub inner_positions: Vec<Vec3>,
    /// Raw outer skin rest positions in meters, Y-up, shifted by the same Y offset.
    pub outer_positions_raw: Vec<Vec3>,
    /// Outward unit normals on the inner core.
    pub inner_rest_normals: Vec<Vec3>,
    /// True tissue thickness `|outer - inner|` in meters.
    pub surface_thickness: Vec<f32>,
    /// Anatomical region per surface vertex.
    pub surface_regions: Vec<AnatomicalRegion>,
    /// Whether an outer surface vertex should be pinned (rigid/non-soft or thin < 4mm).
    pub outer_is_pinned: Vec<bool>,
    /// Exact SubD-0 quads (16,368 quads).
    pub quads: Vec<SubD0Quad>,
    /// The Y shift (in meters) subtracted from cm*0.01 coordinates so min_y == 0.0.
    pub y_offset_meters: f32,
}

/// Returns true for internal mouth cavity groups that should be excluded from
/// exterior skin rendering and dynamic tetrahedralization.
fn is_internal_mouth_group(group: &str) -> bool {
    let lower = group.to_lowercase();
    lower == "tongue" || lower == "lowerjaw" || lower == "upperjaw"
}

/// Returns true for rigid/extremity groups whose outer skin vertices are pinned.
fn is_pinned_group(group: &str) -> bool {
    let lower = group.to_lowercase();
    lower == "tongue"
        || lower == "lowerjaw"
        || lower == "upperjaw"
        || lower == "leye"
        || lower == "reye"
        || lower == "head"
        || lower == "neckupper"
        || lower.contains("hand")
        || lower.contains("foot")
        || lower.contains("toe")
        || lower.contains("thumb")
        || lower.contains("index")
        || lower.contains("mid")
        || lower.contains("ring")
        || lower.contains("pinky")
        || lower.contains("finger")
}

/// Parse only the first `max_verts` `v x y z` lines from an OBJ file (or all if `max_verts` is None).
pub fn read_obj_vertices<P: AsRef<Path>>(path: P, max_verts: Option<usize>) -> Result<Vec<Vec3>> {
    let file = File::open(path.as_ref())
        .with_context(|| format!("Failed to open OBJ {:?}", path.as_ref()))?;
    let reader = BufReader::with_capacity(1 << 20, file);
    let mut verts = Vec::with_capacity(max_verts.unwrap_or(65_806));

    for line in reader.lines() {
        let line = line?;
        if let Some(rest) = line.strip_prefix("v ") {
            let mut it = rest.split_ascii_whitespace();
            let x: f32 = it.next().context("missing x")?.parse()?;
            let y: f32 = it.next().context("missing y")?.parse()?;
            let z: f32 = it.next().context("missing z")?.parse()?;
            verts.push(Vec3::new(x, y, z));
            if let Some(limit) = max_verts {
                if verts.len() >= limit {
                    break;
                }
            }
        }
    }
    Ok(verts)
}

/// Parse vertices and quad faces (with group names) from `base-g8.obj`.
fn read_base_obj<P: AsRef<Path>>(path: P) -> Result<(Vec<Vec3>, Vec<([u32; 4], String)>)> {
    let file = File::open(path.as_ref())
        .with_context(|| format!("Failed to open base OBJ {:?}", path.as_ref()))?;
    let reader = BufReader::with_capacity(1 << 20, file);

    let mut verts = Vec::with_capacity(65_806);
    let mut quads = Vec::with_capacity(65_472);
    let mut current_group = String::from("default");

    for line in reader.lines() {
        let line = line?;
        if let Some(rest) = line.strip_prefix("v ") {
            let mut it = rest.split_ascii_whitespace();
            let x: f32 = it.next().context("missing x")?.parse()?;
            let y: f32 = it.next().context("missing y")?.parse()?;
            let z: f32 = it.next().context("missing z")?.parse()?;
            verts.push(Vec3::new(x, y, z));
        } else if let Some(rest) = line.strip_prefix("g ") {
            current_group = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("f ") {
            let mut idx = [0u32; 4];
            let mut count = 0usize;
            for tok in rest.split_ascii_whitespace() {
                if count >= 4 {
                    bail!("Encountered non-quad face in base OBJ: {}", line);
                }
                let v_str = tok.split('/').next().unwrap_or(tok);
                let v_1based: i64 = v_str.parse()?;
                let v_0based = if v_1based > 0 {
                    (v_1based - 1) as u32
                } else {
                    (verts.len() as i64 + v_1based) as u32
                };
                idx[count] = v_0based;
                count += 1;
            }
            if count != 4 {
                bail!("Expected quad face (4 verts), got {} in: {}", count, line);
            }
            quads.push((idx, current_group.clone()));
        }
    }

    Ok((verts, quads))
}

/// Reconstruct the exact SubD-0 quad from 4 consecutive SubD-1 sub-quads.
fn reconstruct_subd0_quad(sub: &[[u32; 4]; 4]) -> Result<[u32; 4]> {
    // Find the unique vertex shared by all 4 sub-quads (the face center vertex).
    let mut center = None;
    for &v in &sub[0] {
        if sub[1].contains(&v) && sub[2].contains(&v) && sub[3].contains(&v) {
            center = Some(v);
            break;
        }
    }
    let c = center.context("Failed to find shared center vertex among 4 consecutive sub-quads")?;

    // For each sub-quad, locate `c` at position k:
    // - corner vertex is at (k + 2) % 4
    // - outgoing edge midpoint (CCW from corner) is at (k + 3) % 4
    // - incoming edge midpoint (CCW into corner) is at (k + 1) % 4
    let mut info = [(0u32, 0u32, 0u32); 4]; // (corner, in_mid, out_mid)
    for (i, q) in sub.iter().enumerate() {
        let k = q.iter().position(|&v| v == c).unwrap();
        let corner = q[(k + 2) % 4];
        let in_mid = q[(k + 1) % 4];
        let out_mid = q[(k + 3) % 4];
        info[i] = (corner, in_mid, out_mid);
    }

    // Chain the 4 corners in CCW order starting from sub-quad 0.
    let mut ordered = [0u32; 4];
    let mut cur = 0usize;
    let mut used = [false; 4];
    for slot in 0..4 {
        ordered[slot] = info[cur].0;
        used[cur] = true;
        if slot < 3 {
            let next_mid = info[cur].2;
            let next = (0..4)
                .find(|&j| !used[j] && info[j].1 == next_mid)
                .context("Failed to chain SubD-0 quad corners in CCW order")?;
            cur = next;
        }
    }
    Ok(ordered)
}

pub fn load_subd0_pair<P: AsRef<Path>>(base_obj: P, fat_obj: P) -> Result<SubD0Mesh> {
    log::info!("Reading base OBJ: {:?}", base_obj.as_ref());
    let (base_verts, base_quads) = read_base_obj(&base_obj)?;
    log::info!(
        "Loaded base OBJ: {} verts, {} SubD-1 quads",
        base_verts.len(),
        base_quads.len()
    );

    if base_quads.len() % 4 != 0 {
        bail!(
            "base-g8.obj quad count ({}) is not divisible by 4",
            base_quads.len()
        );
    }

    let num_subd0_quads = base_quads.len() / 4;
    let mut quads = Vec::with_capacity(num_subd0_quads);
    let mut max_corner_idx = 0u32;

    for i in 0..num_subd0_quads {
        let sub = [
            base_quads[4 * i].0,
            base_quads[4 * i + 1].0,
            base_quads[4 * i + 2].0,
            base_quads[4 * i + 3].0,
        ];
        let corners = reconstruct_subd0_quad(&sub)
            .with_context(|| format!("Failed reconstructing SubD-0 quad {}", i))?;
        for &v in &corners {
            max_corner_idx = max_corner_idx.max(v);
        }
        let group = base_quads[4 * i].1.clone();
        let region = AnatomicalRegion::from_group_name(&group);
        let is_internal_mouth = is_internal_mouth_group(&group);
        quads.push(SubD0Quad {
            verts: corners,
            group,
            region,
            is_internal_mouth,
        });
    }

    let num_surface_verts = (max_corner_idx as usize) + 1;
    log::info!(
        "Reconstructed SubD-0 cage: {} quads, {} surface vertices (0..{})",
        quads.len(),
        num_surface_verts,
        num_surface_verts
    );

    log::info!(
        "Reading first {} vertices from fat OBJ: {:?}",
        num_surface_verts,
        fat_obj.as_ref()
    );
    let fat_verts = read_obj_vertices(&fat_obj, Some(num_surface_verts))?;
    if fat_verts.len() < num_surface_verts {
        bail!(
            "fat-body-gen8.obj has only {} verts, expected at least {}",
            fat_verts.len(),
            num_surface_verts
        );
    }

    // Convert cm -> meters (* 0.01) and shift Y so lowest vertex sits at y = 0.0.
    const CM_TO_M: f32 = 0.01;
    let mut min_y = f32::INFINITY;
    for i in 0..num_surface_verts {
        min_y = min_y.min(base_verts[i].y * CM_TO_M);
        min_y = min_y.min(fat_verts[i].y * CM_TO_M);
    }
    let y_offset_meters = min_y;

    let mut inner_positions = Vec::with_capacity(num_surface_verts);
    let mut outer_positions_raw = Vec::with_capacity(num_surface_verts);
    let mut surface_thickness = Vec::with_capacity(num_surface_verts);

    for i in 0..num_surface_verts {
        let p_in = Vec3::new(
            base_verts[i].x * CM_TO_M,
            base_verts[i].y * CM_TO_M - y_offset_meters,
            base_verts[i].z * CM_TO_M,
        );
        let p_out = Vec3::new(
            fat_verts[i].x * CM_TO_M,
            fat_verts[i].y * CM_TO_M - y_offset_meters,
            fat_verts[i].z * CM_TO_M,
        );
        surface_thickness.push((p_out - p_in).length());
        inner_positions.push(p_in);
        outer_positions_raw.push(p_out);
    }

    // Compute smooth area-weighted outward rest normals on the inner core.
    let mut normal_accum = vec![Vec3::ZERO; num_surface_verts];
    for q in &quads {
        if q.is_internal_mouth {
            continue;
        }
        let [a, b, c, d] = q.verts.map(|x| x as usize);
        let n1 = (inner_positions[b] - inner_positions[a])
            .cross(inner_positions[c] - inner_positions[a]);
        let n2 = (inner_positions[c] - inner_positions[a])
            .cross(inner_positions[d] - inner_positions[a]);
        normal_accum[a] += n1 + n2;
        normal_accum[b] += n1;
        normal_accum[c] += n1 + n2;
        normal_accum[d] += n2;
    }
    // Also accumulate internal mouth quads for vertices that only belong to mouth quads
    for q in &quads {
        if !q.is_internal_mouth {
            continue;
        }
        let [a, b, c, d] = q.verts.map(|x| x as usize);
        let n1 = (inner_positions[b] - inner_positions[a])
            .cross(inner_positions[c] - inner_positions[a]);
        let n2 = (inner_positions[c] - inner_positions[a])
            .cross(inner_positions[d] - inner_positions[a]);
        for &v in &[a, b, c, d] {
            if normal_accum[v].length_squared() < 1e-12 {
                normal_accum[v] += n1 + n2;
            }
        }
    }

    let inner_rest_normals: Vec<Vec3> = normal_accum
        .into_iter()
        .map(|n| {
            let len = n.length();
            if len > 1e-10 {
                n / len
            } else {
                Vec3::Y
            }
        })
        .collect();

    // Assign anatomical region per surface vertex and determine pin mask.
    // A vertex is pinned if ANY incident quad belongs to a pinned group, OR
    // if it has no non-mouth quads, OR if `surface_thickness[v] < 0.004` m (4mm).
    let mut surface_regions = vec![AnatomicalRegion::Other; num_surface_verts];
    let mut has_exterior_quad = vec![false; num_surface_verts];
    let mut in_pinned_group = vec![false; num_surface_verts];

    for q in &quads {
        let pinned_g = is_pinned_group(&q.group);
        for &v in &q.verts {
            let vi = v as usize;
            if !q.is_internal_mouth {
                has_exterior_quad[vi] = true;
                // Prefer non-Other exterior region
                if surface_regions[vi] == AnatomicalRegion::Other || !pinned_g {
                    surface_regions[vi] = q.region;
                }
            } else if surface_regions[vi] == AnatomicalRegion::Other {
                surface_regions[vi] = q.region;
            }
            if pinned_g {
                in_pinned_group[vi] = true;
            }
        }
    }

    let mut outer_is_pinned = vec![false; num_surface_verts];
    for i in 0..num_surface_verts {
        if !has_exterior_quad[i] || in_pinned_group[i] || surface_thickness[i] < 0.004 {
            outer_is_pinned[i] = true;
        }
    }

    let unpinned_count = outer_is_pinned.iter().filter(|&&p| !p).count();
    let max_thick = surface_thickness.iter().cloned().fold(0.0f32, f32::max);
    let avg_thick: f32 = surface_thickness.iter().sum::<f32>() / (num_surface_verts as f32);
    log::info!(
        "Surface stats: {} verts, {} unpinned outer verts, thickness avg={:.1}mm max={:.1}mm, y_offset={:.4}m",
        num_surface_verts,
        unpinned_count,
        avg_thick * 1000.0,
        max_thick * 1000.0,
        y_offset_meters
    );

    Ok(SubD0Mesh {
        num_surface_verts,
        inner_positions,
        outer_positions_raw,
        inner_rest_normals,
        surface_thickness,
        surface_regions,
        outer_is_pinned,
        quads,
        y_offset_meters,
    })
}
