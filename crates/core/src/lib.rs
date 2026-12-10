use anyhow::Result;
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

/// Anatomical region classification following Kim et al. (SIGGRAPH 2017)
/// for spatially varying soft-tissue stiffness and damping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AnatomicalRegion {
    Abdomen = 0,
    Chest = 1,
    HipGlute = 2,
    Thigh = 3,
    UpperArm = 4,
    Forearm = 5,
    Shin = 6,
    HeadNeck = 7,
    HandFoot = 8,
    Other = 9,
}

impl AnatomicalRegion {
    pub fn from_group_name(name: &str) -> Self {
        let lower = name.to_lowercase();
        if lower.contains("abdomen") {
            Self::Abdomen
        } else if lower.contains("chest") || lower.contains("pectoral") || lower.contains("collar") {
            Self::Chest
        } else if lower.contains("hip") || lower.contains("pelvis") {
            Self::HipGlute
        } else if lower.contains("thigh") {
            Self::Thigh
        } else if lower.contains("shldr") || lower.contains("shoulder") || lower.contains("upperarm") {
            Self::UpperArm
        } else if lower.contains("forearm") {
            Self::Forearm
        } else if lower.contains("shin") {
            Self::Shin
        } else if lower.contains("head")
            || lower.contains("neck")
            || lower.contains("jaw")
            || lower.contains("eye")
            || lower.contains("tongue")
            || lower.contains("ear")
        {
            Self::HeadNeck
        } else if lower.contains("hand")
            || lower.contains("foot")
            || lower.contains("toe")
            || lower.contains("thumb")
            || lower.contains("index")
            || lower.contains("mid")
            || lower.contains("ring")
            || lower.contains("pinky")
            || lower.contains("carpal")
            || lower.contains("metatarsal")
        {
            Self::HandFoot
        } else {
            Self::Other
        }
    }

    /// Default Young's modulus (Pa) and Poisson's ratio per anatomical region,
    /// calibrated to Kim et al. (SIGGRAPH 2017) fitted on MPI-IS Dyna 4D scans.
    pub fn default_material(self) -> MaterialParams {
        CapturePreset::Kim2017Dyna.material_for(self)
    }
}

/// Dermal skin membrane + mass-proportional Rayleigh damping parameters
/// representing the stiffer collagen-rich dermis floating over subcutaneous adipose tissue.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DermalMembraneParams {
    /// Effective dermal membrane Young's modulus (Pa), typically 18–80 kPa at low strain.
    pub youngs_modulus: f32,
    /// Effective dermal thickness (meters), typically 1.4–2.0 mm.
    pub thickness: f32,
    /// Mass-proportional Rayleigh damping alpha_M (1/s) controlling low-frequency oscillation decay.
    pub mass_damping: f32,
    /// Compression resistance ratio relative to tension (0.0–1.0; ~0.25 models skin wrinkling).
    pub compression_ratio: f32,
}

/// Literature-calibrated & DFAUST-fitted human soft-tissue material presets grounded in
/// real 4D captures (MPI-IS DFAUST / Dyna / Kim et al. SIGGRAPH 2017) and in-vivo biomechanics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum CapturePreset {
    /// Directly calibrated against MPI-IS DFAUST 60 fps 4D registrations (`50004_jiggle_on_toes`)
    /// with sliding superficial fascia enabled:
    /// E_abd = 556 Pa, E_chest = 3.60 kPa, dermis = 25.5 kPa (1.6 mm), alpha_M = 1.30, beta_K = 0.00093, slip = 0.20.
    #[default]
    DfaustCalibrated,
    /// Kim et al. (SIGGRAPH 2017) "Data-Driven Physics for Human Soft Tissue Animation"
    /// fitted to MPI-IS Dyna 4D body scans: E in [1.0, 7.0] kPa, nu = 0.38.
    Kim2017Dyna,
    /// In-vivo human subcutaneous adipose (1.5–4.5 kPa, nu = 0.45, rho = 920 kg/m^3)
    /// coupled with a stiffer dermal skin membrane (60 kPa, 1.8 mm; Alkhouli / Hendriks).
    BiomechAdiposeDermis,
    /// Pons-Moll et al. (2015) Dyna high-BMI soft-tissue regime: softer adipose (1.1–2.8 kPa),
    /// lighter dermal tension, and lower damping for pronounced inertial jiggle.
    DynaHighBmi,
    /// Active/tensed athletic muscle & tissue (6.0–18.0 kPa, rho = 1050 kg/m^3, higher damping).
    AthleticTensed,
}

impl CapturePreset {
    pub const ALL: [Self; 5] = [
        Self::DfaustCalibrated,
        Self::Kim2017Dyna,
        Self::BiomechAdiposeDermis,
        Self::DynaHighBmi,
        Self::AthleticTensed,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DfaustCalibrated => "DFAUST 4D Calibrated (50004)",
            Self::Kim2017Dyna => "Kim et al. 2017 (Dyna 4D)",
            Self::BiomechAdiposeDermis => "In-Vivo Adipose + Dermis",
            Self::DynaHighBmi => "Dyna High-BMI Soft",
            Self::AthleticTensed => "Athletic / Tensed Muscle",
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            Self::DfaustCalibrated => "E_abd=0.56 kPa, E_ch=3.6 kPa, dermis=25.5 kPa, slip=0.20 (DFAUST+fascia)",
            Self::Kim2017Dyna => "E=1.8-7.0 kPa, nu=0.38, dermis=25 kPa (SIGGRAPH 2017 Dyna fit)",
            Self::BiomechAdiposeDermis => "E=1.5-4.5 kPa, nu=0.45, dermis=60 kPa (in-vivo biomechanics)",
            Self::DynaHighBmi => "E=1.1-2.8 kPa, nu=0.42, dermis=18 kPa (high-BMI inertia)",
            Self::AthleticTensed => "E=6.0-18 kPa, nu=0.42, dermis=55 kPa (tensed muscle)",
        }
    }

    pub fn default_fascia_slip(self) -> f32 {
        match self {
            Self::DfaustCalibrated => 0.20,
            Self::Kim2017Dyna => 0.30,
            Self::BiomechAdiposeDermis => 0.35,
            Self::DynaHighBmi => 0.45,
            Self::AthleticTensed => 0.15,
        }
    }

    pub fn dermal_membrane(self) -> DermalMembraneParams {
        match self {
            Self::DfaustCalibrated => DermalMembraneParams {
                youngs_modulus: 25_466.0,
                thickness: 0.0016,
                mass_damping: 1.30,
                compression_ratio: 0.22,
            },
            Self::Kim2017Dyna => DermalMembraneParams {
                youngs_modulus: 25_000.0,
                thickness: 0.0015,
                mass_damping: 1.2,
                compression_ratio: 0.25,
            },
            Self::BiomechAdiposeDermis => DermalMembraneParams {
                youngs_modulus: 60_000.0,
                thickness: 0.0018,
                mass_damping: 1.4,
                compression_ratio: 0.20,
            },
            Self::DynaHighBmi => DermalMembraneParams {
                youngs_modulus: 18_000.0,
                thickness: 0.0014,
                mass_damping: 0.85,
                compression_ratio: 0.25,
            },
            Self::AthleticTensed => DermalMembraneParams {
                youngs_modulus: 55_000.0,
                thickness: 0.0018,
                mass_damping: 2.2,
                compression_ratio: 0.35,
            },
        }
    }

    pub fn material_for(self, region: AnatomicalRegion) -> MaterialParams {
        match self {
            Self::DfaustCalibrated => {
                let e = match region {
                    AnatomicalRegion::Abdomen => 556.0,
                    AnatomicalRegion::Chest => 3_600.0,
                    AnatomicalRegion::HipGlute => 1_150.0,
                    AnatomicalRegion::Thigh => 1_700.0,
                    AnatomicalRegion::UpperArm => 3_100.0,
                    AnatomicalRegion::Forearm | AnatomicalRegion::Shin => 5_500.0,
                    AnatomicalRegion::HeadNeck
                    | AnatomicalRegion::HandFoot
                    | AnatomicalRegion::Other => 7_000.0,
                };
                MaterialParams {
                    youngs_modulus: e,
                    poissons_ratio: 0.40,
                    density: 930.0,
                    rayleigh_damping: 0.00093,
                }
            }
            Self::Kim2017Dyna => {
                let e = match region {
                    AnatomicalRegion::Abdomen => 1_800.0,
                    AnatomicalRegion::Chest => 2_000.0,
                    AnatomicalRegion::HipGlute => 2_400.0,
                    AnatomicalRegion::Thigh => 3_200.0,
                    AnatomicalRegion::UpperArm => 3_800.0,
                    AnatomicalRegion::Forearm | AnatomicalRegion::Shin => 5_500.0,
                    AnatomicalRegion::HeadNeck
                    | AnatomicalRegion::HandFoot
                    | AnatomicalRegion::Other => 7_000.0,
                };
                MaterialParams {
                    youngs_modulus: e,
                    poissons_ratio: 0.38,
                    density: 930.0,
                    rayleigh_damping: 0.004,
                }
            }
            Self::BiomechAdiposeDermis => {
                let e = match region {
                    AnatomicalRegion::Abdomen => 1_500.0,
                    AnatomicalRegion::Chest => 1_800.0,
                    AnatomicalRegion::HipGlute => 2_200.0,
                    AnatomicalRegion::Thigh => 2_800.0,
                    AnatomicalRegion::UpperArm => 3_400.0,
                    AnatomicalRegion::Forearm | AnatomicalRegion::Shin => 4_500.0,
                    AnatomicalRegion::HeadNeck
                    | AnatomicalRegion::HandFoot
                    | AnatomicalRegion::Other => 8_000.0,
                };
                MaterialParams {
                    youngs_modulus: e,
                    poissons_ratio: 0.45,
                    density: 920.0,
                    rayleigh_damping: 0.005,
                }
            }
            Self::DynaHighBmi => {
                let e = match region {
                    AnatomicalRegion::Abdomen => 1_100.0,
                    AnatomicalRegion::Chest => 1_300.0,
                    AnatomicalRegion::HipGlute => 1_600.0,
                    AnatomicalRegion::Thigh => 2_000.0,
                    AnatomicalRegion::UpperArm => 2_400.0,
                    AnatomicalRegion::Forearm | AnatomicalRegion::Shin => 3_600.0,
                    AnatomicalRegion::HeadNeck
                    | AnatomicalRegion::HandFoot
                    | AnatomicalRegion::Other => 5_500.0,
                };
                MaterialParams {
                    youngs_modulus: e,
                    poissons_ratio: 0.42,
                    density: 910.0,
                    rayleigh_damping: 0.003,
                }
            }
            Self::AthleticTensed => {
                let e = match region {
                    AnatomicalRegion::Abdomen => 6_000.0,
                    AnatomicalRegion::Chest => 7_500.0,
                    AnatomicalRegion::HipGlute => 9_000.0,
                    AnatomicalRegion::Thigh => 11_000.0,
                    AnatomicalRegion::UpperArm => 12_500.0,
                    AnatomicalRegion::Forearm | AnatomicalRegion::Shin => 15_000.0,
                    AnatomicalRegion::HeadNeck
                    | AnatomicalRegion::HandFoot
                    | AnatomicalRegion::Other => 18_000.0,
                };
                MaterialParams {
                    youngs_modulus: e,
                    poissons_ratio: 0.42,
                    density: 1050.0,
                    rayleigh_damping: 0.006,
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MaterialParams {
    /// Young's modulus E in Pascals (N/m^2)
    pub youngs_modulus: f32,
    /// Poisson's ratio nu in [0, 0.49]
    pub poissons_ratio: f32,
    /// Mass density rho in kg/m^3
    pub density: f32,
    /// Stiffness-proportional Rayleigh damping coefficient
    pub rayleigh_damping: f32,
}

impl MaterialParams {
    /// Lamé parameters (mu, lambda) for Stable Neo-Hookean elasticity.
    pub fn lame(&self, stiffness_scale: f32) -> (f32, f32) {
        let e = (self.youngs_modulus * stiffness_scale).max(500.0);
        let nu = self.poissons_ratio.clamp(0.05, 0.485);
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        (mu, lambda)
    }
}

/// Up to 4 bone influences per vertex for Linear Blend Skinning (LBS).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct SkinWeight {
    pub bones: [u16; 4],
    pub weights: [f32; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    pub parent: Option<usize>,
    /// Local rest transform relative to parent
    pub rest_local: [f32; 16],
    /// Inverse bind-pose world matrix (maps mesh rest space -> bone local space)
    pub inv_bind_world: [f32; 16],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimationFrame {
    /// World-space bone skinning matrices: `world_pose * inv_bind_world` per bone,
    /// already in simulation meters (Y-up, feet at y ~= 0).
    pub skin_matrices: Vec<[f32; 16]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimationClip {
    pub name: String,
    pub fps: f32,
    pub frames: Vec<AnimationFrame>,
}

/// Complete baked layered volumetric soft-tissue human model.
///
/// Vertex layout in `rest_positions` (all coordinates in **meters**, Y-up):
/// - `[0 .. num_surface_verts)`: **Inner core** vertices (`base-g8.obj` SubD-0 cage).
///   These are kinematically driven by skeletal LBS.
/// - `[num_surface_verts .. 2 * num_surface_verts)`: **Outer skin** vertices (`fat-body-gen8.obj` SubD-0 cage).
///   Outer vertices with `is_pinned[v] == false` are simulated dynamically by FEM / VBD / NeDO.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BakedSoftBody {
    /// Number of vertices on each surface layer (inner core and outer skin have 1-to-1 correspondence).
    pub num_surface_verts: usize,
    /// Rest-pose 3D positions in meters (length = `2 * num_surface_verts`).
    pub rest_positions: Vec<[f32; 3]>,
    /// True for all inner-core vertices and for ultra-thin/rigid outer vertices (e.g., head/hands/feet).
    pub is_pinned: Vec<bool>,
    /// Tissue thickness (meters) per surface vertex (`|outer - inner|`).
    pub surface_thickness: Vec<f32>,
    /// Anatomical region per surface vertex.
    pub surface_regions: Vec<AnatomicalRegion>,
    /// Outward rest-pose surface normals on the inner core (length = `num_surface_verts`).
    pub inner_rest_normals: Vec<[f32; 3]>,
    /// Outer skin triangle indices (indexing into `[num_surface_verts .. 2 * num_surface_verts)`).
    pub outer_triangles: Vec<[u32; 3]>,
    /// Inner core triangle indices (indexing into `[0 .. num_surface_verts)`).
    pub inner_triangles: Vec<[u32; 3]>,
    /// Volumetric tetrahedral elements (indices into `rest_positions`), positively oriented.
    pub tets: Vec<[u32; 4]>,
    /// Anatomical region per tetrahedron.
    pub tet_regions: Vec<AnatomicalRegion>,
    /// Skinning weights per vertex (length = `2 * num_surface_verts`).
    /// Outer vertices inherit their paired inner vertex's weights for kinematic target/rigid comparison.
    pub skin_weights: Vec<SkinWeight>,
    /// Skeleton hierarchy from `Joyful Jump.fbx`.
    pub bones: Vec<Bone>,
    /// Baked animation clips (e.g., `Joyful Jump`).
    pub animations: Vec<AnimationClip>,
}

impl BakedSoftBody {
    pub fn num_verts(&self) -> usize {
        self.rest_positions.len()
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        bincode::serialize_into(writer, self)?;
        Ok(())
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let data = bincode::deserialize_from(reader)?;
        Ok(data)
    }

    /// Evaluate interpolated bone skinning matrices at time `t_sec` (looping).
    pub fn sample_skin_matrices(&self, clip_idx: usize, t_sec: f32) -> Vec<Mat4> {
        let Some(clip) = self.animations.get(clip_idx) else {
            return vec![Mat4::IDENTITY; self.bones.len().max(1)];
        };
        if clip.frames.is_empty() {
            return vec![Mat4::IDENTITY; self.bones.len().max(1)];
        }
        let n = clip.frames.len();
        if n == 1 {
            return clip.frames[0]
                .skin_matrices
                .iter()
                .map(|m| Mat4::from_cols_array(m))
                .collect();
        }
        let duration = (n as f32) / clip.fps.max(1.0);
        let t_wrapped = t_sec.rem_euclid(duration);
        let f_pos = t_wrapped * clip.fps.max(1.0);
        let i0 = (f_pos.floor() as usize) % n;
        let i1 = (i0 + 1) % n;
        let alpha = f_pos.fract();

        let f0 = &clip.frames[i0].skin_matrices;
        let f1 = &clip.frames[i1].skin_matrices;
        f0.iter()
            .zip(f1.iter())
            .enumerate()
            .map(|(b_idx, (m0, m1))| {
                let a = Mat4::from_cols_array(m0);
                let b = Mat4::from_cols_array(m1);
                // Interpolate in bone world-pose space (around each bone's true joint pivot!)
                // rather than directly on composite `world_pose * inv_bind_world`, which causes
                // severe chord-vs-arc lever-arm elongation on rapidly rotating extremities (fingers).
                if let Some(bone) = self.bones.get(b_idx) {
                    let inv_bind = Mat4::from_cols_array(&bone.inv_bind_world);
                    let bind_world = inv_bind.inverse();
                    if bind_world.is_finite() {
                        let w0 = a * bind_world;
                        let w1 = b * bind_world;
                        let (s0, r0, t0) = w0.to_scale_rotation_translation();
                        let (s1, r1, t1) = w1.to_scale_rotation_translation();
                        let s = s0.lerp(s1, alpha);
                        let r = r0.slerp(if r0.dot(r1) < 0.0 { -r1 } else { r1 }, alpha);
                        let t = t0.lerp(t1, alpha);
                        if r.is_finite() && t.is_finite() && s.is_finite() {
                            let w_interp = Mat4::from_scale_rotation_translation(s, r, t);
                            return w_interp * inv_bind;
                        }
                    }
                }
                Mat4::from_cols(
                    a.x_axis.lerp(b.x_axis, alpha),
                    a.y_axis.lerp(b.y_axis, alpha),
                    a.z_axis.lerp(b.z_axis, alpha),
                    a.w_axis.lerp(b.w_axis, alpha),
                )
            })
            .collect()
    }

    /// Compute LBS-skinned position of vertex `v` given bone skinning matrices.
    #[inline]
    pub fn skin_vertex(&self, v: usize, skin_mats: &[Mat4]) -> Vec3 {
        let p = Vec3::from_array(self.rest_positions[v]);
        if skin_mats.is_empty() {
            return p;
        }
        let sw = self.skin_weights[v];
        let mut out = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        for k in 0..4 {
            let w = sw.weights[k];
            if w > 1e-6 {
                let b = sw.bones[k] as usize;
                if b < skin_mats.len() {
                    out += skin_mats[b].transform_point3(p) * w;
                    w_sum += w;
                }
            }
        }
        if w_sum > 1e-6 {
            out / w_sum
        } else {
            p
        }
    }

    /// Compute LBS-skinned normal for inner core vertex `i` (`0 <= i < num_surface_verts`).
    #[inline]
    pub fn skin_inner_normal(&self, i: usize, skin_mats: &[Mat4]) -> Vec3 {
        let n = Vec3::from_array(self.inner_rest_normals[i]);
        if skin_mats.is_empty() {
            return n;
        }
        let sw = self.skin_weights[i];
        let mut out = Vec3::ZERO;
        for k in 0..4 {
            let w = sw.weights[k];
            if w > 1e-6 {
                let b = sw.bones[k] as usize;
                if b < skin_mats.len() {
                    out += skin_mats[b].transform_vector3(n) * w;
                }
            }
        }
        let len = out.length();
        if len > 1e-6 {
            out / len
        } else {
            n
        }
    }
}

/// Helper to build a synthetic vertical-bounce rigid transform for testing soft-tissue jiggle.
pub fn synthetic_bounce_matrices(num_bones: usize, t_sec: f32) -> Vec<Mat4> {
    // Periodic jump-and-land impulse (sharp deceleration at landing for dramatic jiggle)
    let phase = (t_sec * 1.4).fract();
    let y = if phase < 0.55 {
        let u = phase / 0.55;
        0.38 * 4.0 * u * (1.0 - u)
    } else {
        0.0
    };
    let tilt = (t_sec * 2.8).sin() * 0.04;
    let m = Mat4::from_translation(Vec3::new(0.0, y, 0.0)) * Mat4::from_quat(Quat::from_rotation_z(tilt));
    vec![m; num_bones.max(1)]
}
