use anyhow::{bail, Context, Result};
use flate2::read::ZlibDecoder;
use glam::{DMat4, DQuat, DVec3, Mat4, Vec3};
use rayon::prelude::*;
use soft_core::{AnimationClip, AnimationFrame, Bone, SkinWeight};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

const FBX_TICKS_PER_SEC: f64 = 46_186_158_000.0;

#[derive(Debug, Clone)]
#[allow(dead_code)]
enum FbxProp {
    I16(i16),
    Bool(bool),
    I32(i32),
    F32(f32),
    F64(f64),
    I64(i64),
    Str(String),
    Raw(Vec<u8>),
    F32Arr(Vec<f32>),
    F64Arr(Vec<f64>),
    I64Arr(Vec<i64>),
    I32Arr(Vec<i32>),
    BoolArr(Vec<u8>),
}

impl FbxProp {
    fn as_i64(&self) -> Option<i64> {
        match *self {
            FbxProp::I64(v) => Some(v),
            FbxProp::I32(v) => Some(v as i64),
            FbxProp::I16(v) => Some(v as i64),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            FbxProp::F64(v) => Some(v),
            FbxProp::F32(v) => Some(v as f64),
            FbxProp::I32(v) => Some(v as f64),
            FbxProp::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            FbxProp::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug)]
struct FbxNode {
    name: String,
    props: Vec<FbxProp>,
    children: Vec<FbxNode>,
}

impl FbxNode {
    fn child(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|c| c.name == name)
    }
}

fn read_u8(r: &mut Cursor<&[u8]>) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_i16(r: &mut Cursor<&[u8]>) -> Result<i16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}
fn read_u32(r: &mut Cursor<&[u8]>) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32(r: &mut Cursor<&[u8]>) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64(r: &mut Cursor<&[u8]>) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64(r: &mut Cursor<&[u8]>) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}
fn read_f32(r: &mut Cursor<&[u8]>) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64(r: &mut Cursor<&[u8]>) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_array_bytes(r: &mut Cursor<&[u8]>, elem_size: usize) -> Result<(usize, Vec<u8>)> {
    let array_len = read_u32(r)? as usize;
    let encoding = read_u32(r)?;
    let compressed_len = read_u32(r)? as usize;
    let mut raw = vec![0u8; compressed_len];
    r.read_exact(&mut raw)?;

    let bytes = if encoding == 0 {
        raw
    } else if encoding == 1 {
        let mut dec = ZlibDecoder::new(&raw[..]);
        let mut out = Vec::with_capacity(array_len * elem_size);
        dec.read_to_end(&mut out)?;
        out
    } else {
        bail!("Unsupported FBX array encoding: {}", encoding);
    };

    if bytes.len() < array_len * elem_size {
        bail!(
            "FBX array byte length mismatch: got {}, expected {}",
            bytes.len(),
            array_len * elem_size
        );
    }
    Ok((array_len, bytes))
}

fn read_prop(r: &mut Cursor<&[u8]>) -> Result<FbxProp> {
    let tag = read_u8(r)?;
    match tag {
        b'Y' => Ok(FbxProp::I16(read_i16(r)?)),
        b'C' => Ok(FbxProp::Bool(read_u8(r)? != 0)),
        b'I' => Ok(FbxProp::I32(read_i32(r)?)),
        b'F' => Ok(FbxProp::F32(read_f32(r)?)),
        b'D' => Ok(FbxProp::F64(read_f64(r)?)),
        b'L' => Ok(FbxProp::I64(read_i64(r)?)),
        b'S' => {
            let len = read_u32(r)? as usize;
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf)?;
            Ok(FbxProp::Str(String::from_utf8_lossy(&buf).into_owned()))
        }
        b'R' => {
            let len = read_u32(r)? as usize;
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf)?;
            Ok(FbxProp::Raw(buf))
        }
        b'f' => {
            let (n, bytes) = read_array_bytes(r, 4)?;
            let mut v = Vec::with_capacity(n);
            for c in bytes.chunks_exact(4).take(n) {
                v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(FbxProp::F32Arr(v))
        }
        b'd' => {
            let (n, bytes) = read_array_bytes(r, 8)?;
            let mut v = Vec::with_capacity(n);
            for c in bytes.chunks_exact(8).take(n) {
                v.push(f64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]));
            }
            Ok(FbxProp::F64Arr(v))
        }
        b'l' => {
            let (n, bytes) = read_array_bytes(r, 8)?;
            let mut v = Vec::with_capacity(n);
            for c in bytes.chunks_exact(8).take(n) {
                v.push(i64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]));
            }
            Ok(FbxProp::I64Arr(v))
        }
        b'i' => {
            let (n, bytes) = read_array_bytes(r, 4)?;
            let mut v = Vec::with_capacity(n);
            for c in bytes.chunks_exact(4).take(n) {
                v.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(FbxProp::I32Arr(v))
        }
        b'b' => {
            let (n, mut bytes) = read_array_bytes(r, 1)?;
            bytes.truncate(n);
            Ok(FbxProp::BoolArr(bytes))
        }
        other => bail!("Unknown FBX property type byte: 0x{:02x} ('{}')", other, other as char),
    }
}

fn read_node(r: &mut Cursor<&[u8]>, is_64bit: bool) -> Result<Option<FbxNode>> {
    let (end_offset, num_props, prop_list_len) = if is_64bit {
        (read_u64(r)?, read_u64(r)?, read_u64(r)?)
    } else {
        (
            read_u32(r)? as u64,
            read_u32(r)? as u64,
            read_u32(r)? as u64,
        )
    };
    let name_len = read_u8(r)? as usize;

    if end_offset == 0 && num_props == 0 && prop_list_len == 0 && name_len == 0 {
        return Ok(None);
    }

    let mut name_buf = vec![0u8; name_len];
    r.read_exact(&mut name_buf)?;
    let name = String::from_utf8_lossy(&name_buf).into_owned();

    let mut props = Vec::with_capacity(num_props as usize);
    for _ in 0..num_props {
        props.push(read_prop(r)?);
    }

    let mut children = Vec::new();
    let sentinel_size = if is_64bit { 25u64 } else { 13u64 };
    while r.position() + sentinel_size <= end_offset {
        match read_node(r, is_64bit)? {
            Some(child) => children.push(child),
            None => break,
        }
    }

    r.set_position(end_offset);
    Ok(Some(FbxNode {
        name,
        props,
        children,
    }))
}

fn parse_fbx_binary(data: &[u8]) -> Result<(u32, Vec<FbxNode>)> {
    if data.len() < 27 || &data[0..21] != b"Kaydara FBX Binary  \0" {
        bail!("Not a valid binary FBX file");
    }
    let version = u32::from_le_bytes([data[23], data[24], data[25], data[26]]);
    let is_64bit = version >= 7500;
    let mut cursor = Cursor::new(data);
    cursor.set_position(27);

    let mut roots = Vec::new();
    while (cursor.position() as usize) < data.len() {
        match read_node(&mut cursor, is_64bit)? {
            Some(node) => roots.push(node),
            None => break,
        }
    }
    Ok((version, roots))
}

fn strip_fbx_name(raw: &str) -> String {
    raw.split('\0').next().unwrap_or(raw).to_string()
}

fn euler_deg_to_mat4(deg: DVec3, order: i32) -> DMat4 {
    let rx = DQuat::from_rotation_x(deg.x.to_radians());
    let ry = DQuat::from_rotation_y(deg.y.to_radians());
    let rz = DQuat::from_rotation_z(deg.z.to_radians());
    // FBX RotationOrder: 0=XYZ, 1=XZY, 2=YZX, 3=YXZ, 4=ZXY, 5=ZYX
    // In column-vector convention, XYZ intrinsic/extrinsic FBX Euler applies X first, then Y, then Z: Rz * Ry * Rx
    let q = match order {
        0 => rz * ry * rx,
        1 => ry * rz * rx,
        2 => rx * rz * ry,
        3 => rz * rx * ry,
        4 => ry * rx * rz,
        5 => rx * ry * rz,
        _ => rz * ry * rx,
    };
    DMat4::from_quat(q)
}

#[derive(Debug, Clone)]
struct FbxModel {
    id: i64,
    name: String,
    subclass: String,
    lcl_translation: DVec3,
    lcl_rotation: DVec3,
    lcl_scaling: DVec3,
    pre_rotation: DVec3,
    post_rotation: DVec3,
    rotation_order: i32,
}

impl FbxModel {
    fn local_matrix(&self, t: DVec3, r: DVec3, s: DVec3) -> DMat4 {
        let m_t = DMat4::from_translation(t);
        let m_pre = euler_deg_to_mat4(self.pre_rotation, 0);
        let m_r = euler_deg_to_mat4(r, self.rotation_order);
        let m_post_inv = euler_deg_to_mat4(self.post_rotation, 0).inverse();
        let m_s = DMat4::from_scale(s);
        m_t * m_pre * m_r * m_post_inv * m_s
    }

    fn rest_local_matrix(&self) -> DMat4 {
        self.local_matrix(self.lcl_translation, self.lcl_rotation, self.lcl_scaling)
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct FbxCluster {
    id: i64,
    indexes: Vec<i32>,
    weights: Vec<f64>,
    transform: DMat4,
    transform_link: DMat4,
}

#[derive(Debug, Clone)]
struct FbxAnimCurve {
    times: Vec<i64>,
    values: Vec<f32>,
}

impl FbxAnimCurve {
    fn sample(&self, t_ticks: i64) -> f64 {
        if self.times.is_empty() {
            return 0.0;
        }
        if t_ticks <= self.times[0] {
            return self.values[0] as f64;
        }
        let last = self.times.len() - 1;
        if t_ticks >= self.times[last] {
            return self.values[last] as f64;
        }
        let idx = self.times.partition_point(|&tk| tk < t_ticks);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(last);
        if i0 == i1 {
            return self.values[i0] as f64;
        }
        let t0 = self.times[i0] as f64;
        let t1 = self.times[i1] as f64;
        let alpha = ((t_ticks as f64) - t0) / (t1 - t0).max(1.0);
        (self.values[i0] as f64) * (1.0 - alpha) + (self.values[i1] as f64) * alpha
    }
}

#[derive(Debug, Clone, Default)]
struct FbxCurveNode {
    default_xyz: [Option<f64>; 3],
    curves: [Option<i64>; 3], // curve IDs for X, Y, Z
}

pub struct FbxBakedData {
    pub bones: Vec<Bone>,
    pub skin_weights: Vec<SkinWeight>,
    pub animations: Vec<AnimationClip>,
    pub avg_weight_match_mm: f32,
    pub max_weight_match_mm: f32,
    #[allow(dead_code)]
    pub duration_sec: f32,
}

fn dmat4_to_f32_cols(m: DMat4) -> [f32; 16] {
    let a = m.to_cols_array();
    let mut out = [0.0f32; 16];
    for i in 0..16 {
        out[i] = a[i] as f32;
    }
    out
}

fn f64_slice_to_dmat4(arr: &[f64]) -> Result<DMat4> {
    if arr.len() < 16 {
        bail!("Expected 16 doubles for matrix, got {}", arr.len());
    }
    let mut a = [0.0f64; 16];
    a.copy_from_slice(&arr[..16]);
    Ok(DMat4::from_cols_array(&a))
}

pub fn load_fbx_rig_and_anim<P: AsRef<Path>>(
    fbx_path: P,
    inner_positions_m: &[Vec3],
    y_offset_meters: f32,
) -> Result<FbxBakedData> {
    log::info!("Reading binary FBX: {:?}", fbx_path.as_ref());
    let mut file = File::open(fbx_path.as_ref())
        .with_context(|| format!("Failed to open FBX {:?}", fbx_path.as_ref()))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;

    let (version, roots) = parse_fbx_binary(&bytes)?;
    log::info!("Parsed FBX version {} ({} top-level nodes)", version, roots.len());

    let objects = roots
        .iter()
        .find(|n| n.name == "Objects")
        .context("Missing Objects node in FBX")?;
    let connections = roots
        .iter()
        .find(|n| n.name == "Connections")
        .context("Missing Connections node in FBX")?;

    // Parse Objects
    let mut models: HashMap<i64, FbxModel> = HashMap::new();
    let mut geometries: HashMap<i64, Vec<DVec3>> = HashMap::new();
    let mut clusters: HashMap<i64, FbxCluster> = HashMap::new();
    let mut skin_deformer_ids: Vec<i64> = Vec::new();
    let mut curve_nodes: HashMap<i64, FbxCurveNode> = HashMap::new();
    let mut anim_curves: HashMap<i64, FbxAnimCurve> = HashMap::new();
    let mut clip_name = String::from("Joyful Jump");

    for obj in &objects.children {
        match obj.name.as_str() {
            "Model" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let name = strip_fbx_name(obj.props.get(1).and_then(|p| p.as_str()).unwrap_or(""));
                let subclass = obj
                    .props
                    .get(2)
                    .and_then(|p| p.as_str())
                    .unwrap_or("")
                    .to_string();

                let mut m = FbxModel {
                    id,
                    name,
                    subclass,
                    lcl_translation: DVec3::ZERO,
                    lcl_rotation: DVec3::ZERO,
                    lcl_scaling: DVec3::ONE,
                    pre_rotation: DVec3::ZERO,
                    post_rotation: DVec3::ZERO,
                    rotation_order: 0,
                };

                if let Some(p70) = obj.child("Properties70") {
                    for p in &p70.children {
                        if p.name != "P" || p.props.len() < 5 {
                            continue;
                        }
                        let pname = p.props[0].as_str().unwrap_or("");
                        let v3 = || -> Option<DVec3> {
                            Some(DVec3::new(
                                p.props.get(4)?.as_f64()?,
                                p.props.get(5)?.as_f64()?,
                                p.props.get(6)?.as_f64()?,
                            ))
                        };
                        match pname {
                            "Lcl Translation" => {
                                if let Some(v) = v3() {
                                    m.lcl_translation = v;
                                }
                            }
                            "Lcl Rotation" => {
                                if let Some(v) = v3() {
                                    m.lcl_rotation = v;
                                }
                            }
                            "Lcl Scaling" => {
                                if let Some(v) = v3() {
                                    m.lcl_scaling = v;
                                }
                            }
                            "PreRotation" => {
                                if let Some(v) = v3() {
                                    m.pre_rotation = v;
                                }
                            }
                            "PostRotation" => {
                                if let Some(v) = v3() {
                                    m.post_rotation = v;
                                }
                            }
                            "RotationOrder" => {
                                if let Some(ord) = p.props.get(4).and_then(|x| x.as_i64()) {
                                    m.rotation_order = ord as i32;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                models.insert(id, m);
            }
            "Geometry" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let subclass = obj.props.get(2).and_then(|p| p.as_str()).unwrap_or("");
                if subclass == "Mesh" {
                    if let Some(vnode) = obj.child("Vertices") {
                        if let Some(FbxProp::F64Arr(arr)) = vnode.props.first() {
                            let mut verts = Vec::with_capacity(arr.len() / 3);
                            for c in arr.chunks_exact(3) {
                                verts.push(DVec3::new(c[0], c[1], c[2]));
                            }
                            geometries.insert(id, verts);
                        }
                    }
                }
            }
            "Deformer" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let subclass = obj.props.get(2).and_then(|p| p.as_str()).unwrap_or("");
                if subclass == "Skin" {
                    skin_deformer_ids.push(id);
                } else if subclass == "Cluster" {
                    let indexes = obj
                        .child("Indexes")
                        .and_then(|n| n.props.first())
                        .and_then(|p| match p {
                            FbxProp::I32Arr(v) => Some(v.clone()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    let weights = obj
                        .child("Weights")
                        .and_then(|n| n.props.first())
                        .and_then(|p| match p {
                            FbxProp::F64Arr(v) => Some(v.clone()),
                            _ => None,
                        })
                        .unwrap_or_default();
                    let transform = obj
                        .child("Transform")
                        .and_then(|n| n.props.first())
                        .and_then(|p| match p {
                            FbxProp::F64Arr(v) => f64_slice_to_dmat4(v).ok(),
                            _ => None,
                        })
                        .unwrap_or(DMat4::IDENTITY);
                    let transform_link = obj
                        .child("TransformLink")
                        .and_then(|n| n.props.first())
                        .and_then(|p| match p {
                            FbxProp::F64Arr(v) => f64_slice_to_dmat4(v).ok(),
                            _ => None,
                        })
                        .unwrap_or(DMat4::IDENTITY);
                    clusters.insert(
                        id,
                        FbxCluster {
                            id,
                            indexes,
                            weights,
                            transform,
                            transform_link,
                        },
                    );
                }
            }
            "AnimationCurveNode" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let mut cn = FbxCurveNode::default();
                if let Some(p70) = obj.child("Properties70") {
                    for p in &p70.children {
                        if p.name != "P" || p.props.len() < 5 {
                            continue;
                        }
                        let pname = p.props[0].as_str().unwrap_or("");
                        let val = p.props[4].as_f64();
                        match pname {
                            "d|X" => cn.default_xyz[0] = val,
                            "d|Y" => cn.default_xyz[1] = val,
                            "d|Z" => cn.default_xyz[2] = val,
                            _ => {}
                        }
                    }
                }
                curve_nodes.insert(id, cn);
            }
            "AnimationCurve" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let times = obj
                    .child("KeyTime")
                    .and_then(|n| n.props.first())
                    .and_then(|p| match p {
                        FbxProp::I64Arr(v) => Some(v.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let values = obj
                    .child("KeyValueFloat")
                    .and_then(|n| n.props.first())
                    .and_then(|p| match p {
                        FbxProp::F32Arr(v) => Some(v.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                anim_curves.insert(id, FbxAnimCurve { times, values });
            }
            "AnimationStack" => {
                if let Some(s) = obj.props.get(1).and_then(|p| p.as_str()) {
                    let clean = strip_fbx_name(s);
                    if !clean.is_empty() {
                        clip_name = clean;
                    }
                }
            }
            _ => {}
        }
    }

    // Parse Connections
    let mut parent_of: HashMap<i64, i64> = HashMap::new(); // OO: child -> parent (for Models)
    let mut skin_to_geom: HashMap<i64, i64> = HashMap::new(); // skin_id -> geom_id
    let mut cluster_to_skin: HashMap<i64, i64> = HashMap::new(); // cluster_id -> skin_id
    let mut cluster_to_bone: HashMap<i64, i64> = HashMap::new(); // cluster_id -> model_id (LimbNode)
    // OP: model_id -> (T_cn_id, R_cn_id, S_cn_id)
    let mut model_anim_nodes: HashMap<i64, [Option<i64>; 3]> = HashMap::new();

    for c in &connections.children {
        if c.name != "C" || c.props.len() < 3 {
            continue;
        }
        let kind = c.props[0].as_str().unwrap_or("");
        let child = c.props[1].as_i64().unwrap_or(0);
        let parent = c.props[2].as_i64().unwrap_or(0);

        if kind == "OO" {
            if models.contains_key(&child) && (models.contains_key(&parent) || parent == 0) {
                parent_of.insert(child, parent);
            }
            if skin_deformer_ids.contains(&child) && geometries.contains_key(&parent) {
                skin_to_geom.insert(child, parent);
            }
            if clusters.contains_key(&child) && skin_deformer_ids.contains(&parent) {
                cluster_to_skin.insert(child, parent);
            }
            if models.contains_key(&child) && clusters.contains_key(&parent) {
                cluster_to_bone.insert(parent, child);
            }
        } else if kind == "OP" {
            let prop = c.props.get(3).and_then(|p| p.as_str()).unwrap_or("");
            if curve_nodes.contains_key(&child) && models.contains_key(&parent) {
                let entry = model_anim_nodes.entry(parent).or_insert([None, None, None]);
                match prop {
                    "Lcl Translation" => entry[0] = Some(child),
                    "Lcl Rotation" => entry[1] = Some(child),
                    "Lcl Scaling" => entry[2] = Some(child),
                    _ => {}
                }
            } else if anim_curves.contains_key(&child) && curve_nodes.contains_key(&parent) {
                if let Some(cn) = curve_nodes.get_mut(&parent) {
                    match prop {
                        "d|X" => cn.curves[0] = Some(child),
                        "d|Y" => cn.curves[1] = Some(child),
                        "d|Z" => cn.curves[2] = Some(child),
                        _ => {}
                    }
                }
            }
        }
    }

    // Collect LimbNode bones in topological order (parents before children).
    let mut limb_ids: Vec<i64> = models
        .values()
        .filter(|m| m.subclass == "LimbNode")
        .map(|m| m.id)
        .collect();
    limb_ids.sort_by(|a, b| models[a].name.cmp(&models[b].name));

    // Topological sort of ALL models so parent world transforms are always computed first.
    let mut all_model_ids: Vec<i64> = models.keys().copied().collect();
    all_model_ids.sort();
    let mut topo_models: Vec<i64> = Vec::with_capacity(all_model_ids.len());
    let mut visited: HashMap<i64, bool> = HashMap::new();
    fn visit_model(
        id: i64,
        parent_of: &HashMap<i64, i64>,
        models: &HashMap<i64, FbxModel>,
        visited: &mut HashMap<i64, bool>,
        out: &mut Vec<i64>,
    ) {
        if visited.get(&id).copied().unwrap_or(false) {
            return;
        }
        visited.insert(id, true);
        if let Some(&pid) = parent_of.get(&id) {
            if pid != 0 && models.contains_key(&pid) {
                visit_model(pid, parent_of, models, visited, out);
            }
        }
        out.push(id);
    }
    for &id in &all_model_ids {
        visit_model(id, &parent_of, &models, &mut visited, &mut topo_models);
    }

    // Keep LimbNodes in topological order for clean Bone indexing
    let ordered_limb_ids: Vec<i64> = topo_models
        .iter()
        .copied()
        .filter(|id| models[id].subclass == "LimbNode")
        .collect();
    let mut bone_index_by_id: HashMap<i64, usize> = HashMap::new();
    for (idx, &id) in ordered_limb_ids.iter().enumerate() {
        bone_index_by_id.insert(id, idx);
    }

    log::info!(
        "FBX scene: {} LimbNode bones, {} Geometry meshes, {} Clusters, {} AnimCurves",
        ordered_limb_ids.len(),
        geometries.len(),
        clusters.len(),
        anim_curves.len()
    );

    // Compute rest-pose world matrices in FBX space (cm) for all models.
    let mut rest_world_fbx: HashMap<i64, DMat4> = HashMap::new();
    for &id in &topo_models {
        let m = &models[&id];
        let local = m.rest_local_matrix();
        let parent_world = parent_of
            .get(&id)
            .and_then(|pid| rest_world_fbx.get(pid))
            .copied()
            .unwrap_or(DMat4::IDENTITY);
        rest_world_fbx.insert(id, parent_world * local);
    }

    // Collect bind-pose bone world matrix (`TransformLink`) from clusters, falling back to rest_world_fbx.
    let mut bone_bind_world_fbx: HashMap<i64, DMat4> = HashMap::new();
    for cl in clusters.values() {
        if let Some(&bone_id) = cluster_to_bone.get(&cl.id) {
            bone_bind_world_fbx.entry(bone_id).or_insert(cl.transform_link);
        }
    }

    // Coordinate transform from FBX space (cm, Y-up) to simulation space (meters, Y-up, feet at y=0)
    let m_fbx_to_sim = DMat4::from_translation(DVec3::new(0.0, -(y_offset_meters as f64), 0.0))
        * DMat4::from_scale(DVec3::splat(0.01));
    let m_sim_to_fbx = m_fbx_to_sim.inverse();

    // Build Bone array
    let mut bones = Vec::with_capacity(ordered_limb_ids.len());
    for &id in &ordered_limb_ids {
        let m = &models[&id];
        let parent = parent_of
            .get(&id)
            .and_then(|pid| bone_index_by_id.get(pid).copied());
        let bind_world_fbx = bone_bind_world_fbx
            .get(&id)
            .copied()
            .unwrap_or_else(|| rest_world_fbx[&id]);
        let inv_bind_sim = bind_world_fbx.inverse() * m_sim_to_fbx;
        bones.push(Bone {
            name: m.name.clone(),
            parent,
            rest_local: dmat4_to_f32_cols(m.rest_local_matrix()),
            inv_bind_world: dmat4_to_f32_cols(inv_bind_sim),
        });
    }

    // Build FBX vertex cloud in simulation meters with accumulated bone weights from all Clusters.
    // Group clusters by Geometry ID.
    let mut geom_clusters: HashMap<i64, Vec<&FbxCluster>> = HashMap::new();
    for cl in clusters.values() {
        if let Some(&skin_id) = cluster_to_skin.get(&cl.id) {
            if let Some(&geom_id) = skin_to_geom.get(&skin_id) {
                geom_clusters.entry(geom_id).or_default().push(cl);
            }
        }
    }

    let mut fbx_pts_m: Vec<Vec3> = Vec::new();
    let mut fbx_pt_weights: Vec<Vec<(u16, f32)>> = Vec::new();

    for (&geom_id, cl_list) in &geom_clusters {
        let Some(verts) = geometries.get(&geom_id) else {
            continue;
        };
        let base_offset = fbx_pts_m.len();
        fbx_pts_m.reserve(verts.len());
        fbx_pt_weights.reserve(verts.len());

        // In this FBX, Geometry vertices are already in world bind-pose space (cm, Y-up)
        // and Cluster.Transform == Cluster.TransformLink^-1.
        for &v in verts {
            let p_sim = m_fbx_to_sim.transform_point3(v);
            fbx_pts_m.push(p_sim.as_vec3());
            fbx_pt_weights.push(Vec::new());
        }

        for cl in cl_list {
            let Some(&bone_id) = cluster_to_bone.get(&cl.id) else {
                continue;
            };
            let Some(&bone_idx) = bone_index_by_id.get(&bone_id) else {
                continue;
            };
            let b_u16 = bone_idx as u16;
            for (&vi, &w) in cl.indexes.iter().zip(cl.weights.iter()) {
                let idx = vi as usize;
                if idx < verts.len() && w > 1e-6 {
                    fbx_pt_weights[base_offset + idx].push((b_u16, w as f32));
                }
            }
        }
    }

    if fbx_pts_m.is_empty() {
        bail!("No skinned vertices found in FBX");
    }

    // Filter to FBX vertices that actually have non-empty weights
    let mut valid_pts: Vec<Vec3> = Vec::with_capacity(fbx_pts_m.len());
    let mut valid_weights: Vec<SkinWeight> = Vec::with_capacity(fbx_pts_m.len());
    for (p, mut wl) in fbx_pts_m.into_iter().zip(fbx_pt_weights.into_iter()) {
        if wl.is_empty() {
            continue;
        }
        wl.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut sw = SkinWeight::default();
        let mut sum = 0.0f32;
        for (k, &(b, w)) in wl.iter().take(4).enumerate() {
            sw.bones[k] = b;
            sw.weights[k] = w;
            sum += w;
        }
        if sum > 1e-6 {
            for k in 0..4 {
                sw.weights[k] /= sum;
            }
            valid_pts.push(p);
            valid_weights.push(sw);
        }
    }

    // Log FBX vs OBJ bounding boxes to verify alignment
    let mut fbx_min = Vec3::splat(f32::INFINITY);
    let mut fbx_max = Vec3::splat(f32::NEG_INFINITY);
    for &p in &valid_pts {
        fbx_min = fbx_min.min(p);
        fbx_max = fbx_max.max(p);
    }
    let mut obj_min = Vec3::splat(f32::INFINITY);
    let mut obj_max = Vec3::splat(f32::NEG_INFINITY);
    for &p in inner_positions_m {
        obj_min = obj_min.min(p);
        obj_max = obj_max.max(p);
    }
    log::info!(
        "FBX bind-pose bbox (m): min=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3}) ({} weighted verts)",
        fbx_min.x, fbx_min.y, fbx_min.z, fbx_max.x, fbx_max.y, fbx_max.z, valid_pts.len()
    );
    log::info!(
        "OBJ inner-core bbox (m): min=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3})",
        obj_min.x, obj_min.y, obj_min.z, obj_max.x, obj_max.y, obj_max.z
    );

    // Spatial hash for fast nearest-neighbor skin weight transfer
    const CELL_SIZE: f32 = 0.02;
    let inv_cell = 1.0 / CELL_SIZE;
    let cell_of = |p: Vec3| -> (i32, i32, i32) {
        (
            (p.x * inv_cell).floor() as i32,
            (p.y * inv_cell).floor() as i32,
            (p.z * inv_cell).floor() as i32,
        )
    };

    let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (idx, &p) in valid_pts.iter().enumerate() {
        grid.entry(cell_of(p)).or_default().push(idx);
    }

    let matched: Vec<(SkinWeight, f32)> = inner_positions_m
        .par_iter()
        .map(|&p| {
            let (cx, cy, cz) = cell_of(p);
            let mut best_d2 = f32::INFINITY;
            let mut best_idx = 0usize;

            for radius in [1i32, 2, 4] {
                for dx in -radius..=radius {
                    for dy in -radius..=radius {
                        for dz in -radius..=radius {
                            if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                                for &idx in bucket {
                                    let d2 = valid_pts[idx].distance_squared(p);
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_idx = idx;
                                    }
                                }
                            }
                        }
                    }
                }
                if best_d2 < f32::INFINITY {
                    break;
                }
            }

            if !best_d2.is_finite() {
                for (idx, &fp) in valid_pts.iter().enumerate() {
                    let d2 = fp.distance_squared(p);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = idx;
                    }
                }
            }

            (valid_weights[best_idx], best_d2.sqrt())
        })
        .collect();

    let mut sum_dist = 0.0f64;
    let mut max_dist = 0.0f32;
    let n_surf = inner_positions_m.len();
    let mut skin_weights = Vec::with_capacity(2 * n_surf);
    for &(sw, d) in &matched {
        sum_dist += d as f64;
        max_dist = max_dist.max(d);
        skin_weights.push(sw);
    }
    // Copy inner vertex's weights to its paired outer vertex
    for &(sw, _) in &matched {
        skin_weights.push(sw);
    }

    let avg_match_mm = ((sum_dist / (n_surf as f64)) * 1000.0) as f32;
    let max_match_mm = max_dist * 1000.0;
    log::info!(
        "Skin weight transfer: avg error = {:.3} mm, max error = {:.3} mm",
        avg_match_mm,
        max_match_mm
    );

    // Sample AnimationClip at 30 fps
    let mut min_tick = i64::MAX;
    let mut max_tick = i64::MIN;
    for curve in anim_curves.values() {
        if let (Some(&first), Some(&last)) = (curve.times.first(), curve.times.last()) {
            min_tick = min_tick.min(first);
            max_tick = max_tick.max(last);
        }
    }

    let fps = 30.0f32;
    let (duration_sec, num_frames) = if min_tick < max_tick {
        let dur = ((max_tick - min_tick) as f64) / FBX_TICKS_PER_SEC;
        let nf = ((dur * (fps as f64)).round() as usize).max(1) + 1;
        (dur as f32, nf)
    } else {
        (0.0f32, 1usize)
    };

    let sample_vec3 = |cn_id: Option<i64>, default: DVec3, t_ticks: i64| -> DVec3 {
        let Some(id) = cn_id else {
            return default;
        };
        let Some(cn) = curve_nodes.get(&id) else {
            return default;
        };
        let mut out = [default.x, default.y, default.z];
        for axis in 0..3 {
            if let Some(cid) = cn.curves[axis] {
                if let Some(curve) = anim_curves.get(&cid) {
                    if !curve.times.is_empty() {
                        out[axis] = curve.sample(t_ticks);
                        continue;
                    }
                }
            }
            if let Some(def_v) = cn.default_xyz[axis] {
                out[axis] = def_v;
            }
        }
        DVec3::new(out[0], out[1], out[2])
    };

    let mut frames = Vec::with_capacity(num_frames);
    let mut world_pose_fbx: HashMap<i64, DMat4> = HashMap::with_capacity(topo_models.len());

    for f in 0..num_frames {
        let t_ticks = if min_tick < max_tick {
            min_tick + (((f as f64) / (fps as f64)) * FBX_TICKS_PER_SEC).round() as i64
        } else {
            0
        };

        world_pose_fbx.clear();
        for &id in &topo_models {
            let m = &models[&id];
            let anim = model_anim_nodes.get(&id).copied().unwrap_or([None, None, None]);
            let t = sample_vec3(anim[0], m.lcl_translation, t_ticks);
            let r = sample_vec3(anim[1], m.lcl_rotation, t_ticks);
            let s = sample_vec3(anim[2], m.lcl_scaling, t_ticks);
            let local = m.local_matrix(t, r, s);
            let parent_world = parent_of
                .get(&id)
                .and_then(|pid| world_pose_fbx.get(pid))
                .copied()
                .unwrap_or(DMat4::IDENTITY);
            world_pose_fbx.insert(id, parent_world * local);
        }

        let mut skin_matrices = Vec::with_capacity(ordered_limb_ids.len());
        for &id in &ordered_limb_ids {
            let bind_world_fbx = bone_bind_world_fbx
                .get(&id)
                .copied()
                .unwrap_or_else(|| rest_world_fbx[&id]);
            let pose_fbx = world_pose_fbx[&id];
            // skin_matrix in simulation meters: M_fbx_to_sim * world_pose_fbx * bind_world_fbx^-1 * M_sim_to_fbx
            let skin_mat = m_fbx_to_sim * pose_fbx * bind_world_fbx.inverse() * m_sim_to_fbx;
            skin_matrices.push(dmat4_to_f32_cols(skin_mat));
        }
        frames.push(AnimationFrame { skin_matrices });
    }

    // Sanity check frame 0: skin inner core vertices and verify upright human scale (~1.79m)
    if let Some(frame0) = frames.first() {
        let mats0: Vec<Mat4> = frame0
            .skin_matrices
            .iter()
            .map(|m| Mat4::from_cols_array(m))
            .collect();
        let mut f0_min = Vec3::splat(f32::INFINITY);
        let mut f0_max = Vec3::splat(f32::NEG_INFINITY);
        let mut disp_sum = 0.0f64;
        for (i, &p) in inner_positions_m.iter().enumerate() {
            let sw = skin_weights[i];
            let mut out = Vec3::ZERO;
            let mut wsum = 0.0f32;
            for k in 0..4 {
                let w = sw.weights[k];
                if w > 1e-6 {
                    out += mats0[sw.bones[k] as usize].transform_point3(p) * w;
                    wsum += w;
                }
            }
            let skinned = if wsum > 1e-6 { out / wsum } else { p };
            f0_min = f0_min.min(skinned);
            f0_max = f0_max.max(skinned);
            disp_sum += skinned.distance(p) as f64;
        }
        let f0_ext = f0_max - f0_min;
        log::info!(
            "Frame 0 sanity check: bbox min=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3}) extent=({:.3},{:.3},{:.3})m avg_disp_from_rest={:.3}m",
            f0_min.x, f0_min.y, f0_min.z,
            f0_max.x, f0_max.y, f0_max.z,
            f0_ext.x, f0_ext.y, f0_ext.z,
            disp_sum / (n_surf as f64)
        );
    }

    let animations = vec![AnimationClip {
        name: clip_name,
        fps,
        frames,
    }];

    Ok(FbxBakedData {
        bones,
        skin_weights,
        animations,
        avg_weight_match_mm: avg_match_mm,
        max_weight_match_mm: max_match_mm,
        duration_sec,
    })
}

/// Load an additional Mixamo-compatible binary FBX animation and retarget it onto the
/// base Genesis 8 skeleton (`base_bones`) using T-pose-invariant local rotation deltas
/// and leg-height-scaled root translation, so bone lengths remain exact even if the extra
/// FBX was exported on a different Mixamo body (e.g., Y-Bot / X-Bot).
pub fn load_extra_fbx_animation<P: AsRef<Path>>(
    fbx_path: P,
    base_bones: &[Bone],
    y_offset_meters: f32,
) -> Result<AnimationClip> {
    let path = fbx_path.as_ref();
    let clip_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Extra Clip")
        .to_string();

    let mut file = File::open(path).with_context(|| format!("Failed to open FBX {:?}", path))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;

    let (_version, roots) = parse_fbx_binary(&bytes)?;
    let objects = roots
        .iter()
        .find(|n| n.name == "Objects")
        .context("Missing Objects node in extra FBX")?;
    let connections = roots
        .iter()
        .find(|n| n.name == "Connections")
        .context("Missing Connections node in extra FBX")?;

    let mut models: HashMap<i64, FbxModel> = HashMap::new();
    let mut curve_nodes: HashMap<i64, FbxCurveNode> = HashMap::new();
    let mut anim_curves: HashMap<i64, FbxAnimCurve> = HashMap::new();

    for obj in &objects.children {
        match obj.name.as_str() {
            "Model" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let name = strip_fbx_name(obj.props.get(1).and_then(|p| p.as_str()).unwrap_or(""));
                let subclass = obj
                    .props
                    .get(2)
                    .and_then(|p| p.as_str())
                    .unwrap_or("")
                    .to_string();
                let mut m = FbxModel {
                    id,
                    name,
                    subclass,
                    lcl_translation: DVec3::ZERO,
                    lcl_rotation: DVec3::ZERO,
                    lcl_scaling: DVec3::ONE,
                    pre_rotation: DVec3::ZERO,
                    post_rotation: DVec3::ZERO,
                    rotation_order: 0,
                };
                if let Some(p70) = obj.child("Properties70") {
                    for p in &p70.children {
                        if p.name != "P" || p.props.len() < 5 {
                            continue;
                        }
                        let pname = p.props[0].as_str().unwrap_or("");
                        let v3 = || -> Option<DVec3> {
                            Some(DVec3::new(
                                p.props.get(4)?.as_f64()?,
                                p.props.get(5)?.as_f64()?,
                                p.props.get(6)?.as_f64()?,
                            ))
                        };
                        match pname {
                            "Lcl Translation" => {
                                if let Some(v) = v3() {
                                    m.lcl_translation = v;
                                }
                            }
                            "Lcl Rotation" => {
                                if let Some(v) = v3() {
                                    m.lcl_rotation = v;
                                }
                            }
                            "Lcl Scaling" => {
                                if let Some(v) = v3() {
                                    m.lcl_scaling = v;
                                }
                            }
                            "PreRotation" => {
                                if let Some(v) = v3() {
                                    m.pre_rotation = v;
                                }
                            }
                            "PostRotation" => {
                                if let Some(v) = v3() {
                                    m.post_rotation = v;
                                }
                            }
                            "RotationOrder" => {
                                if let Some(ord) = p.props.get(4).and_then(|x| x.as_i64()) {
                                    m.rotation_order = ord as i32;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                models.insert(id, m);
            }
            "AnimationCurveNode" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let mut cn = FbxCurveNode::default();
                if let Some(p70) = obj.child("Properties70") {
                    for p in &p70.children {
                        if p.name != "P" || p.props.len() < 5 {
                            continue;
                        }
                        let pname = p.props[0].as_str().unwrap_or("");
                        let val = p.props[4].as_f64();
                        match pname {
                            "d|X" => cn.default_xyz[0] = val,
                            "d|Y" => cn.default_xyz[1] = val,
                            "d|Z" => cn.default_xyz[2] = val,
                            _ => {}
                        }
                    }
                }
                curve_nodes.insert(id, cn);
            }
            "AnimationCurve" => {
                let id = obj.props.first().and_then(|p| p.as_i64()).unwrap_or(0);
                let times = obj
                    .child("KeyTime")
                    .and_then(|n| n.props.first())
                    .and_then(|p| match p {
                        FbxProp::I64Arr(v) => Some(v.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let values = obj
                    .child("KeyValueFloat")
                    .and_then(|n| n.props.first())
                    .and_then(|p| match p {
                        FbxProp::F32Arr(v) => Some(v.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                anim_curves.insert(id, FbxAnimCurve { times, values });
            }
            _ => {}
        }
    }

    // Parse OP animation connections
    let mut model_anim_nodes: HashMap<i64, [Option<i64>; 3]> = HashMap::new();
    for c in &connections.children {
        if c.name != "C" || c.props.len() < 3 {
            continue;
        }
        let kind = c.props[0].as_str().unwrap_or("");
        let child = c.props[1].as_i64().unwrap_or(0);
        let parent = c.props[2].as_i64().unwrap_or(0);
        if kind == "OP" && c.props.len() >= 4 {
            let prop = c.props[3].as_str().unwrap_or("");
            if curve_nodes.contains_key(&child) && models.contains_key(&parent) {
                let entry = model_anim_nodes.entry(parent).or_insert([None, None, None]);
                match prop {
                    "Lcl Translation" => entry[0] = Some(child),
                    "Lcl Rotation" => entry[1] = Some(child),
                    "Lcl Scaling" => entry[2] = Some(child),
                    _ => {}
                }
            } else if anim_curves.contains_key(&child) {
                if let Some(cn) = curve_nodes.get_mut(&parent) {
                    match prop {
                        "d|X" => cn.curves[0] = Some(child),
                        "d|Y" => cn.curves[1] = Some(child),
                        "d|Z" => cn.curves[2] = Some(child),
                        _ => {}
                    }
                }
            }
        }
    }

    // Map source LimbNode models by bone name
    let mut src_by_name: HashMap<&str, &FbxModel> = HashMap::new();
    for m in models.values() {
        if m.subclass == "LimbNode" {
            src_by_name.insert(m.name.as_str(), m);
        }
    }

    // Compute animation time bounds
    let mut min_tick = i64::MAX;
    let mut max_tick = i64::MIN;
    for curve in anim_curves.values() {
        if let (Some(&first), Some(&last)) = (curve.times.first(), curve.times.last()) {
            min_tick = min_tick.min(first);
            max_tick = max_tick.max(last);
        }
    }

    let fps = 30.0f32;
    let num_frames = if min_tick < max_tick {
        let dur = ((max_tick - min_tick) as f64) / FBX_TICKS_PER_SEC;
        ((dur * (fps as f64)).round() as usize).max(1) + 1
    } else {
        1
    };

    let sample_vec3 = |cn_id: Option<i64>, default: DVec3, t_ticks: i64| -> DVec3 {
        let Some(id) = cn_id else {
            return default;
        };
        let Some(cn) = curve_nodes.get(&id) else {
            return default;
        };
        let mut out = [default.x, default.y, default.z];
        for axis in 0..3 {
            if let Some(cid) = cn.curves[axis] {
                if let Some(curve) = anim_curves.get(&cid) {
                    if !curve.times.is_empty() {
                        out[axis] = curve.sample(t_ticks);
                        continue;
                    }
                }
            }
            if let Some(def_v) = cn.default_xyz[axis] {
                out[axis] = def_v;
            }
        }
        DVec3::new(out[0], out[1], out[2])
    };

    // Coordinate transform from FBX cm to simulation meters
    let m_fbx_to_sim = DMat4::from_translation(DVec3::new(0.0, -(y_offset_meters as f64), 0.0))
        * DMat4::from_scale(DVec3::splat(0.01));

    // Precompute target rest local TRS (in FBX cm) and inv_bind_sim (sim m -> bone cm) for each base bone
    let mut tgt_rest_t = Vec::with_capacity(base_bones.len());
    let mut tgt_rest_r = Vec::with_capacity(base_bones.len());
    let mut tgt_inv_bind = Vec::with_capacity(base_bones.len());
    for b in base_bones {
        let m_f32 = Mat4::from_cols_array(&b.rest_local);
        let m = DMat4::from_cols_array(&m_f32.to_cols_array().map(|v| v as f64));
        let (_s, r, t) = m.to_scale_rotation_translation();
        tgt_rest_t.push(t);
        tgt_rest_r.push(r);
        let ib_f32 = Mat4::from_cols_array(&b.inv_bind_world);
        tgt_inv_bind.push(DMat4::from_cols_array(&ib_f32.to_cols_array().map(|v| v as f64)));
    }

    // Leg-height ratio for root (`mixamorig:Hips`) translation retargeting
    let hip_scale = base_bones
        .iter()
        .enumerate()
        .find(|(_, b)| b.parent.is_none())
        .and_then(|(idx, b)| {
            let src = src_by_name.get(b.name.as_str())?;
            let src_y = src.lcl_translation.y.abs();
            let tgt_y = tgt_rest_t[idx].y.abs();
            if src_y > 10.0 && tgt_y > 10.0 {
                Some(tgt_y / src_y)
            } else {
                None
            }
        })
        .unwrap_or(1.0);

    let mut frames = Vec::with_capacity(num_frames);
    let mut world_pose_fbx = vec![DMat4::IDENTITY; base_bones.len()];

    for f in 0..num_frames {
        let t_ticks = if min_tick < max_tick {
            min_tick + (((f as f64) / (fps as f64)) * FBX_TICKS_PER_SEC).round() as i64
        } else {
            0
        };

        // Base bones are already topologically ordered (parent index < child index)
        for (b_idx, bone) in base_bones.iter().enumerate() {
            let local = if let Some(&src) = src_by_name.get(bone.name.as_str()) {
                let anim = model_anim_nodes
                    .get(&src.id)
                    .copied()
                    .unwrap_or([None, None, None]);
                let t_src = sample_vec3(anim[0], src.lcl_translation, t_ticks);
                let r_src = sample_vec3(anim[1], src.lcl_rotation, t_ticks);
                let s_src = sample_vec3(anim[2], src.lcl_scaling, t_ticks);

                // Extract source rest rotation and animated rotation (including Pre/PostRotation)
                let (_, q_src_rest, _) = src.rest_local_matrix().to_scale_rotation_translation();
                let (_, q_src_anim, _) = src
                    .local_matrix(t_src, r_src, s_src)
                    .to_scale_rotation_translation();

                // T-pose-invariant rotation delta applied on top of target bone's rest rotation
                let q_delta = q_src_rest.inverse() * q_src_anim;
                let q_tgt = (tgt_rest_r[b_idx] * q_delta).normalize();

                // Keep exact Genesis 8 bone lengths for non-root bones; scale root hip delta
                let t_tgt = if bone.parent.is_none() {
                    tgt_rest_t[b_idx] + (t_src - src.lcl_translation) * hip_scale
                } else {
                    tgt_rest_t[b_idx]
                };

                DMat4::from_rotation_translation(q_tgt, t_tgt)
            } else {
                DMat4::from_rotation_translation(tgt_rest_r[b_idx], tgt_rest_t[b_idx])
            };

            let parent_world = bone
                .parent
                .map(|p| world_pose_fbx[p])
                .unwrap_or(DMat4::IDENTITY);
            world_pose_fbx[b_idx] = parent_world * local;
        }

        let mut skin_matrices = Vec::with_capacity(base_bones.len());
        for b_idx in 0..base_bones.len() {
            // `tgt_inv_bind[b_idx]` is already `bind_world_fbx^-1 * m_sim_to_fbx`
            let skin_mat = m_fbx_to_sim * world_pose_fbx[b_idx] * tgt_inv_bind[b_idx];
            skin_matrices.push(dmat4_to_f32_cols(skin_mat));
        }
        frames.push(AnimationFrame { skin_matrices });
    }

    log::info!(
        "Retargeted extra FBX `{}`: {} frames @ {:.1} fps (hip_scale={:.3})",
        clip_name,
        frames.len(),
        fps,
        hip_scale
    );

    Ok(AnimationClip {
        name: clip_name,
        fps,
        frames,
    })
}
