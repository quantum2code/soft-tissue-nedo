use crate::fem::{
    enforce_penetration_constraints, solve_spd_3x3, unpinned_grad_and_diag_hess, FemMesh,
    TetPrevState,
};
use anyhow::Result;
use glam::Vec3;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use soft_core::BakedSoftBody;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

pub const NODE_IN_DIM: usize = 16;
pub const EDGE_IN_DIM: usize = 7;
pub const OUT_DIM: usize = 4;
pub const DEFAULT_HIDDEN_DIM: usize = 40;
pub const MAX_NEWTON_STEP: f32 = 0.05;
pub const MAX_RESIDUAL_STEP: f32 = 0.02;

#[inline]
fn silu(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    x * s
}

#[inline]
fn silu_deriv(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

/// Dense linear layer `y = W * x + b` with row-major weights `[out_dim, in_dim]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Linear {
    pub fn new_kaiming(in_dim: usize, out_dim: usize, rng: &mut StdRng) -> Self {
        let scale = (2.0 / in_dim as f32).sqrt() * 0.5;
        let w = (0..in_dim * out_dim)
            .map(|_| rng.gen_range(-scale..scale))
            .collect();
        let b = vec![0.0; out_dim];
        Self {
            in_dim,
            out_dim,
            w,
            b,
        }
    }

    pub fn new_small(in_dim: usize, out_dim: usize, scale: f32, rng: &mut StdRng) -> Self {
        let w = (0..in_dim * out_dim)
            .map(|_| rng.gen_range(-scale..scale))
            .collect();
        let b = vec![0.0; out_dim];
        Self {
            in_dim,
            out_dim,
            w,
            b,
        }
    }

    pub fn zeros(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            w: vec![0.0; in_dim * out_dim],
            b: vec![0.0; out_dim],
        }
    }

    pub fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }

    #[inline]
    pub fn forward(&self, x: &[f32], y: &mut [f32]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for k in 0..self.in_dim {
                acc += row[k] * x[k];
            }
            y[o] = acc;
        }
    }

    #[inline]
    pub fn forward_no_bias(&self, x: &[f32], y: &mut [f32]) {
        for o in 0..self.out_dim {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for k in 0..self.in_dim {
                acc += row[k] * x[k];
            }
            y[o] = acc;
        }
    }

    /// Backprop for `y = W * x + b`. Accumulates `dW, db` into `grad`, writes `dx` (overwriting).
    #[inline]
    pub fn backward(&self, x: &[f32], dy: &[f32], dx: &mut [f32], grad: &mut Linear) {
        dx.fill(0.0);
        for o in 0..self.out_dim {
            let dyo = dy[o];
            grad.b[o] += dyo;
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let grow = &mut grad.w[o * self.in_dim..(o + 1) * self.in_dim];
            for k in 0..self.in_dim {
                grow[k] += dyo * x[k];
                dx[k] += row[k] * dyo;
            }
        }
    }

    /// Backprop for `y = W * x` (no bias). Accumulates `dW` into `grad`, adds `dx` into `dx_acc`.
    #[inline]
    pub fn backward_no_bias_add(
        &self,
        x: &[f32],
        dy: &[f32],
        dx_acc: &mut [f32],
        grad: &mut Linear,
    ) {
        for o in 0..self.out_dim {
            let dyo = dy[o];
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let grow = &mut grad.w[o * self.in_dim..(o + 1) * self.in_dim];
            for k in 0..self.in_dim {
                grow[k] += dyo * x[k];
                dx_acc[k] += row[k] * dyo;
            }
        }
    }

    pub fn add_assign(&mut self, other: &Linear) {
        for (a, b) in self.w.iter_mut().zip(&other.w) {
            *a += *b;
        }
        for (a, b) in self.b.iter_mut().zip(&other.b) {
            *a += *b;
        }
    }

    pub fn zero_out(&mut self) {
        self.w.fill(0.0);
        self.b.fill(0.0);
    }
}

/// One Graph Message-Passing layer with factored edge MLP (`W_dst h_i + W_src h_j + W_edge e_ij + b`)
/// for 3x faster inference and exact backprop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpLayer {
    pub w_dst: Linear,  // H -> H (no bias)
    pub w_src: Linear,  // H -> H (no bias)
    pub w_edge: Linear, // EDGE_IN_DIM -> H (with bias)
    pub msg2: Linear,   // H -> H
    pub upd1: Linear,   // 2H -> H
    pub upd2: Linear,   // H -> H
}

impl MpLayer {
    pub fn new(h: usize, rng: &mut StdRng) -> Self {
        Self {
            w_dst: Linear::new_kaiming(h, h, rng),
            w_src: Linear::new_kaiming(h, h, rng),
            w_edge: Linear::new_kaiming(EDGE_IN_DIM, h, rng),
            msg2: Linear::new_kaiming(h, h, rng),
            upd1: Linear::new_kaiming(2 * h, h, rng),
            upd2: Linear::new_small(h, h, 0.05, rng),
        }
    }

    pub fn zeros(h: usize) -> Self {
        Self {
            w_dst: Linear::zeros(h, h),
            w_src: Linear::zeros(h, h),
            w_edge: Linear::zeros(EDGE_IN_DIM, h),
            msg2: Linear::zeros(h, h),
            upd1: Linear::zeros(2 * h, h),
            upd2: Linear::zeros(h, h),
        }
    }

    pub fn param_count(&self) -> usize {
        self.w_dst.w.len()
            + self.w_src.w.len()
            + self.w_edge.param_count()
            + self.msg2.param_count()
            + self.upd1.param_count()
            + self.upd2.param_count()
    }

    pub fn add_assign(&mut self, other: &MpLayer) {
        self.w_dst.add_assign(&other.w_dst);
        self.w_src.add_assign(&other.w_src);
        self.w_edge.add_assign(&other.w_edge);
        self.msg2.add_assign(&other.msg2);
        self.upd1.add_assign(&other.upd1);
        self.upd2.add_assign(&other.upd2);
    }

    pub fn zero_out(&mut self) {
        self.w_dst.zero_out();
        self.w_src.zero_out();
        self.w_edge.zero_out();
        self.msg2.zero_out();
        self.upd1.zero_out();
        self.upd2.zero_out();
    }
}

/// Serializable weights for the NeDO (Neural Deformable Optimizer) GNN.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NedoWeights {
    pub hidden_dim: usize,
    pub enc1: Linear,
    pub enc2: Linear,
    pub mp_layers: Vec<MpLayer>,
    pub head1: Linear,
    pub head2: Linear,
}

impl NedoWeights {
    /// Initialize NeDO weights so that at step 0, `dx_i ≈ 0.62 * d_newton_i`,
    /// which is a safe, well-conditioned descent direction even before training.
    pub fn new_random(hidden_dim: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let enc1 = Linear::new_kaiming(NODE_IN_DIM, hidden_dim, &mut rng);
        let enc2 = Linear::new_kaiming(hidden_dim, hidden_dim, &mut rng);
        let mp_layers = vec![
            MpLayer::new(hidden_dim, &mut rng),
            MpLayer::new(hidden_dim, &mut rng),
        ];
        let head1 = Linear::new_kaiming(hidden_dim, hidden_dim, &mut rng);
        let mut head2 = Linear::new_small(hidden_dim, OUT_DIM, 1e-3, &mut rng);
        // s = 0.9 * tanh(-0.45) ≈ -0.38 -> 1 + s ≈ 0.62 (safe Jacobi-Newton damping at init)
        head2.b[0] = -0.45;
        Self {
            hidden_dim,
            enc1,
            enc2,
            mp_layers,
            head1,
            head2,
        }
    }

    pub fn zeros_like(&self) -> Self {
        Self {
            hidden_dim: self.hidden_dim,
            enc1: Linear::zeros(self.enc1.in_dim, self.enc1.out_dim),
            enc2: Linear::zeros(self.enc2.in_dim, self.enc2.out_dim),
            mp_layers: self
                .mp_layers
                .iter()
                .map(|_| MpLayer::zeros(self.hidden_dim))
                .collect(),
            head1: Linear::zeros(self.head1.in_dim, self.head1.out_dim),
            head2: Linear::zeros(self.head2.in_dim, self.head2.out_dim),
        }
    }

    pub fn zero_out(&mut self) {
        self.enc1.zero_out();
        self.enc2.zero_out();
        for l in &mut self.mp_layers {
            l.zero_out();
        }
        self.head1.zero_out();
        self.head2.zero_out();
    }

    pub fn add_assign(&mut self, other: &NedoWeights) {
        self.enc1.add_assign(&other.enc1);
        self.enc2.add_assign(&other.enc2);
        for (a, b) in self.mp_layers.iter_mut().zip(&other.mp_layers) {
            a.add_assign(b);
        }
        self.head1.add_assign(&other.head1);
        self.head2.add_assign(&other.head2);
    }

    pub fn param_count(&self) -> usize {
        self.enc1.param_count()
            + self.enc2.param_count()
            + self.mp_layers.iter().map(|l| l.param_count()).sum::<usize>()
            + self.head1.param_count()
            + self.head2.param_count()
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
        let weights = bincode::deserialize_from(reader)?;
        Ok(weights)
    }

    /// Flatten all active trainable parameters into a contiguous vector.
    pub fn to_flat_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.param_count());
        out.extend_from_slice(&self.enc1.w);
        out.extend_from_slice(&self.enc1.b);
        out.extend_from_slice(&self.enc2.w);
        out.extend_from_slice(&self.enc2.b);
        for l in &self.mp_layers {
            out.extend_from_slice(&l.w_dst.w);
            out.extend_from_slice(&l.w_src.w);
            out.extend_from_slice(&l.w_edge.w);
            out.extend_from_slice(&l.w_edge.b);
            out.extend_from_slice(&l.msg2.w);
            out.extend_from_slice(&l.msg2.b);
            out.extend_from_slice(&l.upd1.w);
            out.extend_from_slice(&l.upd1.b);
            out.extend_from_slice(&l.upd2.w);
            out.extend_from_slice(&l.upd2.b);
        }
        out.extend_from_slice(&self.head1.w);
        out.extend_from_slice(&self.head1.b);
        out.extend_from_slice(&self.head2.w);
        out.extend_from_slice(&self.head2.b);
        out
    }

    /// Copy flat parameter vector back into structured weights.
    pub fn from_flat_slice(&mut self, data: &[f32]) {
        let mut offset = 0usize;
        let mut take = |dst: &mut [f32]| {
            dst.copy_from_slice(&data[offset..offset + dst.len()]);
            offset += dst.len();
        };
        take(&mut self.enc1.w);
        take(&mut self.enc1.b);
        take(&mut self.enc2.w);
        take(&mut self.enc2.b);
        for l in &mut self.mp_layers {
            take(&mut l.w_dst.w);
            take(&mut l.w_src.w);
            take(&mut l.w_edge.w);
            take(&mut l.w_edge.b);
            take(&mut l.msg2.w);
            take(&mut l.msg2.b);
            take(&mut l.upd1.w);
            take(&mut l.upd1.b);
            take(&mut l.upd2.w);
            take(&mut l.upd2.b);
        }
        take(&mut self.head1.w);
        take(&mut self.head1.b);
        take(&mut self.head2.w);
        take(&mut self.head2.b);
        debug_assert_eq!(offset, data.len());
    }
}

/// CSR adjacency graph over unpinned vertices for fast parallel message passing.
#[derive(Debug, Clone)]
pub struct NedoGraph {
    pub num_nodes: usize,
    /// CSR row pointers (length `num_nodes + 1`). Edges for receiver node `i` are in `row_ptr[i]..row_ptr[i+1]`.
    pub row_ptr: Vec<usize>,
    /// Sender node index `j` (in `0..num_nodes`) for each directed edge.
    pub src_idx: Vec<usize>,
    /// Rest-pose Euclidean edge length (meters) for each directed edge.
    pub rest_len: Vec<f32>,
    /// `1.0 / degree[i].max(1)` for mean aggregation.
    pub inv_deg: Vec<f32>,
    /// Tissue thickness (meters) for each unpinned node.
    pub node_thickness: Vec<f32>,
}

impl NedoGraph {
    pub fn from_model(model: &BakedSoftBody, mesh: &FemMesh) -> Self {
        let n = mesh.unpinned_verts.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

        let mut add_undirected = |v0: usize, v1: usize| {
            if let (Some(u0), Some(u1)) = (mesh.vert_to_unpinned[v0], mesh.vert_to_unpinned[v1]) {
                if u0 != u1 {
                    adj[u0].push(u1);
                    adj[u1].push(u0);
                }
            }
        };

        // Edges from outer skin triangles
        for tri in &model.outer_triangles {
            add_undirected(tri[0] as usize, tri[1] as usize);
            add_undirected(tri[1] as usize, tri[2] as usize);
            add_undirected(tri[2] as usize, tri[0] as usize);
        }

        // Edges from volumetric tetrahedra
        for tet in &mesh.tets {
            for a in 0..4 {
                for b in (a + 1)..4 {
                    add_undirected(tet.verts[a], tet.verts[b]);
                }
            }
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut src_idx = Vec::new();
        let mut rest_len = Vec::new();
        let mut inv_deg = Vec::with_capacity(n);

        row_ptr.push(0);
        for (i, nbrs) in adj.iter_mut().enumerate() {
            nbrs.sort_unstable();
            nbrs.dedup();
            let vi = mesh.unpinned_verts[i];
            let pi = Vec3::from_array(model.rest_positions[vi]);
            for &j in nbrs.iter() {
                let vj = mesh.unpinned_verts[j];
                let pj = Vec3::from_array(model.rest_positions[vj]);
                src_idx.push(j);
                rest_len.push((pj - pi).length());
            }
            let deg = nbrs.len();
            inv_deg.push(if deg > 0 { 1.0 / deg as f32 } else { 0.0 });
            row_ptr.push(src_idx.len());
        }

        let node_thickness = mesh
            .unpinned_verts
            .iter()
            .map(|&v| {
                if model.num_surface_verts > 0 {
                    model
                        .surface_thickness
                        .get(v % model.num_surface_verts)
                        .copied()
                        .unwrap_or(0.02)
                } else {
                    0.02
                }
            })
            .collect();

        Self {
            num_nodes: n,
            row_ptr,
            src_idx,
            rest_len,
            inv_deg,
            node_thickness,
        }
    }

    pub fn num_edges(&self) -> usize {
        self.src_idx.len()
    }
}

/// Precomputed per-iteration physical features fed to NeDO.
pub struct NedoFeatures {
    pub node_in: Vec<[f32; NODE_IN_DIM]>,
    pub edge_in: Vec<[f32; EDGE_IN_DIM]>,
    pub d_newton: Vec<Vec3>,
}

/// Build local physical features for all unpinned nodes and edges in parallel.
#[allow(clippy::too_many_arguments)]
pub fn build_features(
    mesh: &FemMesh,
    graph: &NedoGraph,
    x: &[Vec3],
    x_tilde: &[Vec3],
    velocities: &[Vec3],
    prev_tets: Option<&[TetPrevState]>,
    dt: f32,
    stiffness_scale: f32,
    damping_scale: f32,
) -> NedoFeatures {
    let n = graph.num_nodes;
    let (grads, hessians) = unpinned_grad_and_diag_hess(
        mesh,
        x,
        x_tilde,
        prev_tets,
        dt,
        stiffness_scale,
        damping_scale,
    );

    let max_step_sq = MAX_NEWTON_STEP * MAX_NEWTON_STEP;
    let node_data: Vec<([f32; NODE_IN_DIM], Vec3)> = (0..n)
        .into_par_iter()
        .map(|u| {
            let v = mesh.unpinned_verts[u];
            let g = grads[u];
            let h = hessians[u];
            let mut dn = solve_spd_3x3(h, -g);
            let dn_len2 = dn.length_squared();
            if dn_len2 > max_step_sq {
                dn *= MAX_NEWTON_STEP / dn_len2.sqrt();
            }

            let g_norm = g.length();
            let g_dir = g / (1.0 + g_norm);
            let dn_cm = dn * 100.0;
            let dx_tilde_cm = (x[v] - x_tilde[v]) * 100.0;
            let vel = velocities[v];
            let log_g = g_norm.ln_1p();
            let trace_h = ((h.x_axis.x + h.y_axis.y + h.z_axis.z) / 3.0)
                .max(0.0)
                .ln_1p();
            let thick = graph.node_thickness[u] * 10.0;
            let inv_m = mesh.inv_masses[v].ln_1p();

            let feat = [
                g_dir.x,
                g_dir.y,
                g_dir.z,
                dn_cm.x,
                dn_cm.y,
                dn_cm.z,
                dx_tilde_cm.x,
                dx_tilde_cm.y,
                dx_tilde_cm.z,
                vel.x,
                vel.y,
                vel.z,
                log_g,
                trace_h,
                thick,
                inv_m,
            ];
            (feat, dn)
        })
        .collect();

    let mut node_in = Vec::with_capacity(n);
    let mut d_newton = Vec::with_capacity(n);
    for (f, dn) in node_data {
        node_in.push(f);
        d_newton.push(dn);
    }

    // Build edge features in parallel per destination node
    let mut edge_in = vec![[0.0f32; EDGE_IN_DIM]; graph.num_edges()];
    let edge_chunks: Vec<Vec<[f32; EDGE_IN_DIM]>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let vi = mesh.unpinned_verts[i];
            let xi = x[vi];
            let dni = d_newton[i];
            let start = graph.row_ptr[i];
            let end = graph.row_ptr[i + 1];
            let mut local = Vec::with_capacity(end - start);
            for e in start..end {
                let j = graph.src_idx[e];
                let vj = mesh.unpinned_verts[j];
                let rel_x = (x[vj] - xi) * 10.0;
                let rel_dn = (d_newton[j] - dni) * 100.0;
                local.push([
                    rel_x.x,
                    rel_x.y,
                    rel_x.z,
                    graph.rest_len[e] * 10.0,
                    rel_dn.x,
                    rel_dn.y,
                    rel_dn.z,
                ]);
            }
            local
        })
        .collect();

    for (i, chunk) in edge_chunks.into_iter().enumerate() {
        let start = graph.row_ptr[i];
        edge_in[start..start + chunk.len()].copy_from_slice(&chunk);
    }

    NedoFeatures {
        node_in,
        edge_in,
        d_newton,
    }
}

/// Saved intermediate activations for exact reverse-mode backprop through one NeDO step.
pub struct MpCache {
    pub h_in: Vec<f32>,       // N * H
    pub pre_edge: Vec<f32>,   // E * H
    pub act_edge: Vec<f32>,   // E * H
    pub pre_msg2: Vec<f32>,   // E * H
    pub agg: Vec<f32>,        // N * H
    pub pre_upd1: Vec<f32>,   // N * H
    pub act_upd1: Vec<f32>,   // N * H
}

pub struct ForwardCache {
    pub pre_enc1: Vec<f32>,   // N * H
    pub act_enc1: Vec<f32>,   // N * H
    pub pre_enc2: Vec<f32>,   // N * H
    pub h0: Vec<f32>,         // N * H
    pub mp_caches: Vec<MpCache>,
    pub h_final: Vec<f32>,    // N * H
    pub pre_head1: Vec<f32>,  // N * H
    pub act_head1: Vec<f32>,  // N * H
    pub raw_out: Vec<[f32; OUT_DIM]>,
}

/// Fast inference-only forward pass: predicts per-unpinned-vertex descent step `dx_i`.
pub fn forward_infer(
    weights: &NedoWeights,
    graph: &NedoGraph,
    feats: &NedoFeatures,
) -> Vec<Vec3> {
    let n = graph.num_nodes;
    if n == 0 {
        return Vec::new();
    }
    let h = weights.hidden_dim;

    // 1. Node encoder
    let mut h_cur = vec![0.0f32; n * h];
    h_cur
        .par_chunks_mut(h)
        .enumerate()
        .for_each(|(i, dst)| {
            let mut tmp = vec![0.0f32; h];
            weights.enc1.forward(&feats.node_in[i], &mut tmp);
            for v in &mut tmp {
                *v = silu(*v);
            }
            weights.enc2.forward(&tmp, dst);
            for v in dst.iter_mut() {
                *v = silu(*v);
            }
        });

    // 2. Message passing layers
    let mut dst_proj = vec![0.0f32; n * h];
    let mut src_proj = vec![0.0f32; n * h];
    let mut h_next = vec![0.0f32; n * h];

    for layer in &weights.mp_layers {
        dst_proj
            .par_chunks_mut(h)
            .enumerate()
            .for_each(|(i, out)| {
                layer.w_dst.forward_no_bias(&h_cur[i * h..(i + 1) * h], out);
            });
        src_proj
            .par_chunks_mut(h)
            .enumerate()
            .for_each(|(i, out)| {
                layer.w_src.forward_no_bias(&h_cur[i * h..(i + 1) * h], out);
            });

        h_next
            .par_chunks_mut(h)
            .enumerate()
            .for_each(|(i, out_h)| {
                let start = graph.row_ptr[i];
                let end = graph.row_ptr[i + 1];
                let inv_deg = graph.inv_deg[i];
                let dp = &dst_proj[i * h..(i + 1) * h];

                let mut agg = vec![0.0f32; h];
                let mut e_buf = vec![0.0f32; h];
                let mut m_buf = vec![0.0f32; h];

                for e in start..end {
                    let j = graph.src_idx[e];
                    let sp = &src_proj[j * h..(j + 1) * h];
                    layer.w_edge.forward(&feats.edge_in[e], &mut e_buf);
                    for k in 0..h {
                        e_buf[k] = silu(e_buf[k] + dp[k] + sp[k]);
                    }
                    layer.msg2.forward(&e_buf, &mut m_buf);
                    for k in 0..h {
                        agg[k] += silu(m_buf[k]);
                    }
                }
                for k in 0..h {
                    agg[k] *= inv_deg;
                }

                // Node update MLP
                let mut cat = vec![0.0f32; 2 * h];
                cat[..h].copy_from_slice(&h_cur[i * h..(i + 1) * h]);
                cat[h..].copy_from_slice(&agg);
                let mut u1 = vec![0.0f32; h];
                layer.upd1.forward(&cat, &mut u1);
                for v in &mut u1 {
                    *v = silu(*v);
                }
                layer.upd2.forward(&u1, out_h);
                let hi = &h_cur[i * h..(i + 1) * h];
                for k in 0..h {
                    out_h[k] += hi[k];
                }
            });

        std::mem::swap(&mut h_cur, &mut h_next);
    }

    // 3. Output head
    (0..n)
        .into_par_iter()
        .map(|i| {
            let mut h1 = vec![0.0f32; h];
            weights.head1.forward(&h_cur[i * h..(i + 1) * h], &mut h1);
            for v in &mut h1 {
                *v = silu(*v);
            }
            let mut raw = [0.0f32; OUT_DIM];
            weights.head2.forward(&h1, &mut raw);
            let s = 0.9 * raw[0].tanh();
            let r = Vec3::new(
                MAX_RESIDUAL_STEP * raw[1].tanh(),
                MAX_RESIDUAL_STEP * raw[2].tanh(),
                MAX_RESIDUAL_STEP * raw[3].tanh(),
            );
            feats.d_newton[i] * (1.0 + s) + r
        })
        .collect()
}

/// Forward pass saving all intermediate activations for exact reverse-mode backprop.
pub fn forward_train(
    weights: &NedoWeights,
    graph: &NedoGraph,
    feats: &NedoFeatures,
) -> (Vec<Vec3>, ForwardCache) {
    let n = graph.num_nodes;
    let h = weights.hidden_dim;
    let e_cnt = graph.num_edges();

    let mut pre_enc1 = vec![0.0f32; n * h];
    let mut act_enc1 = vec![0.0f32; n * h];
    let mut pre_enc2 = vec![0.0f32; n * h];
    let mut h0 = vec![0.0f32; n * h];

    for i in 0..n {
        let s = i * h;
        let e = s + h;
        weights.enc1.forward(&feats.node_in[i], &mut pre_enc1[s..e]);
        for k in 0..h {
            act_enc1[s + k] = silu(pre_enc1[s + k]);
        }
        weights.enc2.forward(&act_enc1[s..e], &mut pre_enc2[s..e]);
        for k in 0..h {
            h0[s + k] = silu(pre_enc2[s + k]);
        }
    }

    let mut h_cur = h0.clone();
    let mut mp_caches = Vec::with_capacity(weights.mp_layers.len());

    for layer in &weights.mp_layers {
        let mut dst_proj = vec![0.0f32; n * h];
        let mut src_proj = vec![0.0f32; n * h];
        for i in 0..n {
            let s = i * h;
            let e = s + h;
            layer.w_dst.forward_no_bias(&h_cur[s..e], &mut dst_proj[s..e]);
            layer.w_src.forward_no_bias(&h_cur[s..e], &mut src_proj[s..e]);
        }

        let mut pre_edge = vec![0.0f32; e_cnt * h];
        let mut act_edge = vec![0.0f32; e_cnt * h];
        let mut pre_msg2 = vec![0.0f32; e_cnt * h];
        let mut agg = vec![0.0f32; n * h];
        let mut pre_upd1 = vec![0.0f32; n * h];
        let mut act_upd1 = vec![0.0f32; n * h];
        let mut h_next = vec![0.0f32; n * h];

        let mut cat = vec![0.0f32; 2 * h];
        for i in 0..n {
            let start = graph.row_ptr[i];
            let end = graph.row_ptr[i + 1];
            let inv_deg = graph.inv_deg[i];
            let dp = &dst_proj[i * h..(i + 1) * h];
            let agg_i = &mut agg[i * h..(i + 1) * h];

            for e in start..end {
                let j = graph.src_idx[e];
                let sp = &src_proj[j * h..(j + 1) * h];
                let es = e * h;
                let ee = es + h;
                layer.w_edge.forward(&feats.edge_in[e], &mut pre_edge[es..ee]);
                for k in 0..h {
                    pre_edge[es + k] += dp[k] + sp[k];
                    act_edge[es + k] = silu(pre_edge[es + k]);
                }
                layer.msg2.forward(&act_edge[es..ee], &mut pre_msg2[es..ee]);
                for k in 0..h {
                    agg_i[k] += silu(pre_msg2[es + k]);
                }
            }
            for k in 0..h {
                agg_i[k] *= inv_deg;
            }

            let ns = i * h;
            let ne = ns + h;
            cat[..h].copy_from_slice(&h_cur[ns..ne]);
            cat[h..].copy_from_slice(&agg[ns..ne]);
            layer.upd1.forward(&cat, &mut pre_upd1[ns..ne]);
            for k in 0..h {
                act_upd1[ns + k] = silu(pre_upd1[ns + k]);
            }
            layer.upd2.forward(&act_upd1[ns..ne], &mut h_next[ns..ne]);
            for k in 0..h {
                h_next[ns + k] += h_cur[ns + k];
            }
        }

        mp_caches.push(MpCache {
            h_in: h_cur,
            pre_edge,
            act_edge,
            pre_msg2,
            agg,
            pre_upd1,
            act_upd1,
        });
        h_cur = h_next;
    }

    let mut pre_head1 = vec![0.0f32; n * h];
    let mut act_head1 = vec![0.0f32; n * h];
    let mut raw_out = vec![[0.0f32; OUT_DIM]; n];
    let mut dx = Vec::with_capacity(n);

    for i in 0..n {
        let s = i * h;
        let e = s + h;
        weights.head1.forward(&h_cur[s..e], &mut pre_head1[s..e]);
        for k in 0..h {
            act_head1[s + k] = silu(pre_head1[s + k]);
        }
        weights.head2.forward(&act_head1[s..e], &mut raw_out[i]);
        let sc = 0.9 * raw_out[i][0].tanh();
        let r = Vec3::new(
            MAX_RESIDUAL_STEP * raw_out[i][1].tanh(),
            MAX_RESIDUAL_STEP * raw_out[i][2].tanh(),
            MAX_RESIDUAL_STEP * raw_out[i][3].tanh(),
        );
        dx.push(feats.d_newton[i] * (1.0 + sc) + r);
    }

    let cache = ForwardCache {
        pre_enc1,
        act_enc1,
        pre_enc2,
        h0,
        mp_caches,
        h_final: h_cur,
        pre_head1,
        act_head1,
        raw_out,
    };

    (dx, cache)
}

/// Exact reverse-mode backpropagation through one NeDO forward pass.
/// `d_dx[u] = dL / d(dx_u)` (for unsupervised physical loss `L = E(x + dx)`, this is simply `grad E(x + dx)`).
/// Accumulates parameter gradients into `grads`.
pub fn backward_train(
    weights: &NedoWeights,
    graph: &NedoGraph,
    feats: &NedoFeatures,
    cache: &ForwardCache,
    d_dx: &[Vec3],
    grads: &mut NedoWeights,
) {
    let n = graph.num_nodes;
    if n == 0 {
        return;
    }
    let h = weights.hidden_dim;

    // 3. Backprop through output head
    let mut d_h = vec![0.0f32; n * h];
    let mut d_act_h1 = vec![0.0f32; h];
    let mut d_pre_h1 = vec![0.0f32; h];
    let mut d_raw = [0.0f32; OUT_DIM];

    for i in 0..n {
        let s = i * h;
        let e = s + h;
        let g = d_dx[i];
        let raw = cache.raw_out[i];

        let t0 = raw[0].tanh();
        let t1 = raw[1].tanh();
        let t2 = raw[2].tanh();
        let t3 = raw[3].tanh();

        d_raw[0] = g.dot(feats.d_newton[i]) * 0.9 * (1.0 - t0 * t0);
        d_raw[1] = g.x * MAX_RESIDUAL_STEP * (1.0 - t1 * t1);
        d_raw[2] = g.y * MAX_RESIDUAL_STEP * (1.0 - t2 * t2);
        d_raw[3] = g.z * MAX_RESIDUAL_STEP * (1.0 - t3 * t3);

        weights.head2.backward(
            &cache.act_head1[s..e],
            &d_raw,
            &mut d_act_h1,
            &mut grads.head2,
        );
        for k in 0..h {
            d_pre_h1[k] = d_act_h1[k] * silu_deriv(cache.pre_head1[s + k]);
        }
        weights.head1.backward(
            &cache.h_final[s..e],
            &d_pre_h1,
            &mut d_h[s..e],
            &mut grads.head1,
        );
    }

    // 2. Backprop through MP layers in reverse order
    let mut cat = vec![0.0f32; 2 * h];
    let mut d_cat = vec![0.0f32; 2 * h];
    let mut d_act_u1 = vec![0.0f32; h];
    let mut d_pre_u1 = vec![0.0f32; h];
    let mut d_pre_msg2 = vec![0.0f32; h];
    let mut d_act_edge = vec![0.0f32; h];
    let mut d_pre_edge = vec![0.0f32; h];
    let mut d_edge_in_dummy = [0.0f32; EDGE_IN_DIM];

    for l in (0..weights.mp_layers.len()).rev() {
        let layer = &weights.mp_layers[l];
        let lgrad = &mut grads.mp_layers[l];
        let mc = &cache.mp_caches[l];

        let mut d_h_prev = d_h.clone(); // residual path: h_next = h_in + upd2(...)
        let mut d_dst_proj = vec![0.0f32; n * h];
        let mut d_src_proj = vec![0.0f32; n * h];

        for i in 0..n {
            let ns = i * h;
            let ne = ns + h;
            let d_out_i = &d_h[ns..ne];

            layer.upd2.backward(
                &mc.act_upd1[ns..ne],
                d_out_i,
                &mut d_act_u1,
                &mut lgrad.upd2,
            );
            for k in 0..h {
                d_pre_u1[k] = d_act_u1[k] * silu_deriv(mc.pre_upd1[ns + k]);
            }
            cat[..h].copy_from_slice(&mc.h_in[ns..ne]);
            cat[h..].copy_from_slice(&mc.agg[ns..ne]);
            layer.upd1.backward(&cat, &d_pre_u1, &mut d_cat, &mut lgrad.upd1);

            for k in 0..h {
                d_h_prev[ns + k] += d_cat[k];
            }

            let inv_deg = graph.inv_deg[i];
            let start = graph.row_ptr[i];
            let end = graph.row_ptr[i + 1];

            for e in start..end {
                let j = graph.src_idx[e];
                let es = e * h;
                let ee = es + h;
                for k in 0..h {
                    let d_msg = d_cat[h + k] * inv_deg;
                    d_pre_msg2[k] = d_msg * silu_deriv(mc.pre_msg2[es + k]);
                }
                layer.msg2.backward(
                    &mc.act_edge[es..ee],
                    &d_pre_msg2,
                    &mut d_act_edge,
                    &mut lgrad.msg2,
                );
                for k in 0..h {
                    d_pre_edge[k] = d_act_edge[k] * silu_deriv(mc.pre_edge[es + k]);
                }
                layer.w_edge.backward(
                    &feats.edge_in[e],
                    &d_pre_edge,
                    &mut d_edge_in_dummy,
                    &mut lgrad.w_edge,
                );
                let dp = &mut d_dst_proj[ns..ne];
                let sp = &mut d_src_proj[j * h..(j + 1) * h];
                for k in 0..h {
                    dp[k] += d_pre_edge[k];
                    sp[k] += d_pre_edge[k];
                }
            }
        }

        // Backprop w_dst and w_src into d_h_prev
        for i in 0..n {
            let ns = i * h;
            let ne = ns + h;
            layer.w_dst.backward_no_bias_add(
                &mc.h_in[ns..ne],
                &d_dst_proj[ns..ne],
                &mut d_h_prev[ns..ne],
                &mut lgrad.w_dst,
            );
            layer.w_src.backward_no_bias_add(
                &mc.h_in[ns..ne],
                &d_src_proj[ns..ne],
                &mut d_h_prev[ns..ne],
                &mut lgrad.w_src,
            );
        }

        d_h = d_h_prev;
    }

    // 1. Backprop through node encoder
    let mut d_pre_e2 = vec![0.0f32; h];
    let mut d_act_e1 = vec![0.0f32; h];
    let mut d_pre_e1 = vec![0.0f32; h];
    let mut d_in_dummy = [0.0f32; NODE_IN_DIM];

    for i in 0..n {
        let s = i * h;
        let e = s + h;
        for k in 0..h {
            d_pre_e2[k] = d_h[s + k] * silu_deriv(cache.pre_enc2[s + k]);
        }
        weights.enc2.backward(
            &cache.act_enc1[s..e],
            &d_pre_e2,
            &mut d_act_e1,
            &mut grads.enc2,
        );
        for k in 0..h {
            d_pre_e1[k] = d_act_e1[k] * silu_deriv(cache.pre_enc1[s + k]);
        }
        weights.enc1.backward(
            &feats.node_in[i],
            &d_pre_e1,
            &mut d_in_dummy,
            &mut grads.enc1,
        );
    }
}

/// NeDO solver wrapper holding the graph and learned weights.
#[derive(Debug, Clone)]
pub struct NedoSolver {
    pub graph: NedoGraph,
    pub weights: NedoWeights,
    pub has_loaded_weights: bool,
}

impl NedoSolver {
    pub fn new(model: &BakedSoftBody, mesh: &FemMesh) -> Self {
        let graph = NedoGraph::from_model(model, mesh);
        let weights = NedoWeights::new_random(DEFAULT_HIDDEN_DIM, 42);
        Self {
            graph,
            weights,
            has_loaded_weights: false,
        }
    }

    pub fn load_weights<P: AsRef<Path>>(&mut self, path: P) -> Result<()> {
        let w = NedoWeights::load_from_file(path)?;
        self.weights = w;
        self.has_loaded_weights = true;
        Ok(())
    }

    /// Perform `iterations` NeDO steps, interleaving inner-core penetration truncation
    /// and floor clamping after every iteration.
    #[allow(clippy::too_many_arguments)]
    pub fn solve(
        &self,
        mesh: &FemMesh,
        x: &mut [Vec3],
        x_tilde: &[Vec3],
        velocities: &[Vec3],
        prev_tets: Option<&[TetPrevState]>,
        inner_skinned_normals: &[Vec3],
        dt: f32,
        iterations: usize,
        stiffness_scale: f32,
        damping_scale: f32,
        core_penetration_eps: f32,
        floor_y: f32,
    ) {
        if self.graph.num_nodes == 0 {
            return;
        }
        for _ in 0..iterations {
            let feats = build_features(
                mesh,
                &self.graph,
                x,
                x_tilde,
                velocities,
                prev_tets,
                dt,
                stiffness_scale,
                damping_scale,
            );
            let dx = forward_infer(&self.weights, &self.graph, &feats);
            for (u, &step) in dx.iter().enumerate() {
                let v = mesh.unpinned_verts[u];
                x[v] += step;
            }
            enforce_penetration_constraints(
                x,
                mesh.num_surface_verts,
                &mesh.is_pinned,
                inner_skinned_normals,
                core_penetration_eps,
                floor_y,
            );
        }
    }
}

/// Simple Adam optimizer for flat parameter vectors with gradient clipping.
pub struct AdamOptimizer {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub grad_clip_norm: f32,
    pub step_count: usize,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamOptimizer {
    pub fn new(num_params: usize, lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_clip_norm: 5.0,
            step_count: 0,
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
        }
    }

    pub fn step(&mut self, weights: &mut NedoWeights, grads: &NedoWeights) -> f32 {
        self.step_count += 1;
        let mut params = weights.to_flat_vec();
        let mut g = grads.to_flat_vec();

        let norm_sq: f32 = g.iter().map(|&x| x * x).sum();
        let norm = norm_sq.sqrt();
        if norm > self.grad_clip_norm && norm.is_finite() {
            let scale = self.grad_clip_norm / norm;
            for x in &mut g {
                *x *= scale;
            }
        }

        let b1_corr = 1.0 - self.beta1.powi(self.step_count as i32);
        let b2_corr = 1.0 - self.beta2.powi(self.step_count as i32);

        for i in 0..params.len() {
            let gi = if g[i].is_finite() { g[i] } else { 0.0 };
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * gi;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * gi * gi;
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }

        weights.from_flat_slice(&params);
        norm
    }
}
