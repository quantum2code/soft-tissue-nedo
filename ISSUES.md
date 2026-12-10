# Project Issues (`soft-tissue-nedo`)

> Note: GitHub's `POST /user/repos` and GraphQL `createRepository` endpoints returned `HTTP 500 Internal Server Error` during initial setup. These issues are tracked here and will be published to GitHub via `gh` once repo creation succeeds.

## Issue #1: Shared core data model, baked binary format, and LBS skinning (`crates/core`)
- Define `BakedSoftBody`, `TetMesh`, `Skeleton`, `AnimationClip`, `AnatomicalRegion`, and `MaterialParams`.
- Implement Linear Blend Skinning (LBS) for the kinematic inner core (`base-g8.obj`) driven by the 65-bone Mixamo skeleton from `Joyful Jump.fbx`.
- Provide binary serialization/deserialization (`bincode`) for fast startup.

## Issue #2: Asset baker — SubD reconciliation, layered volumetric tet-mesh, and FBX parser (`crates/baker`)
- Read ONLY from `/home/qcode/houdini-test/assets/`: `base-g8.obj` (SubD 1), `fat-body-gen8.obj` (SubD 2), and `Joyful Jump.fbx`.
- Reconstruct the exact SubD-0 base cage (`16,368` quads, `16,556` vertices) with exact 1-to-1 inner-core (`base`) to outer-skin (`fat`) vertex correspondence.
- Build a conformal volumetric tetrahedral shell (Dompierre prism-to-3-tet splitting) with anatomically varying soft-tissue thickness and material stiffness (Kim et al. SIGGRAPH 2017).
- Parse binary FBX 7700 (`Joyful Jump.fbx`) directly in Rust to extract skeleton hierarchy, bind pose, vertex skinning weights, and animation keyframes.

## Issue #3: Stable Neo-Hookean FEM incremental potential and VBD solver (`crates/sim`)
- Implement inversion-safe Stable Neo-Hookean elasticity (Smith et al. 2018), inertial potential, Rayleigh damping, and inner-core/floor penetration truncation.
- Compute exact analytic per-vertex gradients and 3x3 block Hessians.
- Implement graph-colored / Gauss-Seidel Vertex Block Descent (VBD) as the analytic baseline solver.
- Verify gradients and Hessians against finite differences in unit tests.

## Issue #4: NeDO (Neural Deformable Optimizer) GNN architecture and unsupervised trainer (`crates/sim`)
- Implement the lightweight GNN iterative optimizer from Zhou et al. (*NeDO*), taking local incremental-potential gradients, block Hessians, preconditioned Newton directions, and edge geometry to predict accelerated per-vertex descent updates.
- Interleave penetration truncation between NeDO iterations for penetration-free robustness.
- Implement a pure-Rust unsupervised training binary (`train_nedo`) that trains directly on the physical incremental potential loss without ground-truth supervision and exports `nedo_weights.bin`.

## Issue #5: Real-time `wgpu` + `egui` interactive 3D soft-tissue viewer (`crates/app`)
- Build a Vulkan/WebGPU 3D renderer with orbit/pan/zoom camera, smooth skin shading, X-ray inner-core visualization, and displacement/strain/thickness heatmaps.
- Add `egui` controls for live solver switching (NeDO vs VBD vs Rigid), energy/residual telemetry, `Joyful Jump` playback controls, material sliders, and interactive mouse poke/grab impulses.
