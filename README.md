# soft-tissue-nedo

Real-time volumetric human soft-tissue simulation in Rust (`wgpu` + `egui`), combining:

1. **Layered Volumetric Soft-Tissue Model** — Kim et al., *"Data-Driven Physics for Human Soft Tissue Animation"* (SIGGRAPH 2017): kinematic inner core (`base-g8.obj`) coupled to an anatomically varying volumetric tetrahedral soft-tissue shell up to the outer skin (`fat-body-gen8.obj`), driven by skeletal motion (`Joyful Jump.fbx`).
2. **NeDO (Neural Deformable Optimizer)** — Zhou et al., *"NeDO: Neural Deformable Optimizer"*: a lightweight learned iterative GNN optimizer trained unsupervised directly on the implicit Euler incremental potential, interleaved with penetration truncation, alongside an analytic **VBD (Vertex Block Descent)** baseline solver.

## Workspace Layout

- `crates/core` — Shared data structures, baked `.softbody` binary format, anatomical region parameters, and skeletal LBS skinning.
- `crates/baker` — Asset preprocessing CLI: reconciles SubD levels between `base-g8.obj` (SubD 1) and `fat-body-gen8.obj` (SubD 2) via exact SubD-0 cage reconstruction, builds a conformal prismatic tetrahedral soft-tissue shell, and extracts the Mixamo skeleton, skinning weights, and animation from `Joyful Jump.fbx`.
- `crates/sim` — Stable Neo-Hookean FEM incremental potential, Rayleigh damping, inner-core penetration truncation, analytic VBD solver, and NeDO GNN iterative optimizer (inference + pure-Rust unsupervised training).
- `crates/app` — Real-time 3D `wgpu` + `egui` viewer with solver switching (NeDO / VBD / Rigid), live energy/residual telemetry, X-ray inner core & wireframe overlays, and interactive poke/drag impulses.
