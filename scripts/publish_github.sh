#!/usr/bin/env bash
set -euo pipefail

REPO_NAME="${1:-soft-tissue-nedo}"

echo "Creating GitHub repo ${REPO_NAME} and pushing main..."
gh repo create "${REPO_NAME}" --public --source=. --remote=origin --push \
  --description "Volumetric human soft-tissue simulation in Rust (Kim et al. SIGGRAPH 2017 + NeDO Neural Deformable Optimizer)"

echo "Creating GitHub issues..."
gh issue create --title "Core data model, baked binary format, and LBS skinning (crates/core)" \
  --body "Shared BakedSoftBody schema, anatomical region materials (Kim et al. SIGGRAPH 2017), skeletal LBS skinning, and bincode serialization."

gh issue create --title "Asset baker: SubD reconciliation, layered volumetric tet-mesh, and FBX 7700 parser (crates/baker)" \
  --body "Reconstruct exact SubD-0 cage from base-g8.obj and fat-body-gen8.obj, generate conformal Dompierre prismatic tet shell, and parse Joyful Jump.fbx skeleton, weights, and animation."

gh issue create --title "Stable Neo-Hookean FEM incremental potential and graph-colored VBD solver (crates/sim)" \
  --body "Inversion-safe Stable Neo-Hookean elasticity (Smith et al. 2018), analytic gradients & SPD 3x3 block Hessians, Rayleigh damping, penetration truncation, and parallel graph-colored VBD."

gh issue create --title "NeDO (Neural Deformable Optimizer) GNN and pure-Rust unsupervised trainer (crates/sim)" \
  --body "Lightweight GNN iterative optimizer minimizing physical incremental potential with interleaved penetration truncation, plus pure-Rust unsupervised train_nedo CLI."

gh issue create --title "Real-time wgpu + egui 3D interactive soft-tissue viewer (crates/app)" \
  --body "Vulkan/WebGPU renderer with studio lighting, X-ray inner core view, displacement/strain/thickness/region heatmaps, live solver switching, telemetry, and interactive 3D poke impulses."

echo "Done!"
