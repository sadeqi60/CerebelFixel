<div align="center">

# CerebelFixel

### *Rust WASM + WebGPU Cerebellar Ataxia Multi-Atlas DBS Localization, Orientation & Connectomics Studio*

[![Rust Engine](https://img.shields.io/badge/Rust_WASM_Engine-208KB_Zero--Copy-b7410e?style=for-the-badge)](#rust-wasm--webgpu-registration-engines)
[![WebGPU](https://img.shields.io/badge/WebGPU_WGSL_+_ONNX-FP16_Compute-FA4616?style=for-the-badge)](#rust-wasm--webgpu-registration-engines)
[![Atlases](https://img.shields.io/badge/5_MNI_Atlases-104_3D_Structures-0021A5?style=for-the-badge)](#integrated-cerebellar--ataxia-atlases)
[![Privacy](https://img.shields.io/badge/100%25_Client--Side-Zero_PHI_Upload-0d9488?style=for-the-badge)](#end-to-end-client-side-pipeline)

*Exact CerebelFixel Web Application Interface powered by a Zero-Dependency Rust WebAssembly + Native WebGPU WGSL Compute Engine*

</div>

---

## Rust WASM + WebGPU Registration & Normalization Engines

Every co-registration and normalization stage runs 100% locally in-browser via compiled **Rust WebAssembly (`cerebelfocus_engine.wasm`)** + **WebGPU WGSL Compute Shaders (`webgpu_engine.js`)** + **ONNX Runtime WebGPU**:

| Engine | Core Algorithm | Co-Reg | Norm (MNI152) | Acceleration |
|---|---|---|---|---|
| **Rust 6-DOF Rigid / 12-DOF Affine** | Global 3D basin search + multi-res NMI + infratentorial ROI + brain-shift pass | ✓ | ✓ | Rust WASM |
| **Rust Native ANTs SyN** | Multi-resolution Symmetric Normalization ($\phi_1, \phi_2$ midpoint LNCC + fluid/elastic Gaussian regularization + diffeomorphic inversion $\phi_2 \circ \phi_1^{-1}$) | ✓ | ✓ | Rust WASM |
| **FireANTs** | Adaptive **Riemannian Adam** optimization directly on $\text{Diff}(\Omega)$ with Lie-group composition | ✓ | ✓ | **WebGPU WGSL** + Rust WASM |
| **Rust Elastix** | Multi-resolution **Cubic B-Spline FFD** control lattice + **Adaptive Stochastic Gradient Descent (ASGD)** + 3D Bending Energy penalty | ✓ | ✓ | Rust WASM |
| **CerebNet (FastSurfer)** | Cerebellar sub-segmentation posterior estimation + dual-channel Intensity LNCC & Soft-Dice diffeomorphic alignment | ✓ | ✓ | Rust WASM + ONNX WebGPU |
| **uniGradICON (Cerebellar Masked)** | Smooth posterior-fossa mask $M_{\text{cb}}$ + bidirectional $\phi^{AB}/\phi^{BA}$ with explicit **Gradient Inverse Consistency** $\|\nabla(\phi^{AB} \circ \phi^{BA} - \text{Id})\|_F^2$ Instance Optimization | ✓ | ✓ | Rust WASM + ONNX WebGPU |
| **ACAPULCO** | Cerebellar bounding-box localization + 5-zone/28-lobule parcellation + **Locally Constrained Optimization** | ✓ | ✓ | Rust WASM + ONNX WebGPU |
| **Built-in SynthMorph v3 FP16** | Harvard Martinos SynthMorph v3 FP16 ONNX + Rust Scaling-and-Squaring SVF integration | — | ✓ | ONNX WebGPU + Rust WASM |

---

## Upgraded Rust Directional Lead Orientation Solvers (`Orient` Tab)

- **Rust 3D Template-NCC (`template_ncc_rust`)**: Multi-slice Gaussian-weighted 3D marker stack + bilateral shaft re-centering + automatic axial peak search (compensates tip blooming) + 360° 1° physics C-marker Normalized Cross-Correlation with parabolic sub-degree peak interpolation (< 2 ms in WASM, ±1.5–4° precision).
- **Rust DiODe v3 (`diode_v3_rust`)**: 5-slice axial stack + bilateral shaft re-centering + Huber MAD robust streak outlier rejection + SNR-adaptive 3-harmonic circular likelihood fusion + circular uncertainty ($\pm\sigma_\phi^\circ$).
- Also includes Rust-accelerated **CT DiODe v2**, **CT COM**, **Dual-Plane X-Ray / Fluoroscopy**, and **Manual** modes.

---

## Integrated Cerebellar & Ataxia Atlases (5 Atlases · 104 3D MNI152 Structures)

Preserves 100% of the CerebelFixel interface, 5 atlases (**FOCUS 100 μm Deep Nuclei**, **SUIT 28 Lobules**, **Nettekoven 2024 Functional**, **MDTB 10 Task Domains**, **Buckner 7 Networks**), 34 ataxia connectome pathways, 5 clinical presets, Mini-WarpDrive, 3D WebGL viewer, 2D 3-plane slices, Session Save/Load, and SVG/CSV/PDF/JSON/ZIP publication exports.

---

## Build & Run Locally

### 1. Run the Web Application Locally
```bash
cd F:\CerebelFixel
python serve.py 8080
# Open http://localhost:8080/index.html in Chrome/Edge (WebGPU enabled)
```

### 2. Rebuild & Test the Rust WASM Engine
```bash
cd rust-engine
cargo test --release -- --nocapture
cargo build --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/cerebelfocus_engine.wasm ../cerebel_focus_app/static/wasm/
```

### 3. Optional: Export Official PyTorch ONNX Weights for Hybrid WebGPU Mode
CerebNet, uniGradICON, and ACAPULCO work immediately out-of-the-box using the built-in Rust/WebGPU engine. To also attach official PyTorch weights as FP16 `.onnx` files:
```bash
python tools/export_models_onnx.py --model all --grid 48 --fp16
```
