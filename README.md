# Wav-KambaNet: Quadrature Morlet Wavelet Filterbanks, Dynamic Chebyshev Spatial Unmixing, and Bidirectional Mamba for Motor Imagery EEG Decoding

[![Target Venue: Elsevier BSPC](https://img.shields.io/badge/Target%20Venue-Elsevier%20BSPC%20(Zero--APC)-006699.svg)](https://www.sciencedirect.com/journal/biomedical-signal-processing-and-control)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg)](https://pytorch.org/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Reproducibility](https://img.shields.io/badge/Verification-100%25%20Verified%20.npz-2E7D32.svg)](scripts/verify_consistency.py)

Official implementation and verified experimental suite for **Wav-KambaNet v2.2**, a compact (`26,100` parameters on 22-channel EEG) neurophysiologically grounded architecture combining **Quadrature Continuous Morlet Wavelet Filterbanks**, **Dynamic Chebyshev Spatial Graph Unmixing**, **Dual-Scale Analytic Log-Bandpower Envelopes**, and a **Bidirectional Mamba State-Space Model (SSM)** for motor imagery (MI) electroencephalography (EEG) decoding.

---

## Architecture Overview (v2.2 — Iso-FLOPs Pruned)

1. **Quadrature Morlet Filterbank (`TemporalMorletBank`)**: Zero-DC Fourier-domain quadrature Morlet bank (`12` learnable center frequencies `2–36 Hz` and temporal widths $\sigma_m \ge 0.015\,\text{s}$) producing analytic real/imaginary bandpass signals (`u_cos, v_sin`).
2. **Dynamic Chebyshev Spatial Unmixer (`DynamicChebSpatialUnmixer`)**: Electrode-geometry-initialized Chebyshev graph convolution ($K=3$) with `GroupNorm` and smooth $L_2$-normalized (`max_norm <= 1.0`) learnable residual adjacency, projecting $C$ scalp channels to $H=8$ spatial hubs.
3. **Dual-Scale Log-Bandpower Envelopes**: Quadrature instantaneous energy $u_{\cos}^2 + v_{\sin}^2$ pooled at fast ($0.12\,\text{s}$) and slow ($0.36\,\text{s}$) neurophysiological time constants with $\log(1 + E)$ compression.
4. **Iso-FLOPs Pruned Spectral Mixing (`Linear + GELU`)**: Replacing parameter-heavy pointwise `WaveletKANLayer` (`52,940` params, `73.38%`) with `Linear + GELU` (`26,100` params, `74.77%`) improves BCI IV-2a accuracy by `+1.39%` while halving parameter count (verified in Ablation `A2`).
5. **Bidirectional Mamba SSM + Temporal Attention Pooling**: Forward/backward selective state-space scan ($d_{\text{model}}=32, d_{\text{state}}=8$) followed by attention pooling and a linear readout head.

![Architecture Overview](results/figures_v2/Fig1_Architecture_Overview.png)

---

## Verified Benchmark Results (Real GPU Checkpoints, Zero Contradictions)

All metrics below are computed directly from saved `.npz` predictions and verified by [`scripts/verify_consistency.py`](scripts/verify_consistency.py).

### 1. PhysioNet EEGMMIDB — All 106 Valid Subjects (Within-Subject 4-Class, 5-Fold CV)
> **Dataset Audit**: Out of 109 subjects in EEGMMIDB, `106` subjects pass shape/sampling-rate integrity (`64` channels, `160 Hz`), while `S088`, `S092`, and `S100` have corrupted/truncated trial arrays (`[114,64,641]`, `[114,64,641]`, `[72,64,641]`) and are explicitly logged in `results/real_experiments/physionet_109_audit.json`.

| Model | Mean Acc ± SD (%) | Pooled Acc (%) | Cohen's $\kappa$ | Gain vs Baseline | $p_{\text{Holm}}$ (Wilcoxon) | Cohen's $d$ | $\text{BF}_{10}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wav-KambaNet (Ours)** | **58.87 ± 14.39** | **58.87** | **0.452** | — | — | — | — |
| ShallowConvNet | 50.89 ± 14.74 | 50.93 | 0.346 | **+7.98%** | `5.611e-08` | +0.58 | `6.01e+05` |
| ATCNet | 49.23 ± 15.04 | 49.26 | 0.323 | **+9.64%** | `7.003e-08` | +0.56 | `2.45e+05` |
| EEGNet | 45.93 ± 13.77 | 45.96 | 0.279 | **+12.94%** | `4.572e-11` | +0.74 | `1.00e+08` |

- **4-Class Confusion Matrix Diagonal (`%`)**: `[57.80, 54.72, 59.16, 63.79]` (Macro Recall = `58.87%`, exact match).
- **Cross-Subject 10-Fold Transfer (`N=106`, Zero-Shot)**: `ATCNet = 61.99 ± 3.18%`, `EEGNet = 61.11 ± 2.83%`, `ShallowConvNet = 59.74 ± 3.99%`, `Wav-KambaNet = 51.55 ± 3.70%` (documented boundary condition: Euclidean-aligned per-subject spatial unmixing specializes on subject-specific sensor covariance and requires target-subject adaptation when pooled across 106 unseen subjects).

### 2. BCI Competition IV-2a (`N=9`, 22-Channel 4-Class)

| Model | Mean Acc ± SD (%) | Cohen's $\kappa$ | Gain (Ours - Model) | $p_{\text{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: |
| FBCNet | 79.40 ± 12.83 | 0.725 | -4.82% | `0.0586` |
| Conv-BiMamba | 74.61 ± 13.61 | 0.662 | -0.04% | `1.0000` |
| **Wav-KambaNet (Ours)** | **74.58 ± 14.04** | **0.661** | — | — |
| ATCNet | 73.46 ± 10.49 | 0.646 | +1.12% | `1.0000` |
| EEGNet | 68.75 ± 8.19 | 0.583 | +5.83% | `0.5156` |
| EEGConformer | 67.63 ± 8.75 | 0.568 | +6.94% | `0.5156` |
| ShallowConvNet | 67.55 ± 11.50 | 0.567 | **+7.02%** | `0.0273` |
| DeepConvNet | 62.46 ± 9.31 | 0.499 | **+12.11%** | `0.0469` |

- **4-Class Confusion Matrix Diagonal (`%`)**: `[80.71, 69.14, 76.39, 72.07]` (Macro Recall = `74.58%`, exact match).

### 3. BCI Competition IV-2b (`N=9`, 3-Channel 2-Class — Low-Channel Boundary Condition)

| Model | Mean Acc ± SD (%) | Pooled Acc (%) | Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: |
| ATCNet | 86.98 ± 8.64 | 87.22 | 0.744 |
| DeepConvNet | 85.02 ± 9.62 | 85.25 | 0.705 |
| EEGNet | 83.96 ± 7.92 | 84.12 | 0.682 |
| ShallowConvNet | 82.61 ± 10.05 | 82.85 | 0.657 |
| Conv-BiMamba | 82.00 ± 12.51 | 82.32 | 0.646 |
| EEGConformer | 81.56 ± 11.30 | 81.83 | 0.637 |
| **Wav-KambaNet (Ours)** | **78.75 ± 14.43** | **79.05** | **0.581** |

- **Boundary Condition**: With only `3` bipolar electrodes (`C3, Cz, C4`), Chebyshev spatial graph unmixing has minimal topological degrees of freedom, making temporal-only CNN+attention models (`ATCNet`) stronger in ultra-low-channel settings.

### 4. Real Architectural Ablation Study on BCI IV-2a (`N=9`)

| Variant | Description | Mean Acc ± SD (%) | Params |
| :--- | :--- | :---: | :---: |
| `A2_No_WavKAN` | **Pruned v2.2 (Linear+GELU, Default)** | **74.77 ± 15.13** | **26,100** |
| `A1_Full` | Full Wav-KAN Spectral Mixer | 73.38 ± 15.30 | 52,940 |
| `A5_Unidirectional` | Forward-only Mamba SSM | 72.30 ± 13.98 | 43,340 |
| `A3_Transformer_MHSA` | Multi-Head Self-Attention instead of Mamba | 72.18 ± 15.06 | 50,300 |
| `A6_Conv1D_NoMorlet` | Standard Conv1D instead of Morlet bank | 71.72 ± 14.71 | 53,580 |
| `A4_No_SpatialGraph` | Identity spatial projection (no Chebyshev graph) | 71.06 ± 14.96 | 52,425 |
| `A7_KAN_Head` | KAN classification head instead of Linear | 56.60 ± 14.89 | 57,696 |

### 5. Causal Early Detection & Wearable Channel Pruning
- **Causal Early Detection & Wolpaw ITR (BCI IV-2a)**: Accuracy rises smoothly from `28.12%` (`0.5 s`, `0.79 bits/min`) to `63.50%` at `2.0 s` (**peak ITR `17.13 bits/min`**) and `74.58%` at `4.0 s` (`12.84 bits/min`).
- **Wearable Channel Pruning (PhysioNet `S001–S010`)**: `64ch = 62.44%`, `32ch = 58.33%`, `16ch = 57.67%`, `8ch = 55.33%`, `3ch = 53.67%`.

---

## Quick Start & Reproducibility

```bash
git clone https://github.com/Vishal442005/WavKambaNet.git
cd WavKambaNet
pip install -r requirements.txt

# Verify zero-contradiction consistency across all saved .npz predictions and regenerate figures
python reproduce_all.py

# Run unit tests
python -m pytest tests/test_wavkambanet.py -v
```

---

## Citation

```bibtex
@article{thakur2026wavkambanet,
  title={Wav-KambaNet: Quadrature Morlet Wavelet Filterbanks, Dynamic Chebyshev Spatial Unmixing, and Bidirectional Mamba for Motor Imagery EEG Decoding},
  author={Thakur, Vishal and ...},
  journal={Biomedical Signal Processing and Control},
  year={2026},
  publisher={Elsevier}
}
```
