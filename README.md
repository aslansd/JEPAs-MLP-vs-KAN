# JEPAs: Standard MLP vs. Kolmogorov–Arnold Networks (KAN)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.14%2B-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/aslansd/JEPAs-MLP-vs-KAN)

This repository contains a comprehensive, self-contained benchmark comparing **standard MLP Transformer FFNs** against **parameter-matched Kolmogorov–Arnold Network (KAN) B-Spline FFNs** (Liu et al., *KAN: Kolmogorov–Arnold Networks*, ICLR 2025) across **six Joint Embedding Predictive Architecture (JEPA) / World-Model families** (12 models total).

---

## 📌 Repository Overview

The benchmark suite evaluates how replacing fixed-activation MLPs with learnable univariate B-spline edge activations affects:
1. **Compute Efficiency:** Trainable parameters, wall-clock training time, throughput (steps/s), inference/rollout latency, and peak VRAM.
2. **Predictive & Downstream Quality:** Held-out evaluation loss, CIFAR-10 frozen linear probe accuracy, multi-step rollout error, action-sensitivity gap, and anchor-ablation gap.
3. **Representation Collapse:** **Effective Rank** (Roy & Vetterli, 2007) via SVD entropy of centered latent embeddings.
4. **Mechanistic Interpretability:** Layer-wise **Linear CKA** similarity heatmaps, **Causal Activation Patching**, and direct inspection of the strongest learned **1D B-Spline edge activations** $\phi_{j,i}(x)$.

### Architectures Benchmarked

| # | Architecture | Domain / Dataset | Objective & Conditioning | KAN Replacement Scope |
|---|---|---|---|---|
| **1** | **I-JEPA** | Images (CIFAR-10, $32\times 32$) | 4-block masked patch prediction, EMA target ($0.996 \to 1.0$), Smooth-L1 | Encoder & Predictor FFNs |
| **2** | **V-JEPA** | Videos (MovingMNIST, $10\times 64\times 64$) | Short (8 blocks, 15%) & long (2 blocks, 70\%) tube masks, EMA target, L1 | VideoEncoder & Predictor FFNs |
| **3** | **V-JEPA 2** | ActionedMovingDigits (2-Phase) | Phase 1: V-JEPA pretrain · Phase 2: Frozen block-causal AC predictor (TF + Rollout L1) | Encoder, JEPA Pred, AC Pred FFNs + Action/State Projectors |
| **4** | **V-JEPA 2.1** | Image + Video Co-Training (MNIST + MovingMNIST) | 4-level hierarchical dense prediction + distance-weighted context loss ($\lambda_{\text{ctx}}=0.5$) | MultiModeEncoder & DensePredictor FFNs |
| **5** | **C-JEPA** | Object-Centric Slots (BouncingTriple) | Shared frozen oracle slots, $t=0$ identity anchor, history + future slot masking, MSE | MaskedSlotPredictor FFNs |
| **6** | **LeWorldModel** | ActionedMovingDigit (End-to-End) | Next-embedding MSE + SIGReg (Epps–Pulley), strictly causal AdaLN-Zero, no EMA | TinyViT & Causal CondBlock FFNs + Action Projector |

---

## ⚖️ Fair Parameter-Matched Protocol

In a standard Pre-LN Transformer block with expansion ratio $r = 4$, each MLP FFN has $2 \times 4d^2$ main weights. Following Liu et al. (ICLR 2025), each `KANLinear` edge with grid size $G = 5$ and cubic B-spline order $k = 3$ contains $G + k + 2 = 10$ parameters (`base_weight` + `spline_scaler` + $G+k$ spline coefficients).

To guarantee strict parity, the KAN hidden width is automatically scaled to:

$$h_{\text{KAN}} = \max\!\left(16, \; \text{round}\!\left(\frac{4d}{G + k + 2}\right)\right)$$

| Model Width ($d$) | MLP FFN Params | KAN FFN Params | Parity Ratio (KAN / MLP) |
|---:|---:|---:|---:|
| **64** | 33,088 | 33,332 | **1.01$\times$** |
| **96** | 74,208 | 73,036 | **0.98$\times$** |
| **128** | 131,712 | 130,662 | **0.99$\times$** |

---

## 📊 Key Benchmark Results

All experiments below were run on a single **NVIDIA Tesla T4 GPU** (PyTorch `2.14.1+cu130`, seed `42`) in `FAST_MODE` (capped steps/epoch for rapid, reproducible 12-model comparison).

### Pairwise KAN vs. MLP Summary
*(Negative Loss Delta % = KAN achieved lower held-out error)*

| Family | MLP Params | KAN Params | Eval Loss (MLP $\to$ KAN) | Loss Delta | Train Time (KAN/MLP) | Latency (KAN/MLP) | Eff. Rank (MLP $\to$ KAN) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **I-JEPA** | 1,412,864 | 1,407,540 | 0.1131 $\to$ 0.1387 | +22.6% | 1.44$\times$ | 3.84$\times$ | **7.3 $\to$ 10.6** |
| **V-JEPA** | 1,472,256 | 1,466,932 | 0.1218 $\to$ 0.1867 | +53.3% | 2.05$\times$ | 3.26$\times$ | **11.8 $\to$ 12.9** |
| **V-JEPA 2** | 2,283,264 | 2,323,276 | 0.0727 $\to$ 0.1247 | +71.5% | 2.01$\times$ | 3.58$\times$ | **8.4 $\to$ 8.9** |
| **V-JEPA 2.1** | 1,856,576 | 1,843,000 | 0.3109 $\to$ 0.3683 | +18.5% | 1.96$\times$ | 2.68$\times$ | **11.2 $\to$ 12.0** |
| **C-JEPA** | 826,496 | 822,296 | 1.3658 $\to$ 1.4272 | +4.5% | 1.09$\times$ | 3.66$\times$ | 11.7 $\to$ 11.3 |
| **LeWorldModel** | 2,038,144 | 2,054,512 | 213.3303 $\to$ 44.1422 | **-79.3%** | 3.78$\times$ | 2.87$\times$ | **15.9 $\to$ 16.1** |

### Full 12-Model Metrics

| Family | Variant | Train Time (s) | Steps/s | Latency (ms) | Peak VRAM (MB) | Task Metric | Mean Off-CKA |
|---|---|---:|---:|---:|---:|---|---:|
| **I-JEPA** | MLP | 58.59 | 3.07 | 8.25 | 667.1 | CIFAR Probe Acc: 37.3% | 0.971 |
| **I-JEPA** | KAN | 84.31 | 2.13 | 31.71 | 3,707.6 | **CIFAR Probe Acc: 38.8%** | 0.973 |
| **V-JEPA** | MLP | 12.18 | 8.21 | 10.15 | 138.1 | Long-Mask L1: 0.1226 | 0.768 |
| **V-JEPA** | KAN | 24.96 | 4.01 | 33.08 | 586.9 | Long-Mask L1: 0.1859 | 0.754 |
| **V-JEPA 2** | MLP | 27.26 | 6.60 | 26.98 | 530.1 | Rollout L1: 0.0741 (gap +0.0001) | 0.959 |
| **V-JEPA 2** | KAN | 54.75 | 3.29 | 96.69 | 1,980.5 | Rollout L1: 0.1267 (gap +0.0008) | 0.965 |
| **V-JEPA 2.1** | MLP | 13.94 | 5.74 | 16.96 | 496.7 | Vid/Img L1: 0.213 / 0.223 | 0.989 |
| **V-JEPA 2.1** | KAN | 27.34 | 2.93 | 45.52 | 2,150.3 | Vid/Img L1: 0.249 / 0.291 | 0.970 |
| **C-JEPA** | MLP | 28.27 | 5.31 | 4.05 | 89.9 | Fut MSE: 0.7023 (gap +0.033) | 0.742 |
| **C-JEPA** | KAN | 30.70 | 4.89 | 14.82 | 394.9 | Fut MSE: 0.7248 (gap +0.056) | 0.826 |
| **LeWorldModel** | MLP | 17.61 | 8.52 | 22.48 | 899.4 | 5-Step Roll MSE: 211.5940 (gap +0.0604) | 0.915 |
| **LeWorldModel** | KAN | 66.52 | 2.26 | 64.54 | 4,774.0 | **5-Step Roll MSE: 42.7837** (gap -0.2632) | 0.898 |

---

## 🔍 Main Takeaways

1. **Latent Loss $\neq$ Downstream Utility (I-JEPA):** Even though KAN-I-JEPA had a 22.6% higher held-out Smooth-L1 loss than MLP-I-JEPA, it produced a **higher Effective Rank** (`10.59` vs. `7.26`) and achieved **higher frozen CIFAR-10 linear probe accuracy** (**38.8%** vs. **37.3%**).
2. **Higher Representation Diversity:** Across **5 of 6 architectures**, KAN-JEPA variants maintained higher Effective Rank than their parameter-matched MLP baselines, indicating strong resistance to dimensional collapse.
3. **Dramatic Stability in Non-EMA World Models (LeWorldModel):** Without an EMA target encoder, MLP-LeWorldModel suffered severe BatchNorm drift at evaluation time (`213.33` eval MSE / `211.59` 5-step rollout MSE). KAN-LeWorldModel cut held-out MSE by **79.3%** (`44.14`) and 5-step rollout MSE by **79.8%** (`42.78`).
4. **Compute & VRAM Trade-off:** On standard PyTorch/GPU kernels, vectorized B-spline basis materialization introduces a **1.09$\times$–3.78$\times$** training time overhead, **2.68$\times$–3.84$\times$** inference latency ratio, and **3.74$\times$–5.56$\times$** peak VRAM increase. Fused CUDA/Triton B-spline kernels are a key direction for scaling KAN-JEPA.

---

## 🚀 Getting Started

### Running the Notebooks
1. Open the benchmark notebook in **Google Colab** (recommended GPU: T4 or better).
2. By default, `FAST_MODE = True` runs the full 12-model benchmark in ~10–15 minutes.
3. To run full-epoch training, set `FAST_MODE = False` in Section 1:
   ```python
   FAST_MODE = False
   ```
4. All generated CSV tables and figures are automatically saved to `./benchmark_artifacts/`:
   - `jepa_mlp_vs_kan_summary.csv`
   - `benchmark_dashboard.png`
   - `training_curves_all6.png`
   - `cka_comparison_all6.png`
   - `patching_comparison_all6.png`
   - `kan_learned_splines_all6.png`

---

## 📜 Citation

If you find this benchmark useful in your research, please consider citing:

```bibtex
@misc{jepa_mlp_vs_kan_2026,
  title  = {Parameter-Matched Kolmogorov--Arnold Networks in Joint Embedding Predictive Architectures: A Comprehensive Benchmark Across Six World-Model Families},
  year   = {2026},
  url    = {https://github.com/aslansd/JEPAs-MLP-vs-KAN}
}
```