<div align="center">    
    
# Constrained Kernel-Based Learning of Neural Operators using Dissipative Inductive Biases    
    
<em>Physics-Informed Neural Operators for Inverse Computational Imaging</em>    
    
<!-- Badges Row -->    
<p align="center">    
  <a href="https://github.com/naman-dixit00/Lindblad-Neural-Operators-for-Inverse-Dynamical-Imaging-of-Stochastic-Poisson-Ne/releases/tag/v0.1.2">    
    <img src="https://img.shields.io/badge/Package-v0.1.2-10b981?style=flat&labelColor=f1f5f9" height="42" alt="Package Version"/>    
  </a>    
  <a href="<COLAB_NOTEBOOK_URL>">    
    <img src="https://img.shields.io/badge/Run%20in-Google%20Colab-2563eb?style=flat&logo=googlecolab&logoColor=F9AB00&labelColor=f1f5f9" height="42" alt="Google Colab"/>    
  </a>    
  <a href="https://github.com/naman-dixit00/Lindblad-Neural-Operators-for-Inverse-Dynamical-Imaging-of-Stochastic-Poisson-Ne/stargazers">    
    <img src="https://img.shields.io/github/stars/naman-dixit00/Lindblad-Neural-Operators-for-Inverse-Dynamical-Imaging-of-Stochastic-Poisson-Ne?style=flat&logo=github&logoColor=181717&labelColor=f1f5f9&color=f59e0b" height="42" alt="Stars"/>    
  </a>    
  <a href="https://huggingface.co/naman-00/LNO-Computational-Imaging">    
    <img src="https://img.shields.io/badge/Hugging%20Face-Model-e11d48?style=flat&logo=huggingface&logoColor=FFD21E&labelColor=f1f5f9" height="42" alt="Hugging Face"/>    
  </a>    
</p>    
    
<p align="center">    
  <a href="https://deepwiki.com/naman-dixit00/Lindblad-Neural-Operators-for-Inverse-Dynamical-Imaging-of-Stochastic-Poisson-Ne" target="_blank">    
    <img src="Assets/Search.svg" height="46" alt="Ask DeepWiki AI Search" />    
  </a>    
</p>    
    
<p align="center">    
  <a href="https://doi.org/10.7910/DVN/IUMEDG" target="_blank">    
    <img src="Assets/gemini-svg%20(1).svg" height="48" alt="Harvard Dataverse DOI Badge" />    
  </a>    
</p>    
    
</div>    
    
---    
    
## 1. Implementation Details    
    
The **Constrained Lindblad Neural Operator (C-LNO)** is a physics-informed neural operator that models stochastic Poisson–Nernst–Planck (PNP) ion transport in open, dissipative nanoscale systems. All experiments, datasets, checkpoints, and evaluation artifacts referenced in this document live under `results/` — the staged pipeline (`step3` $\rightarrow$ `STEP30`) is the project.    
    
### 1.1 Core Architecture    
    
| Component | Implementation | Role |    
|---|---|---|    
| Input lifter | 6-channel physical field embedding | Packs $c$ (concentration), $\varphi$ (electrostatic potential), $J$ (flux), $\eta$ (stochastic noise), $D$ (dissipation), $\gamma$ (coupling) |    
| Spectral kernel | `SpectralConv1D` — `torch.fft.rfft`, `modes=16` | Global spatial convolutions in Fourier space; captures continuous wave dynamics without local stencil error |    
| Operator blocks | `depth=4`, `width=64`, GELU | Interleaved spectral + pointwise `nn.Conv1d` updates: $x_{\text{next}} = \text{spectral\_update} + \text{pointwise\_update}$ |    
| Dissipative layer | `DissipativeEvolutionLayer` | Embeds the Lindblad dissipator $D(x) = L x L^\dagger - \frac{1}{2}\{L^\dagger L, x\}$ directly in the forward path |    
| Output heads | `output_projection` + `instability_head` | Next-state prediction + learned instability/breakdown region tracking |    
    
### 1.2 The Lindblad Dissipator as a Kernel-Level Inductive Bias    
    
Standard physics-informed networks add physics as a **loss penalty** — a soft constraint that fails outside the training distribution. C-LNO instead embeds the Lindblad master equation **inside the spectral kernel's forward pathway**:
$$D(x) = L x L^\dagger - \frac{1}{2} \{L^\dagger L, x\}$$
    
- **Jump operator $L$ (`jump_transform`)**: a learnable matrix modeling non-unitary state transitions induced by environment interaction.    
- **Sandwiched term** $L x L^\dagger$ and **anti-commutator** $\frac{1}{2} \{L^\dagger L, x\}$: computed via explicit `torch.matmul` operations, enforcing thermodynamic irreversibility structurally.    
- **Environmental modulation**: $\gamma_{\text{field}} \cdot \text{dissipation\_tensor}$ scales dissipation spatially, so different locations experience different coupling strength.    
    
**Why this matters:** because the constraint lives in the forward path — not the loss — the network *cannot* produce outputs that leave the positive-semidefinite (PSD) physical manifold. This is the direct reason for **zero PSD violations** (`negative_eigenvalue_fraction = 0.0`) and the elimination of catastrophic energy explosions in long rollouts.    
    
### 1.3 Complete Information State: $S = \{R, a\}$ — Solving the Scaling Problem    
    
Normalization destroys absolute scale, which makes models blind to systemic collapse and shockwaves. C-LNO factorizes the latent state into two independent manifolds:    
    
```text
[ Packed inputs: z \in \mathbb{R}^6 ]
↓
─────────────────────────
│                       │
[ Geometric manifold ]  [ Scale manifold ]
R = z z^T / Tr(z z^T)   a = ||z|| (scalar)
│                       │
Strictly bound via      Unconstrained non-linear
Lindblad forward-path   evolution (amplitude head)
dissipation             
│                       │
─────────────────────────
↓
Predicted state S(x, t+1) = {R, a}
```
    
- **$R$ (geometry)**: dividing by the trace makes $R$ fully scale-invariant — it tracks only direction and symmetry, and is hard-projected onto the symmetric PSD manifold every step (`project_R`).    
- **$a$ (scale)**: the true magnitude evolves freely through the neural amplitude head, capturing energetic growth and collapse events.    
    
This **latent manifold splitting** — not a kernel truncation — is what prevents vanishing/exploding gradients during deep interleaved operations and produces stable degradation under out-of-distribution stress.    
    
### 1.4 The Semigroup Property — Why FNO Collapses and C-LNO Does Not    
    
Open dissipative systems obey the **dynamical semigroup property**: evolving $t \rightarrow t+2$ must equal $t \rightarrow t+1 \rightarrow t+2$. Standard FNOs learn a discrete mapping with no memory of the continuous generator — autoregressive error compounds, the PSD manifold is lost, and energy explodes by ~step 70.    
    
C-LNO maps the network's tangent updates onto a symmetric PSD generator space inside the kernel, so the trajectory can never leave the physical manifold. Result: **100% completion over 100-step rollouts** where baseline FNO shows **34.08% negative-eigenvalue violations** and a max trace error of $1.506 \times 10^{-1}$ vs C-LNO's $1.192 \times 10^{-7}$ (numerical precision).    
    
---    
    
## 2. Experimental Pipeline (`results/`)    
    
Every stage is a self-contained step with its own artifacts, CSVs, and summaries:    
    
| Step | Directory | What it tests |    
|---|---|---|    
| 3 | `results/step3_paired_trajectories/` | Paired trajectory dataset construction |    
| 5 | `results/step5_lindblad_kernel_prototype/` | Lindblad kernel prototype validation |    
| 5B | `results/step5b_complete_information_state/` | $S = \{R, a\}$ state representation |    
| 13 | `results/step13_dynamical_coupling/` | Learned coupling coefficients ($L$ vs $N$) |    
| 14 | `results/step14_repaired_lno/` | Repaired/constrained LNO (C-LNO) build |    
| 16 | `results/step16_final_splits/` | Final train/val/test splits (6930 / 1485 / 1485) |    
| 17 | `results/step17_final_fno/` | Final FNO baseline training + regime metrics |    
| 18 | `results/step18_final_lno/` | Final unconstrained LNO training + summary |    
| 20 | `results/step20_ood_sigma/` | OOD noise-stress sweep up to $\sigma = 1.2$ |    
| 21–25 | `results/STEP21_COMPLETE/` … `STEP25_COMPLETE/` | $\gamma$-sweeps, collapse-stress, spectral & odd-mode ablations |    
| 26 | `results/STEP26_COMPLETE/` | R-accuracy ablation (A/B/C variants) — **C-LNO final model** |    
| 27–30 | `results/STEP27_COMPLETE/` … `STEP30_COMPLETE/` | Long-horizon validation, UQ, final benchmarks |    
| — | `results/ablation/`, `results/benchmarks/` | Cross-model ablation & benchmark tables |    
    
---    
    
## 3. Results    
    
### 3.1 Long-Horizon Stability Validation (100-step autoregressive rollout, 25 states — 5 per regime $\times$ 5 regimes, no retraining)    
    
| Metric | C-LNO (Step-26) | Final LNO | Baseline FNO |    
|---|---|---|---|    
| Valid finite rollouts | **25/25 (100%)** | — | — |    
| R-RMSE | **0.0846** | 0.0869 | 0.0861 |    
| R Relative-L2 | **0.5077** | 0.5216 | 0.5165 |    
| Max trace error | **$1.192 \times 10^{-7}$** | $2.384 \times 10^{-7}$ | $1.506 \times 10^{-1}$ |    
| Min eigenvalue | $-3.215 \times 10^{-7}$ | — | — |    
| Negative-eigenvalue fraction | **0.0** | — | **34.08%** |    
    
### 3.2 Regime-Specific R Relative-L2 Error    
    
| Regime | C-LNO | FNO | Final LNO |    
|---|---|---|---|    
| Low Noise | **0.1009** | 0.1555 | 0.1420 |    
| Stochastic | **0.6154** | 0.6223 | 0.6385 |    
| Heavy Dissipation | **0.4036** | 0.4147 | 0.4186 |    
| Collapse | **0.6591** | 0.6635 | 0.6620 |    
| Metastable | **0.5500** | 0.5569 | 0.5645 |    
    
### 3.3 Step-26 Variant Ablation (`results/STEP26_COMPLETE/step26_summary.json`)    
    
| Variant | Best epoch | R-RMSE | R Rel-L2 | Amp RMSE | Max trace err | Neg. eig frac | $\kappa_{\text{Lindblad}}$ | $\kappa_{\text{neural}}$ |    
|---|---|---|---|---|---|---|---|---|    
| A_baseline | 10 | 0.0877 | 0.5262 | 0.2659 | $1.19 \times 10^{-7}$ | 0.0 | 0.724 | 1.876 |    
| B_R_focused | 16 | 0.0847 | 0.5081 | 0.2715 | $1.19 \times 10^{-7}$ | 0.0 | 0.671 | 2.016 |    
| **C_R_focused_soft_physics (C-LNO)** | 16 | **0.0846** | **0.5077** | 0.2691 | $1.19 \times 10^{-7}$ | **0.0** | 0.337 | 1.990 |    
    
Variant C improves R Relative-L2 by **−3.52%** vs baseline while keeping physics violations at exactly zero.    
    
### 3.4 Dissipation Ablation Study (`results/ablation/dissipation_ablation.csv`)    
    
To isolate the contribution of each physics component, three variants were compared: the **Full LNO Framework**, **Ablated Dissipation** (Lindblad layer removed), and **Ablated $\gamma$-Coupling** (spatial environmental coupling field removed).    
    
| Metric | Full LNO Framework | Ablated Dissipation (no Lindblad) | Ablated $\gamma$-Coupling (no $\gamma$) |    
|---|---|---|---|    
| RMSE | **0.001233** | 0.063966 | 0.002259 |    
| Relative L2 | **0.001951** | 0.119564 | 0.004157 |    
| MAE | **0.000539** | 0.024297 | 0.001735 |    
| Mass Error | **0.049419** | 0.855515 | 0.191346 |    
| Entropy Error | **0.031984** | 0.769123 | 0.075911 |    
| Instability Index | 0.069991 | **0.055819** | 0.069711 |    
| Dissipation Rate | 0.010026 | **0.007705** | 0.009958 |    
| Spectral Energy | 86.951497 | 85.042284 | 86.641291 |    
    
**Key findings:**    
    
- **Full LNO is best on every accuracy metric** — RMSE $0.001233$, Rel-L2 $0.001951$, MAE $0.000539$ — and achieves the lowest Mass Error ($0.0494$) and Entropy Error ($0.0320$), proving strict physical conservation.    
- **Removing the Lindblad dissipation layer is catastrophic**: RMSE jumps ~50$\times$ ($0.0012 \rightarrow 0.0639$), Rel-L2 reaches $0.1196$, and Mass/Entropy errors explode to $0.8555$ / $0.7691$ — without the dissipator the system cannot maintain thermodynamic constraints and physical conservation fails outright.    
- **Removing $\gamma$-coupling degrades moderately**: RMSE $0.002259$, Rel-L2 $0.004157$, Mass Error $0.1913$ — confirming $\gamma$ is important for localized environmental modulation, but less critical than the core dissipator.    
    
**Conclusion:** the Lindblad Dissipation Layer is the *core component* responsible for stability, mass conservation, and entropy bounds — its removal destroys both accuracy and physical reliability.    
    
### 3.5 Additional Validated Findings    
    
- **Dynamical coupling** (`step13_dynamical_coupling/`): convergence at epoch 10 disentangled physical vs neural terms — Lindblad coupling **$L = 0.966$**, neural correction **$N = 1.630$**.    
- **$\gamma$-sweep robustness**: controlled dissipation sweeps over $\gamma \in [0.0, 0.5]$ map stable info-state and amplitude response manifolds.    
- **OOD resilience** (`step20_ood_sigma/`): stable degradation under noise scaling up to **$\sigma = 1.2$** and collapse-stress levels $0\text{--}5$.    
- **Test-set error distribution**: median per-transition R-RMSE **$8.71 \times 10^{-2}$**, amplitude RMSE median **$2.06 \times 10^{-1}$**.    
    
### 3.6 Figures    
    
All plots are generated from the `results/` artifacts — see `results/step17_final_fno/fno_final_regime_metrics.csv`, `results/STEP26_COMPLETE/step26_variant_comparison.csv`, `results/step18_final_lno/lno_final_summary.json`, `results/ablation/dissipation_ablation.csv`, and the `STEP21–STEP30` directories for the source data behind each figure (training histories, regime bars, $\gamma$-sweeps, OOD stress curves, eigenvalue spectra).    
    
---    
    
## 4. Key Takeaways    
    
- **Physics in the kernel, not the loss**: Lindblad dissipation as a forward-path inductive bias $\rightarrow$ zero PSD violations, no catastrophic collapse, bounded gradients.    
- **Ablation-proven core**: removing the dissipator causes a ~50$\times$ RMSE explosion and total conservation failure (Mass Error $0.86$) — it is the single most critical component.    
- **$S = \{R, a\}$ manifold splitting**: scale-invariant geometry + free amplitude $\rightarrow$ stable learning under heavy nanoscale noise and OOD stress.    
- **Long-horizon guarantee**: 100/100-step stable rollouts at numerical-precision trace error where FNO explodes with 34.08% unphysical states.    
- **Best accuracy too**: lowest R Relative-L2 ($0.5077$) and best low-noise regime error ($0.1009$) across all three models.    
    
---    
    
## 5. References    
    
1. Neural operator / kernel-based learning foundations — https://arxiv.org/abs/1906.04478    
2. Neural operators for parametric PDEs / operator learning framework — https://arxiv.org/abs/2108.08481    
3. Lindblad master equation & open-system dynamics background — https://arxiv.org/abs/1505.02173    
    
---    
    
## 6. Reproduce    
    
```bash    
pip install -r requirements.txt    
python training/train.py        # trains LNO; artifacts land in results/
```
