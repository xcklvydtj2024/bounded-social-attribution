# Bounded Social Causal Attribution: Model Identifiability & Bounded RNN Prototype

A compact, self-contained (~455 non-comment lines of Python) pre-data-collection simulation study examining:
1. **Stage 1 (`stage1_models.py`, `stage1_recovery.py`)**: Whether behavioral effort choices alone can distinguish exact Bayes-optimal causal attribution (`M_C`) from non-causal devaluation (`M_R`), a cue-weighted heuristic (`M_H`), and sequential exponential forgetting (`M_Decay`), or whether sparse **in-task** attribution probes are required.
2. **Stage 2 (`stage2_scheme1_gru.py`, `stage2_bridge_audit.py`)**: How recurrent working-memory capacity ($d_h$) and recurrent Gaussian noise ($\sigma$) reshape causal attribution in neural networks (`NoisyGRU` with a direct current-input skip connection) trained solely via cross-entropy on delayed discrete partner-action feedback $u_t$—with zero soft Bayesian posterior teachers or analytical likelihood layers—evaluated via exact Jensen KL bias–variance decomposition, double-pass consistency, and Stage 1 behavioral auditing.

## Repository Layout (4 Core Scripts)
- `stage1_models.py` — Task generator (12 partner blocks drawn from the exact $\mathrm{Dir}(1,1,1)$ prior matching `M_C`; 6 clean history trials + 8 disrupted trials with $z_t \in \{0.20, 0.50, 0.80\}$; sparse in-task attribution probes on up to 2 zero-output trials/block) and 3-start `L-BFGS-B` individual MLE/BIC across 5 models:
  - `M_I`: Instrumental effort-cost baseline ($\lambda = 0$; paired with exact causal reports so joint BIC never penalizes it via a strawman report model).
  - `M_R`: Strictly non-causal empirical devaluation updating observed outputs $a_t$ without $z_t$ explaining-away in both choices and reports.
  - `M_H`: Simple cue-weighted heuristic without Bayesian normalization.
  - `M_Decay`: Single-Dirichlet sequential exponential forgetting across Phase A and Phase B with moment-matched explaining-away ($\omega \in \{0.20, 0.30, \dots, 0.90\}$).
  - `M_C`: Exact Bayes-optimal Dirichlet-mixture causal explaining-away under $\mathrm{Dir}(1,1,1)$.
- `stage1_recovery.py` — 5×5 model recovery (Choice-Only vs. Choice + In-Task Report BIC) under **unified untruncated priors** across all social models ($\lambda \sim U(0.15, 1.40)$, $\omega \sim U(0.25, 0.85)$ for `M_Decay`), plus parameter recovery for `M_C` ($c, c_2, \beta, \lambda$) and `M_Decay` ($\omega$).
- `stage2_scheme1_gru.py` — Trains 60 memory-bounded `NoisyGRU` networks ($d_h \in \{1, 2, 3, 4\} \times \sigma \in \{0.00, 0.05, 0.10\} \times 5$ seeds) with a direct current-input skip connection `Linear(d_h + 4, 3)` so $d_h$ strictly isolates recurrent memory capacity rather than choking instantaneous perception of $(a_t, z_t)$. Evaluates exact Jensen KL decomposition ($\mathbb{E}[\mathrm{KL}] = \mathrm{KL}_{\text{bias}} + \mathrm{KL}_{\text{var}}$) and double-pass disagreement $|r_{\text{pass1},0} - r_{\text{pass2},0}|$ across 20 Monte Carlo passes.
- `stage2_bridge_audit.py` — Substitutes frozen `NoisyGRU` belief modules directly into Stage 1 decision and report equations across matched wide-prior virtual cohorts ($N=25$/cell; zero analytical Bayes lines in the bridge).

## Key Verified Results (Reproducible via Scripts Below)
- **Stage 1 Model Recovery ($N=25$/model, 125 simulated subjects, exact $\mathrm{Dir}(1,1,1)$ prior, unified untruncated priors)**:
  - **Choice-Only BIC accuracy: `56.8%`** (`M_Decay` 4/25—14/25 misclassified as `M_H`; `M_R` 7/25; `M_H` 15/25; `M_C` 21/25).
  - **Choice + In-Task Report BIC accuracy: `99.2%`** (`M_I` 25/25, `M_R` 25/25, `M_H` 25/25, `M_Decay` 25/25, `M_C` 24/25; idealized upper bound under well-calibrated logit reports).
- **Stage 1 Untruncated Parameter Recovery ($N=50$)**:
  - `M_Decay` forgetting rate $\omega$: Choice-only **$r = 0.252$** $\to$ Choice + In-Task Report **$r = 0.876$**.
  - `M_C` social burden $\lambda$: **$r = 0.835$**; inverse temperature $\beta$: **$r = 0.733$**.
  - **Known design limitation**: Without a standalone solo effort-calibration block, linear cost $c$ (true–recovered **$r = 0.418$**) and quadratic cost $c_2$ (**$r = 0.402$**) recover poorly—motivating solo effort-cost calibration prior to partner blocks.
- **Stage 2 Skip-GRU KL Bias–Variance Decomposition & Double-Pass Disagreement ($a_t = 0$)**:
  - At $\sigma = 0.00$, total KL drops sharply and saturates at **$d_h = 3$** (matching a 3-count approximation): `0.0908` ($d_h=1$) $\to$ `0.0414` ($d_h=2$) $\to$ `0.0070` ($d_h=3$) $\to$ `0.0071` ($d_h=4$).
  - Raising recurrent noise $\sigma: 0.00 \to 0.05 \to 0.10$ monotonically increases both Jensen variance KL and double-pass disagreement $|r_{\text{pass1},0} - r_{\text{pass2},0}|$ across every capacity level (e.g., at $d_h=3$: `KL_tot`: `0.0070 -> 0.0194 -> 0.0357`, `KL_var`: `0.0000 -> 0.0083 -> 0.0173`, `DP_|dr0|`: `0.0000 -> 0.0518 -> 0.0737`).
- **Stage 2 $\to$ Stage 1 Belief-Module Audit ($N=25$ matched wide-prior virtual subjects / cell)**:
  - With the perceptual skip connection isolating recurrent memory, $d_h = 1$ **preserves a full single-step $z_t$ explaining-away slope** (`~ -0.30` across $z_t \in [0.2, 0.8]$) while compressing partner-history separation by >60% (see `results/stage2_bridge.png`). Under Choice-Only BIC, $d_h=1$ networks are mostly mislabeled as `M_H` (`13–16/25`), whereas Joint BIC identifies **`19–22/25` as `M_Decay`**.
  - At $d_h = 3, 4$ and $\sigma = 0.00$, networks recover as `M_C` in **`21/25`** subjects (`3/25` low-$\lambda$ `M_I`, `1/25` `M_Decay`). Raising $\sigma: 0.00 \to 0.05 \to 0.10$ monotonically reduces $\Delta\text{BIC}(M_{\text{Decay}} - M_C)$ at **every** capacity level ($d_h=1$: `-18.1 -> -19.9 -> -22.3`; $d_h=2$: `-0.4 -> -3.1 -> -5.2`; $d_h=3$: `+9.2 -> +5.5 -> +2.7`; $d_h=4$: `+8.5 -> +4.2 -> +1.2`) and increases `M_Decay` classifications (`1 -> 4 -> 7/25` at $d_h=4$).

## Explicit Assumptions & Scope Boundaries
1. **Idealized report calibration in Stage 1**: The `99.2%` joint recovery assumes well-calibrated logit reports ($\gamma=1, \delta=0$) and fixed lapse/prior hyperparameters; human data may exhibit probability conservatism ($\gamma < 1$) and report reactivity, requiring non-social baselines and unprobed choice-only controls.
2. **Amortized supervised feedback in Stage 2**: Training on discrete latent actions $u_t$ via cross-entropy avoids distilling soft Bayesian posteriors directly and keeps outputs type-matched to single-step causal attribution, but assumes delayed ground-truth feedback on $u_t$ during training (amortized supervised inference, not observable-only RL), and Stage 2 substitutes frozen GRU beliefs into Stage 1's explicit decision/report equations rather than learning effort choices end-to-end.

## Reproduce
```bash
python stage1_recovery.py
python stage2_scheme1_gru.py
python stage2_bridge_audit.py
```
