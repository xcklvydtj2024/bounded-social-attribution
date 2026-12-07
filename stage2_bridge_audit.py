"""Stage 2 -> Stage 1 Bridge Audit: Frozen Skip-NoisyGRU belief modules inside Stage 1."""

import csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from stage1_models import (
    EPS_LAPSE, MODELS, Z_LEVELS, build_cache, excess_burden, fit_model, logit, simulate_schedule,
)
from stage1_recovery import SIGMA_REP, sample_params
from stage2_scheme1_gru import DH_GRID, N_HIST, SEEDS, SIGMA_GRID, NoisyGRU


def gru_predict_beliefs(net, hist_seq, z_seq, a_seq):
    """Run frozen NoisyGRU directly on (Phase A + Phase B); zero analytical Bayes code."""
    a_full = np.concatenate([hist_seq, a_seq], axis=1)
    z_full = np.concatenate([np.zeros_like(hist_seq, dtype=np.float32), z_seq.astype(np.float32)], axis=1)
    with torch.no_grad():
        logits = net(torch.from_numpy(a_full), torch.from_numpy(z_full))
        r_hat = F.softmax(logits[:, N_HIST:], dim=-1).numpy()
    return r_hat


def simulate_virtual_subject(net, sched, theta, rng, sigma_rep=SIGMA_REP):
    """Substitute frozen GRU beliefs into Stage 1 decision & report equations."""
    r_hat = gru_predict_beliefs(net, sched["hist_seq"], sched["z"], sched["a"])
    c, c2, beta, lam = theta
    e = np.array([0.0, 1.0, 2.0])[None, None, :]
    v = sched["p_tab"] - (c * e + c2 * (e ** 2)) - lam * excess_burden(r_hat)
    lg = beta * (v - v.max(axis=-1, keepdims=True))
    probs = (1.0 - EPS_LAPSE) * (np.exp(lg) / np.exp(lg).sum(axis=-1, keepdims=True)) + EPS_LAPSE / 3.0
    u = rng.random(probs.shape[:2])[..., None]
    choices = (u > np.cumsum(probs, axis=-1)).sum(axis=-1)
    probe_r0 = r_hat[sched["probe_mask"], 0]
    rep_y = 1.0 / (1.0 + np.exp(-np.clip(logit(probe_r0) + rng.normal(0.0, sigma_rep, size=probe_r0.shape), -12.0, 12.0)))
    return choices, rep_y, r_hat


def run_bridge_audit(n_subj_per_seed=5, seed=123):
    """Audit frozen GRUs across matched cohorts sampled from Stage 1's Dir(1,1,1) & wide parameter prior."""
    cohort_rng = np.random.default_rng(seed)
    n_tot = len(SEEDS) * n_subj_per_seed
    cohort = []
    for s in SEEDS:
        for k in range(n_subj_per_seed):
            sched = simulate_schedule(cohort_rng)
            theta = sample_params("M_C", cohort_rng)
            cohort.append((s, k, sched, build_cache(sched), theta))

    summary_rows = []
    ea_curves = {}
    print(f"=== Stage 2 -> Stage 1 Belief-Module Audit (N={n_tot}/cell, Dir(1,1,1), sigma_rep={SIGMA_REP}) ===")
    for d_h in DH_GRID:
        for sigma in SIGMA_GRID:
            nets = {}
            for s in SEEDS:
                net = NoisyGRU(d_h, sigma=sigma)
                net.load_state_dict(torch.load(f"results/checkpoints/gru_d{d_h}_s{sigma:.2f}_seed{s}.pt",
                                               weights_only=True))
                net.eval()
                nets[s] = net

            wins_c = {m: 0 for m in MODELS}
            wins_j = {m: 0 for m in MODELS}
            delta_bic_mc_mh, delta_bic_mc_md = [], []
            ea_h, ea_l = {z: [] for z in Z_LEVELS}, {z: [] for z in Z_LEVELS}

            for idx, (s, k, sched, cache, theta) in enumerate(cohort):
                torch.manual_seed(1000 + 31 * s + k)
                sub_rng = np.random.default_rng(5000 + idx)
                ch, rep, r_hat = simulate_virtual_subject(nets[s], sched, theta, sub_rng)
                bics_c = {m: fit_model(m, ch, rep, sched, cache, False)[1] for m in MODELS}
                bics_j = {m: fit_model(m, ch, rep, sched, cache, True)[1] for m in MODELS}
                wins_c[min(bics_c, key=bics_c.get)] += 1
                wins_j[min(bics_j, key=bics_j.get)] += 1
                delta_bic_mc_mh.append(bics_j["M_H"] - bics_j["M_C"])
                delta_bic_mc_md.append(bics_j["M_Decay"] - bics_j["M_C"])
                hi_blk = sched["thetas"][:, 0] < 0.25
                lo_blk = sched["thetas"][:, 0] > 0.45
                for z_val in Z_LEVELS:
                    if hi_blk.any():
                        m_h = (sched["a"][hi_blk] == 0) & np.isclose(sched["z"][hi_blk], z_val)
                        if m_h.any(): ea_h[z_val].append(float(r_hat[hi_blk][m_h, 0].mean()))
                    if lo_blk.any():
                        m_l = (sched["a"][lo_blk] == 0) & np.isclose(sched["z"][lo_blk], z_val)
                        if m_l.any(): ea_l[z_val].append(float(r_hat[lo_blk][m_l, 0].mean()))

            top_c = max(wins_c, key=wins_c.get)
            top_j = max(wins_j, key=wins_j.get)
            row = dict(
                d_h=d_h, sigma=sigma, n_virtual=n_tot,
                choice_top=f"{top_c}({wins_c[top_c]}/{n_tot})",
                joint_top=f"{top_j}({wins_j[top_j]}/{n_tot})",
                mc_vs_mh_dbic=round(float(np.mean(delta_bic_mc_mh)), 2),
                mc_vs_mdecay_dbic=round(float(np.mean(delta_bic_mc_md)), 2),
                **{f"J_{m}": wins_j[m] for m in MODELS},
            )
            summary_rows.append(row)
            ea_curves[(d_h, sigma)] = ([np.mean(ea_h[z]) for z in Z_LEVELS],
                                       [np.mean(ea_l[z]) for z in Z_LEVELS])
            print(f"  d_h={d_h}, s={sigma:.2f} | Choice top: {row['choice_top']:14s} | "
                  f"Joint top: {row['joint_top']:14s} | J={wins_j} | "
                  f"dBIC(H-C)={row['mc_vs_mh_dbic']:+6.1f} | dBIC(Dec-C)={row['mc_vs_mdecay_dbic']:+6.1f}",
                  flush=True)

    with open("results/stage2_bridge_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    kl_data = np.loadtxt("results/stage2_kl_summary.csv", delimiter=",", skiprows=1)
    for sigma in SIGMA_GRID:
        sub = kl_data[np.isclose(kl_data[:, 1], sigma)]
        axes[0].plot(sub[:, 0], sub[:, 2], "-o", label=f"Total KL (s={sigma:.2f})")
        if sigma > 0:
            axes[0].plot(sub[:, 0], sub[:, 3], "--", alpha=0.65, label=f"Bias KL (s={sigma:.2f})")
    axes[0].set_xticks(DH_GRID); axes[0].set_xlabel("Recurrent Memory Dimension d_h")
    axes[0].set_ylabel("KL(r_C || r_GRU) on a_t=0"); axes[0].set_title("Skip-GRU KL (Total vs. Bias)")
    axes[0].legend(fontsize=7.5)
    for (d_h, sig), lbl, ls in [((4, 0.0), "d=4, s=0.00", "-o"), ((1, 0.0), "d=1, s=0.00", "--s"),
                                ((4, 0.10), "d=4, s=0.10", ":^")]:
        yh, yl = ea_curves[(d_h, sig)]
        axes[1].plot(Z_LEVELS, yh, ls, label=f"High-rel partner ({lbl})")
        axes[1].plot(Z_LEVELS, yl, ls, alpha=0.55, label=f"Low-rel partner ({lbl})")
    axes[1].set_xlabel("Channel Disruption z_t"); axes[1].set_ylabel("Predicted Slacking r_hat(u=0 | a=0)")
    axes[1].set_title("Skip-GRU Explaining-Away Curves"); axes[1].legend(fontsize=7.5)
    plt.tight_layout(); plt.savefig("results/stage2_bridge.png", dpi=150); plt.close()


if __name__ == "__main__":
    run_bridge_audit()
