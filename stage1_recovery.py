"""Stage 1: 5x5 model recovery (Choice vs. Choice+Report) and M_C + M_Decay(omega) parameter recovery."""

import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from stage1_models import MODELS, build_cache, choice_probs, fit_model, logit, simulate_schedule

SIGMA_REP = 0.45


def sample_params(model, rng):
    """Unified untruncated parameter priors across all social models (omega in [0.25, 0.85])."""
    c = float(rng.uniform(0.06, 0.22))
    c2 = float(rng.uniform(0.01, 0.09))
    beta = float(rng.uniform(5.0, 14.0))
    if model == "M_I":
        return np.array([c, c2, beta])
    lam = float(rng.uniform(0.15, 1.40))
    if model == "M_Decay":
        return np.array([c, c2, beta, lam, float(rng.uniform(0.25, 0.85))])
    return np.array([c, c2, beta, lam])


def simulate_subject(model, theta, sched, cache, rng, sigma_rep=SIGMA_REP):
    probs, rep_r0 = choice_probs(model, theta, sched, cache)
    u = rng.random(probs.shape[:2])[..., None]
    choices = (u > np.cumsum(probs, axis=-1)).sum(axis=-1)
    rep_logits = logit(rep_r0) + rng.normal(0.0, sigma_rep, size=rep_r0.shape)
    reports = 1.0 / (1.0 + np.exp(-np.clip(rep_logits, -12.0, 12.0)))
    return choices, reports


def run_recovery(n_per_model=25, n_param_subj=50, seed=42):
    rng = np.random.default_rng(seed)
    n_m = len(MODELS)
    conf_choice = np.zeros((n_m, n_m), dtype=int)
    conf_joint = np.zeros((n_m, n_m), dtype=int)

    for g_idx, g_model in enumerate(MODELS):
        for _ in range(n_per_model):
            sched = simulate_schedule(rng)
            cache = build_cache(sched)
            theta = sample_params(g_model, rng)
            choices, reports = simulate_subject(g_model, theta, sched, cache, rng)
            bic_c = [fit_model(m, choices, reports, sched, cache, False)[1] for m in MODELS]
            bic_j = [fit_model(m, choices, reports, sched, cache, True)[1] for m in MODELS]
            conf_choice[g_idx, int(np.argmin(bic_c))] += 1
            conf_joint[g_idx, int(np.argmin(bic_j))] += 1

    trues, hats_c, hats_j = [], [], []
    om_true, om_hat_c, om_hat_j = [], [], []
    for _ in range(n_param_subj):
        sched = simulate_schedule(rng)
        cache = build_cache(sched)
        th = sample_params("M_C", rng)
        ch, rep = simulate_subject("M_C", th, sched, cache, rng)
        trues.append(th)
        hats_c.append(fit_model("M_C", ch, rep, sched, cache, False)[2])
        hats_j.append(fit_model("M_C", ch, rep, sched, cache, True)[2])

        th_d = sample_params("M_Decay", rng)
        ch_d, rep_d = simulate_subject("M_Decay", th_d, sched, cache, rng)
        om_true.append(th_d[4])
        om_hat_c.append(fit_model("M_Decay", ch_d, rep_d, sched, cache, False)[2][4])
        om_hat_j.append(fit_model("M_Decay", ch_d, rep_d, sched, cache, True)[2][4])
    trues, hats_c, hats_j = np.array(trues), np.array(hats_c), np.array(hats_j)

    os.makedirs("results", exist_ok=True)
    with open("results/stage1_model_recovery.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "true_model", *MODELS])
        for mode, mat in [("choice_only", conf_choice), ("choice_plus_report", conf_joint)]:
            w.writerows([[mode, gm, *mat[gi]] for gi, gm in enumerate(MODELS)])

    names = ["c", "c2", "beta", "lambda"]
    om_rc = float(np.corrcoef(om_true, om_hat_c)[0, 1])
    om_rj = float(np.corrcoef(om_true, om_hat_j)[0, 1])
    with open("results/stage1_param_recovery.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["param", "r_choice", "r_joint"])
        for i, nm in enumerate(names):
            rc = float(np.corrcoef(trues[:, i], hats_c[:, i])[0, 1])
            rj = float(np.corrcoef(trues[:, i], hats_j[:, i])[0, 1])
            w.writerow([nm, f"{rc:.4f}", f"{rj:.4f}"])
        w.writerow(["omega_M_Decay", f"{om_rc:.4f}", f"{om_rj:.4f}"])

    acc_c = np.trace(conf_choice) / conf_choice.sum()
    acc_j = np.trace(conf_joint) / conf_joint.sum()
    print(f"=== Stage 1 Model Recovery (N={n_per_model}/model, Dir(1,1,1), unified priors) ===")
    print(f"Choice-Only overall accuracy : {acc_c:.3f}\n{conf_choice}")
    print(f"Choice+Report overall accuracy: {acc_j:.3f}\n{conf_joint}")
    print("\n=== Untruncated Parameter Recovery (Pearson r, N=50) ===")
    for i, nm in enumerate(names):
        rc = float(np.corrcoef(trues[:, i], hats_c[:, i])[0, 1])
        rj = float(np.corrcoef(trues[:, i], hats_j[:, i])[0, 1])
        print(f"  {nm:13s}: Choice-only r = {rc:.3f} | Choice+Report r = {rj:.3f}")
    print(f"  {'omega_M_Decay':13s}: Choice-only r = {om_rc:.3f} | Choice+Report r = {om_rj:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    for ax, mat, title in [
        (axes[0], conf_choice / n_per_model, f"Choice-Only BIC (Acc={acc_c:.1%})"),
        (axes[1], conf_joint / n_per_model, f"Choice+Report BIC (Acc={acc_j:.1%})"),
    ]:
        ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(n_m)); ax.set_xticklabels(MODELS, rotation=30)
        ax.set_yticks(range(n_m)); ax.set_yticklabels(MODELS)
        ax.set_xlabel("Recovered"); ax.set_ylabel("True"); ax.set_title(title)
        for i in range(n_m):
            for j in range(n_m):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                        color="white" if mat[i, j] > 0.5 else "black", fontsize=8)
    axes[2].scatter(om_true, om_hat_j, alpha=0.65, label=f"Joint (r={om_rj:.2f})")
    axes[2].scatter(om_true, om_hat_c, alpha=0.35, label=f"Choice (r={om_rc:.2f})")
    axes[2].plot([0.2, 0.9], [0.2, 0.9], "k--", lw=1)
    axes[2].set_xlabel("True omega (M_Decay)"); axes[2].set_ylabel("Recovered omega")
    axes[2].set_title("M_Decay Forgetting Recovery"); axes[2].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/stage1_recovery.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    run_recovery()
