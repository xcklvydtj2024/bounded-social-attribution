"""Stage 1: Cooperation task generator (Dir(1,1,1) prior) and 5-model multi-start MLE/BIC."""

import numpy as np
from scipy.optimize import minimize

# Objective success probability P(a_t + e_t + X_t >= 3), shape (a_t, K_t, e_t)
P_SUCCESS = np.array([
    [[0.10, 0.30, 0.50], [0.10, 0.55, 0.85]],  # a_t = 0
    [[0.30, 0.50, 1.00], [0.55, 0.85, 1.00]],  # a_t = 1
    [[0.50, 1.00, 1.00], [0.85, 1.00, 1.00]],  # a_t = 2
], dtype=np.float64)
Z_LEVELS = np.array([0.20, 0.50, 0.80], dtype=np.float64)
Z_PROBS = np.array([0.40, 0.35, 0.25], dtype=np.float64)
MODELS = ("M_I", "M_R", "M_H", "M_Decay", "M_C")
OMEGA_GRID = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
MULTI_STARTS = (
    (0.12, 0.04, 8.0, 0.60),
    (0.05, 0.08, 14.0, 1.30),
    (0.22, 0.01, 4.5, 0.25),
)
EPS_LAPSE = 0.02


def excess_burden(r):
    """Expected unilateral excess work D(e) = E_{u~r}[max(e - u, 0) / 2]."""
    d = np.zeros_like(r, dtype=np.float64)
    d[..., 1] = 0.5 * r[..., 0]
    d[..., 2] = r[..., 0] + 0.5 * r[..., 1]
    return d


def logit(p, eps=1e-4):
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def simulate_schedule(rng, n_blocks=12, n_hist=6, n_trials=8, probes_per_block=2):
    """Generate 12 blocks from exact Dir(1,1,1) prior with sparse in-task a_t=0 attribution probes."""
    hist_seq = np.zeros((n_blocks, n_hist), dtype=np.int64)
    thetas = rng.dirichlet(np.ones(3), size=n_blocks)
    z = np.zeros((n_blocks, n_trials), dtype=np.float64)
    u = np.zeros((n_blocks, n_trials), dtype=np.int64)
    a = np.zeros((n_blocks, n_trials), dtype=np.int64)
    probe_mask = np.zeros((n_blocks, n_trials), dtype=bool)
    k_gain = rng.integers(0, 2, size=(n_blocks, n_trials))
    for b in range(n_blocks):
        hist_seq[b] = rng.choice(3, size=n_hist, p=thetas[b])
        z[b] = rng.choice(Z_LEVELS, size=n_trials, p=Z_PROBS)
        u[b] = rng.choice(3, size=n_trials, p=thetas[b])
        a[b] = np.where(rng.random(n_trials) < z[b], 0, u[b])
        zero_idx = np.flatnonzero(a[b] == 0)
        if zero_idx.size > 0:
            picked = rng.choice(zero_idx, size=min(probes_per_block, zero_idx.size), replace=False)
            probe_mask[b, picked] = True
    hist_counts = np.stack([(hist_seq == c).sum(axis=1) for c in range(3)], axis=1)
    return dict(
        hist_seq=hist_seq, hist_counts=hist_counts, thetas=thetas, z=z, u=u, a=a,
        p_tab=P_SUCCESS[a, k_gain], probe_mask=probe_mask,
    )


def exact_causal_beliefs(hist_counts, z, a, alpha0=1.0):
    """Exact Bayes-optimal Dirichlet-mixture causal explaining-away under Dir(alpha0)."""
    B, T = z.shape
    r = np.zeros((B, T, 3), dtype=np.float64)
    for b in range(B):
        w, ex = np.array([1.0]), hist_counts[b][None, :].astype(np.float64)
        for t in range(T):
            al = alpha0 + ex
            pis = al / al.sum(axis=1, keepdims=True)
            pi = (w[:, None] * pis).sum(axis=0)
            zt, at = float(z[b, t]), int(a[b, t])
            if at > 0:
                r[b, t, at] = 1.0
                w = w * pis[:, at]
                ex[:, at] += 1.0
            else:
                denom = max(zt + (1.0 - zt) * pi[0], 1e-12)
                r[b, t] = [pi[0] / denom, zt * pi[1] / denom, zt * pi[2] / denom]
                w = np.concatenate([w * zt, w * (1.0 - zt) * pis[:, 0]])
                ex = np.vstack([ex, ex + np.array([1.0, 0.0, 0.0])])
                keep = w > 1e-8
                w, ex = w[keep], ex[keep]
            w /= max(w.sum(), 1e-300)
    return r


def forgetting_causal_beliefs(hist_seq, z, a, omega, alpha0=1.0):
    """Single-Dirichlet sequential exponential forgetting with moment-matched explaining-away."""
    B, T = z.shape
    r = np.zeros((B, T, 3), dtype=np.float64)
    for b in range(B):
        ex = np.zeros(3, dtype=np.float64)
        for u_h in hist_seq[b]:
            ex = omega * ex
            ex[int(u_h)] += 1.0
        for t in range(T):
            ex = omega * ex
            al = alpha0 + ex
            pi = al / al.sum()
            zt, at = float(z[b, t]), int(a[b, t])
            if at > 0:
                r[b, t, at] = 1.0
                ex[at] += 1.0
            else:
                denom = max(zt + (1.0 - zt) * pi[0], 1e-12)
                r[b, t] = [pi[0] / denom, zt * pi[1] / denom, zt * pi[2] / denom]
                ex[0] += (1.0 - zt) * pi[0] / denom
    return r


def devaluation_beliefs(hist_counts, a, alpha0=1.0):
    """Non-causal empirical devaluation ignoring z_t explaining-away in both choices and reports."""
    B, T = a.shape
    deficit = np.zeros((B, T), dtype=np.float64)
    r0 = np.zeros((B, T), dtype=np.float64)
    for b in range(B):
        al = alpha0 + hist_counts[b].astype(np.float64)
        for t in range(T):
            al[int(a[b, t])] += 1.0
            pi = al / al.sum()
            r0[b, t] = pi[0]
            deficit[b, t] = 1.0 - 0.5 * (pi[1] + 2.0 * pi[2])
    return deficit, r0


def heuristic_beliefs(hist_counts, z, a, alpha0=1.0):
    """Simple cue-weighted heuristic without Bayesian normalizing denominator."""
    B, T = z.shape
    r = np.zeros((B, T, 3), dtype=np.float64)
    for b in range(B):
        al = alpha0 + hist_counts[b].astype(np.float64)
        for t in range(T):
            pi = al / al.sum()
            zt, at = float(z[b, t]), int(a[b, t])
            if at > 0:
                r[b, t, at] = 1.0
                al[at] += 1.0
            else:
                r[b, t] = [(1.0 - zt) + zt * pi[0], zt * pi[1], zt * pi[2]]
                al[0] += (1.0 - zt)
    return r


def build_cache(sched):
    """Precompute belief arrays and in-task probe predictions for all 5 models."""
    pm = sched["probe_mask"]
    rC = exact_causal_beliefs(sched["hist_counts"], sched["z"], sched["a"])
    deficit, rR0 = devaluation_beliefs(sched["hist_counts"], sched["a"])
    rH = heuristic_beliefs(sched["hist_counts"], sched["z"], sched["a"])
    decay = {}
    for om in OMEGA_GRID:
        rd = forgetting_causal_beliefs(sched["hist_seq"], sched["z"], sched["a"], omega=om)
        decay[om] = (excess_burden(rd), rd[pm, 0])
    return dict(
        DC=excess_burden(rC), DH=excess_burden(rH), deficit=deficit,
        rep_rC0=rC[pm, 0], rep_rR0=rR0[pm], rep_rH0=rH[pm, 0], decay=decay,
    )


def choice_probs(model, theta, sched, cache, omega=None):
    """Return choice probabilities (B, T, 3) and in-task probe predictions (n_probes,)."""
    c, c2, beta = theta[0], theta[1], theta[2]
    e = np.array([0.0, 1.0, 2.0])[None, None, :]
    cost, p_tab = c * e + c2 * (e ** 2), sched["p_tab"]
    if model == "M_I":
        v, rep_r0 = p_tab - cost, cache["rep_rC0"]
    elif model == "M_R":
        v, rep_r0 = np.exp(-theta[3] * cache["deficit"][:, :, None]) * p_tab - cost, cache["rep_rR0"]
    elif model == "M_H":
        v, rep_r0 = p_tab - cost - theta[3] * cache["DH"], cache["rep_rH0"]
    elif model == "M_C":
        v, rep_r0 = p_tab - cost - theta[3] * cache["DC"], cache["rep_rC0"]
    elif model == "M_Decay":
        om = omega if omega is not None else theta[4]
        if om in cache["decay"]:
            dd, rep_r0 = cache["decay"][om]
        else:
            rd = forgetting_causal_beliefs(sched["hist_seq"], sched["z"], sched["a"], omega=om)
            dd, rep_r0 = excess_burden(rd), rd[sched["probe_mask"], 0]
        v = p_tab - cost - theta[3] * dd
    lg = beta * v
    lg -= lg.max(axis=-1, keepdims=True)
    pr = np.exp(lg)
    return (1.0 - EPS_LAPSE) * (pr / pr.sum(axis=-1, keepdims=True)) + EPS_LAPSE / 3.0, rep_r0


def fit_model(model, choices, reports, sched, cache, use_report=False):
    """Multi-start individual-level MLE with L-BFGS-B (profile over OMEGA_GRID for M_Decay)."""
    bounds = [(0.0, 0.6), (0.0, 0.3), (0.5, 25.0)]
    if model != "M_I":
        bounds.append((0.0, 3.0))
    n_dim = len(bounds)
    b_idx, t_idx = np.indices(choices.shape)
    rep_y = logit(reports) if (use_report and reports.size > 0) else None
    n_obs = choices.size + (rep_y.size if rep_y is not None else 0)
    k_par = n_dim + (1 if model == "M_Decay" else 0) + (1 if rep_y is not None else 0)

    def _fit_once(om=None):
        def obj(th):
            pr, rep_r0 = choice_probs(model, th, sched, cache, omega=om)
            nll = -np.sum(np.log(np.clip(pr[b_idx, t_idx, choices], 1e-12, 1.0)))
            if rep_y is not None:
                resid = rep_y - logit(rep_r0)
                sig2 = max(float(np.mean(resid ** 2)), 0.05 ** 2)
                nll += 0.5 * resid.size * (np.log(2.0 * np.pi * sig2) + 1.0)
            return float(nll)

        best_fun, best_x = np.inf, None
        for s0 in MULTI_STARTS:
            res = minimize(obj, list(s0[:n_dim]), method="L-BFGS-B", bounds=bounds)
            if res.fun < best_fun:
                best_fun, best_x = float(res.fun), res.x
        th_out = np.append(best_x, om) if om is not None else best_x
        return best_fun, th_out

    if model == "M_Decay":
        nll, th = min((_fit_once(om) for om in OMEGA_GRID), key=lambda z: z[0])
    else:
        nll, th = _fit_once()
    return nll, float(2.0 * nll + k_par * np.log(n_obs)), th
