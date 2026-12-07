"""Stage 2: Memory-bounded NoisyGRU (with direct current-input skip) + KL bias-variance & double-pass."""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stage1_models import Z_LEVELS, Z_PROBS, exact_causal_beliefs

DH_GRID = (1, 2, 3, 4)
SIGMA_GRID = (0.0, 0.05, 0.10)
SEEDS = (0, 1, 2, 3, 4)
N_HIST, N_TRIALS = 6, 8


class NoisyGRU(nn.Module):
    """GRUCell with recurrent noise + direct skip of current input x_t so d_h isolates memory capacity."""

    def __init__(self, d_h, sigma=0.0):
        super().__init__()
        self.d_h, self.sigma = d_h, sigma
        self.cell = nn.GRUCell(4, d_h)      # input: [one_hot(a_t) in R^3, z_t in R^1]
        self.head = nn.Linear(d_h + 4, 3)   # readout sees recurrent memory h_t AND current input x_t

    def forward(self, a_seq, z_seq):
        B, T = a_seq.shape
        x = torch.cat([F.one_hot(a_seq, 3).float(), z_seq.unsqueeze(-1)], dim=-1)
        h = torch.zeros(B, self.d_h, device=a_seq.device)
        outs = []
        for t in range(T):
            h = self.cell(x[:, t], h)
            if self.sigma > 0.0:
                h = h + self.sigma * torch.randn_like(h)
            outs.append(self.head(torch.cat([h, x[:, t]], dim=-1)))
        return torch.stack(outs, dim=1)


def sample_batch(rng, batch_size):
    """Vectorized episode sampler strictly matched to Stage 1 Dir(1,1,1) and Z_PROBS."""
    T = N_HIST + N_TRIALS
    thetas = rng.dirichlet(np.ones(3), size=batch_size)
    cdf = np.cumsum(thetas, axis=1)
    u = (rng.random((batch_size, T, 1)) > cdf[:, None, :]).sum(axis=-1).astype(np.int64)
    z = np.zeros((batch_size, T), dtype=np.float32)
    z[:, N_HIST:] = rng.choice(Z_LEVELS, size=(batch_size, N_TRIALS), p=Z_PROBS)
    a = np.where(rng.random(z.shape) < z, 0, u)
    return a, z, u


def eval_kl_and_consistency(model, a_val, z_val, r_exact, n_mc=20):
    """Exact Jensen KL bias-variance decomposition + double-pass consistency on ambiguous a_t=0 trials."""
    model.eval()
    n_passes = n_mc if model.sigma > 0.0 else 1
    a_t, z_t = torch.from_numpy(a_val), torch.from_numpy(z_val)
    mask = a_val[:, N_HIST:] == 0
    p = np.clip(r_exact[mask], 1e-8, 1.0)
    torch.manual_seed(777)
    with torch.no_grad():
        passes = np.stack([F.softmax(model(a_t, z_t)[:, N_HIST:], -1).numpy()[mask] for _ in range(n_passes)])
    q_bar = np.clip(passes.mean(axis=0), 1e-8, 1.0)
    kl_bias = float(np.mean(np.sum(p * np.log(p / q_bar), axis=-1)))
    kl_total = float(np.mean([np.mean(np.sum(p * np.log(p / np.clip(q, 1e-8, 1.0)), axis=-1)) for q in passes]))
    kl_var = max(kl_total - kl_bias, 0.0)
    dp_diff = float(np.mean(np.abs(passes[0, :, 0] - passes[1, :, 0]))) if n_passes >= 2 else 0.0
    return kl_total, kl_bias, kl_var, dp_diff


def train_grid(n_steps=400, batch_size=256):
    os.makedirs("results/checkpoints", exist_ok=True)
    val_rng = np.random.default_rng(999)
    a_val, z_val, _ = sample_batch(val_rng, 500)
    h_cnt = np.stack([(a_val[:, :N_HIST] == c).sum(axis=1) for c in range(3)], axis=1)
    r_exact = exact_causal_beliefs(h_cnt, z_val[:, N_HIST:], a_val[:, N_HIST:])

    print("=== Stage 2 Skip-GRU Training (Amortized Discrete Feedback u_t, Matched Dir(1,1,1) & Z_PROBS) ===")
    rows = []
    for d_h in DH_GRID:
        for sigma in SIGMA_GRID:
            tots, biases, vars_, dps = [], [], [], []
            for seed in SEEDS:
                torch.manual_seed(seed + 100 * d_h)
                rng = np.random.default_rng(seed + 1000 * d_h + int(sigma * 100))
                net = NoisyGRU(d_h, sigma=sigma)
                opt = torch.optim.Adam(net.parameters(), lr=1.5e-2)
                for _ in range(n_steps):
                    a_b, z_b, u_b = sample_batch(rng, batch_size)
                    logits = net(torch.from_numpy(a_b), torch.from_numpy(z_b))
                    loss = F.cross_entropy(logits[:, N_HIST:].reshape(-1, 3),
                                           torch.from_numpy(u_b[:, N_HIST:]).reshape(-1))
                    opt.zero_grad(); loss.backward(); opt.step()
                kt, kb, kv, dp = eval_kl_and_consistency(net, a_val, z_val, r_exact)
                tots.append(kt); biases.append(kb); vars_.append(kv); dps.append(dp)
                torch.save(net.state_dict(), f"results/checkpoints/gru_d{d_h}_s{sigma:.2f}_seed{seed}.pt")
            rows.append((d_h, sigma, np.mean(tots), np.mean(biases), np.mean(vars_), np.mean(dps)))
            print(f"  d_h={d_h}, s={sigma:.2f} -> KL_tot={np.mean(tots):.4f} "
                  f"(bias={np.mean(biases):.4f}, var={np.mean(vars_):.4f}) | DP_|dr0|={np.mean(dps):.4f}", flush=True)
    np.savetxt("results/stage2_kl_summary.csv", np.array(rows), delimiter=",",
               header="d_h,sigma,kl_total,kl_bias,kl_var,dp_abs_diff", comments="", fmt="%.5f")


if __name__ == "__main__":
    train_grid()
