"""ETTh1 96→96. Runs the upstream iTransformer with optional multiscale lag bias."""

from pathlib import Path
from types import SimpleNamespace
import os, sys, math, time, copy, json

os.chdir(Path(__file__).parent)
sys.path.insert(0, "upstream/iTransformer")
import numpy as np, pandas as pd, torch
from torch import nn
from model.iTransformer import Model

torch.set_num_threads(4)
device = "cuda" if torch.cuda.is_available() else "cpu"
cfg = SimpleNamespace(
    seq_len=96,
    pred_len=96,
    output_attention=False,
    use_norm=True,
    d_model=64,
    embed="timeF",
    freq="h",
    dropout=0.1,
    class_strategy="projection",
    factor=3,
    n_heads=4,
    d_ff=128,
    activation="gelu",
    e_layers=2,
)


def lag_prior(train):
    # Gain from adding source lags to an autoregression of each target.
    y = train[24:]
    z = np.stack([train[24 - k : -k] for k in (1, 2, 6, 12, 24)], -1)
    p = np.zeros((7, 7))
    for i in range(7):

        def err(x):
            return np.mean(
                (y[:, i] - x @ np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.1, x.T @ y[:, i]))
                ** 2
            )

        ref = err(z[:, i])
        for j in range(7):
            if i != j:
                p[i, j] = max(0, 1 - err(np.c_[z[:, i], z[:, j]]) / ref)
    return p / (p.max(1, keepdims=True) + 1e-6)


class Biased(nn.Module):
    def __init__(self, prior, drop):
        super().__init__()
        self.register_buffer("prior", torch.tensor(prior, dtype=torch.float32))
        self.alpha = nn.Parameter(torch.full((1, 4, 1, 1), 0.5))
        self.drop = drop

    def forward(self, q, k, v, *args, **kw):
        a = torch.einsum("blhe,bshe->bhls", q, k) / math.sqrt(q.size(-1))
        w = self.drop((a + self.alpha * self.prior).softmax(-1))
        return torch.einsum("bhls,bshd->blhd", w, v).contiguous(), None


class Multiscale(nn.Module):
    def __init__(self, orig):
        super().__init__()
        self.orig = orig
        self.coarse = nn.Linear(16 + 4, 64, bias=False)

    def forward(self, x, marks):
        b, t, n = x.shape
        agg = torch.cat([x.transpose(1, 2).reshape(b, n, -1, k).mean(-1) for k in [6, 24]], -1)
        return self.orig(x, marks) + self.coarse(agg)


def run():
    df = pd.read_csv("ETTh1.csv")
    assert len(df) >= 14400 and df.date.is_unique
    a = df.values[:14400, 1:].astype(float)
    a = (a - a[:8640].mean(0)) / a[:8640].std(0)
    prior = lag_prior(a[:8640])
    np.savetxt("results/lag.csv", prior, delimiter=",")
    data = (
        torch.tensor(a, dtype=torch.float32, device=device)
        .unfold(0, 192, 1)
        .transpose(1, 2)
        .contiguous()
    )
    train, val, test = data[: 8640 - 191], data[8640 - 96 : 11520 - 191], data[11520 - 96 :]
    assert (len(train), len(val), len(test)) == (8449, 2785, 2785)
    print(device, df.date.iloc[[8640, 11520, 14399]].tolist())
    rows = []
    hist = []
    for seed in [11, 23, 37]:
        for mode in ["base", "lag_scale"]:
            t = time.perf_counter()
            torch.manual_seed(seed)
            m = Model(cfg)
            if mode != "base":
                m.enc_embedding = Multiscale(m.enc_embedding)
                for layer in m.encoder.attn_layers:
                    a1 = layer.attention
                    a1.inner_attention = Biased(prior, a1.inner_attention.dropout)
            m = m.to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=0.001)

            def pred(x):
                return m(x[:, :96], None, None, None)

            @torch.no_grad()
            def evaluate(xs):
                m.eval()
                return torch.cat([pred(x) for x in xs.split(256)])

            best = float("inf")
            torch.manual_seed(seed)
            for epoch in range(10):
                m.train()
                for idx in torch.randperm(len(train), device=device).split(128):
                    x = train[idx]
                    loss = (pred(x) - x[:, 96:]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                e = (evaluate(val) - val[:, 96:]).square().mean().item()
                hist.append([seed, mode, epoch + 1, e])
                if e < best:
                    best = e
                    state = copy.deepcopy(m.state_dict())
                    ep = epoch + 1
            m.load_state_dict(state)
            torch.save(state, f"results/{mode}_{seed}.pt")
            y = evaluate(test)
            delta = y - test[:, 96:]
            row = dict(
                seed=seed,
                mode=mode,
                best_epoch=ep,
                val=best,
                mse=delta.square().mean().item(),
                mae=delta.abs().mean().item(),
                seconds=time.perf_counter() - t,
                device=device,
            )
            rows.append(row)
            print(row, flush=True)
            np.savez_compressed(
                f"results/{mode}_{seed}.npz",
                mse=delta.square().mean((1, 2)).cpu().numpy(),
                forecast=y[0].cpu().numpy(),
                target=test[0, 96:].cpu().numpy(),
            )
            pd.DataFrame(rows).to_csv("results/runs.csv", index=False)
            pd.DataFrame(hist, columns=["seed", "mode", "epoch", "val_mse"]).to_csv(
                "results/training.csv", index=False
            )
    print(pd.DataFrame(rows).groupby("mode")[["mse", "mae"]].mean())


if __name__ == "__main__":
    run()
