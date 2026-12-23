"""Re-evaluate both models, fit per-channel forecast combinations without test labels."""

from run import Model, cfg, Multiscale, Biased, np, pd, torch, device, lag_prior
from pathlib import Path
from scipy.optimize import minimize
import time

out = Path("results_v2")
out.mkdir(exist_ok=True)


def linear(x, y, lam):
    return np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)


def experts(x, truth, nt):
    # Forecast residuals relative to the last day, one linear model per series.
    center = x[:, -24:].mean(1, keepdims=True)
    features = x - center
    beta = []
    forecast = []
    for j in range(7):
        a = features[:, :, j]
        b = linear(a[:nt], truth[:nt, :, j] - center[:nt, :, j], 100.0)
        beta.append(b)
        forecast.append(a @ b + center[:, :, j])
    np.save(out / "ridge.npy", beta)
    daily = x.reshape(len(x), 4, 24, 7).mean(1)
    return [
        np.stack(forecast, -1),
        np.tile(daily, (1, 4, 1)),
        np.broadcast_to(x[:, -6:].mean(1, keepdims=True), x.shape),
    ]


def mix(preds, val_target, ntrain):
    vv = slice(ntrain, ntrain + len(val_target))
    weights = []
    for j in range(7):
        error = np.stack([(p[vv, :, j] - val_target[:, :, j]).reshape(-1) for p in preds], 1)
        cov = error.T @ error / len(error)
        res = minimize(
            lambda w: w @ cov @ w,
            np.ones(len(preds)) / len(preds),
            method="SLSQP",
            bounds=[(0, 1)] * len(preds),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": 1e-10},
        )
        assert res.success
        weights.append(res.x)
    w = np.array(weights).T
    return sum(p * t for p, t in zip(preds, w)), w


@torch.no_grad()
def neural(a, mode, seed, prior):
    m = Model(cfg)
    if mode == "lag_scale":
        m.enc_embedding = Multiscale(m.enc_embedding)
        for layer in m.encoder.attn_layers:
            att = layer.attention
            att.inner_attention = Biased(prior, att.inner_attention.dropout)
    m.load_state_dict(
        torch.load(f"results/{mode}_{seed}.pt", weights_only=True, map_location="cpu")
    )
    m.to(device).eval()
    return (
        torch.cat(
            [
                m(t, None, None, None)
                for t in torch.tensor(a, dtype=torch.float32, device=device).split(256)
            ]
        )
        .cpu()
        .numpy()
    )


def online(a, start, count):
    # Predict in 24-hour blocks using only completed 96-hour targets.
    # The newest fit target ends strictly before the first new forecast origin.
    xy = np.lib.stride_tricks.sliding_window_view(a, 192, axis=0).transpose(0, 2, 1)
    result = []
    for offset in range(0, count, 24):
        origin = start + offset
        history = xy[origin - 191 - 2160 : origin - 191]
        assert len(history) == 2160
        inputs = history[:, :96]
        center = inputs[:, -24:].mean(1, keepdims=True)
        now = xy[origin - 96 : origin - 96 + min(count - offset, 24), :96]
        mu = now[:, -24:].mean(1, keepdims=True)
        arr = []
        for j in range(7):
            w = linear(
                inputs[:, :, j] - center[:, :, j], history[:, 96:, j] - center[:, :, j], 120.0
            )
            arr.append((now[:, :, j] - mu[:, :, j]) @ w + mu[:, :, j])
        result.append(np.stack(arr, -1))
    return np.concatenate(result)


def main():
    frame = pd.read_csv("ETTh1.csv")
    a = frame.values[:, 1:].astype(float)
    a = (a - a[:8640].mean(0)) / a[:8640].std(0)
    w = np.lib.stride_tricks.sliding_window_view(a, 192, axis=0).transpose(0, 2, 1)
    keep = np.r_[0:8449, 8544:11329, 11424:14209]
    x, y = w[keep, :96], w[keep, 96:]
    nt, nv = 8449, 2785
    v = slice(nt, nt + nv)
    test = slice(nt + nv, None)
    prior = lag_prior(a[:8640])
    candidates = experts(x, y[:nt], nt)
    rows = []
    detail = []
    future = w[14400 - 96 :]
    x2 = future[:, :96]
    y2 = future[:, 96:]
    hold = []
    roll = online(a, 11520, 2785)
    roll2 = online(a, 14400, len(y2))
    for seed in (11, 23, 37):
        pred = {mode: neural(x, mode, seed, prior) for mode in ("base", "lag_scale")}
        values = [*pred.values(), *candidates]
        combo, weights = mix(values, y[v], nt)
        pred["ridge"] = candidates[0]
        pred["blend"] = combo
        pd.DataFrame(
            weights,
            index=["base", "lag_scale", "ridge", "day", "recent"],
            columns=frame.columns[1:],
        ).to_csv(out / f"weights_{seed}.csv")
        # Fixed mixtures prevent a seasonal validation period dominating all future weights.
        pred["equal"] = 0.5 * pred["lag_scale"] + 0.5 * pred["ridge"]
        normal = pred["lag_scale"][test]
        pred["causal"] = np.concatenate([pred["lag_scale"][: nt + nv], 0.5 * normal + 0.5 * roll])
        p2 = {mode: neural(x2, mode, seed, prior) for mode in ("base", "lag_scale")}
        beta = np.load(out / "ridge.npy")
        center = x2[:, -24:].mean(1, keepdims=True)
        p2["ridge"] = np.stack(
            [(x2[:, :, j] - center[:, :, j]) @ beta[j] + center[:, :, j] for j in range(7)], -1
        )
        p2["equal"] = 0.5 * p2["lag_scale"] + 0.5 * p2["ridge"]
        p2["causal"] = 0.5 * p2["lag_scale"] + 0.5 * roll2
        for name, p in p2.items():
            hold.append(
                dict(seed=seed, mode=name, mse=np.mean((p - y2) ** 2), mae=np.mean(abs(p - y2)))
            )
        np.savez_compressed(
            out / f"future_{seed}.npz",
            **{k: a1.astype("f") for k, a1 in p2.items()},
            target=y2.astype("f"),
        )
        for name, p in pred.items():
            e = p[test] - y[test]
            rows.append(
                dict(
                    seed=seed,
                    mode=name,
                    val_mse=np.mean((p[v] - y[v]) ** 2) if name != "causal" else np.nan,
                    mse=(e**2).mean(),
                    mae=abs(e).mean(),
                )
            )
            for j, key in enumerate(frame.columns[1:]):
                detail.append([seed, name, key, np.mean(e[:, :, j] ** 2), np.mean(abs(e[:, :, j]))])
        np.savez_compressed(
            out / f"test_{seed}.npz",
            **{name: p[test].astype("f") for name, p in pred.items()},
            target=y[test].astype("f"),
        )
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    pd.DataFrame(detail, columns=["seed", "mode", "variable", "mse", "mae"]).to_csv(
        out / "channels.csv", index=False
    )
    pd.DataFrame(hold).to_csv(out / "future.csv", index=False)
    print("future", pd.DataFrame(hold).groupby("mode").mean())
    print(df.groupby("mode").mean())


if __name__ == "__main__":
    main()
