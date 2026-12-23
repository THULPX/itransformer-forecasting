from pathlib import Path
import os, numpy as np, pandas as pd

os.chdir(Path(__file__).resolve().parent)
out = Path("results_v2")


def read(name="runs"):
    return pd.read_csv(out / (name + ".csv"))


def save(df, name):
    print(name, df.to_string())
    df.to_csv(out / (name + ".csv"))


both = []
for split, file, n in [("test", "runs", 2785), ("future", "future", 2925)]:
    a = read(file)
    for seed, part in a.groupby("seed"):
        z = np.load(out / f"{split}_{seed}.npz")
        assert z["target"].shape == (n, 96, 7)
        for r in part.itertuples():
            err = z[r.mode] - z["target"]
            assert np.isclose(np.mean(err**2), r.mse) and np.isclose(abs(err).mean(), r.mae)
    both.append(a.assign(split=split))
save(
    pd.concat(both)
    .groupby(["split", "mode"])
    .agg(mse=("mse", "mean"), mae=("mae", "mean"), mse_std=("mse", "std")),
    "summary",
)
