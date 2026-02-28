from subspace_bench.datasets import load_named_datasets
from subspace_bench.runner import run_benchmarks

ds = load_named_datasets(["iris","wine","breast_cancer"], seed=0)
df = run_benchmarks(
    ds, ["ssc_knn","lrr_ridge","ours"], seed=0,
    method_params={
        "ssc_knn": {"knn": 8},
        "lrr_ridge": {"lam": 1.0},
        "ours": {"n_init": 5, "max_iter": 30},
    }
)
for c in ["ACC","NMI","ARI"]:
    df[c] = df[c].round(4)
df["Runtime(s)"] = df["Runtime(s)"].round(3)
print(df.to_string(index=False))
