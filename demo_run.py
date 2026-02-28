import argparse, os
from subspace_bench.datasets import load_named_datasets
from subspace_bench.runner import run_benchmarks

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["iris","wine","breast_cancer"])
    ap.add_argument("--methods", nargs="+", default=["ssc_knn","lrr_ridge","ours"])
    ap.add_argument("--digits_subset", type=int, default=700)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    ds = load_named_datasets(args.datasets, digits_subset=args.digits_subset, seed=args.seed)

    params = {
        "ssc_knn": {"knn": 8},
        "ssc_lasso": {"alpha": 0.02, "max_iter": 4000},
        "lrr_ridge": {"lam": 1.0},
        "ours": {"n_init": 5, "max_iter": 30},
    }

    df = run_benchmarks(ds, args.methods, seed=args.seed, method_params=params)
    for c in ["ACC","NMI","ARI"]:
        df[c] = df[c].round(4)
    df["Runtime(s)"] = df["Runtime(s)"].round(3)

    csv_path = os.path.join(args.outdir, "results_table.csv")
    md_path = os.path.join(args.outdir, "results_summary.md")
    df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False))

    print(df.to_string(index=False))
    print("\nSaved:", csv_path)
    print("Saved:", md_path)
