import time
import pandas as pd
from .metrics import compute_metrics
from .methods import ssc_knn_proxy, ssc_lasso, lrr_ridge_proxy, ours_grassmannian

def run_benchmarks(dataset_list, methods, seed=0, method_params=None):
    method_params = method_params or {}
    method_map = {
        "ssc_knn": lambda X, k, r, p: ssc_knn_proxy(X, k, **p),
        "ssc_lasso": lambda X, k, r, p: ssc_lasso(X, k, **p),
        "lrr_ridge": lambda X, k, r, p: lrr_ridge_proxy(X, k, **p),
        "ours": lambda X, k, r, p: ours_grassmannian(X, k, r, **p),
    }
    names = {
        "ssc_knn": "SSC-kNN (proxy)",
        "ssc_lasso": "SSC-Lasso",
        "lrr_ridge": "LRR-ridge (proxy)",
        "ours": "Ours",
    }
    rows = []
    for ds in dataset_list:
        X, y, k, r = ds["X"], ds["y"], ds["k"], ds["r"]
        for m in methods:
            p = dict(method_params.get(m, {}))
            if "seed" not in p:
                p["seed"] = seed
            t0 = time.time()
            yhat = method_map[m](X, k, r, p)
            dt = time.time() - t0
            sc = compute_metrics(y, yhat)
            rows.append({
                "Dataset": ds["name"], "Method": names[m],
                "ACC": sc["ACC"], "NMI": sc["NMI"], "ARI": sc["ARI"], "Runtime(s)": dt
            })
    return pd.DataFrame(rows)
