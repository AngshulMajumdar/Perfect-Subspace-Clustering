import numpy as np
from sklearn import datasets
from sklearn.preprocessing import StandardScaler

def load_named_datasets(names, digits_subset=700, seed=0):
    out = []
    names = [n.lower() for n in names]
    if "iris" in names:
        ds = datasets.load_iris()
        out.append(dict(name="Iris", X=ds.data, y=ds.target, r=2))
    if "wine" in names:
        ds = datasets.load_wine()
        out.append(dict(name="Wine", X=ds.data, y=ds.target, r=2))
    if "breast_cancer" in names or "bc" in names:
        ds = datasets.load_breast_cancer()
        out.append(dict(name="BreastCancer", X=ds.data, y=ds.target, r=2))
    if "digits" in names:
        ds = datasets.load_digits()
        rs = np.random.RandomState(seed)
        n = min(digits_subset, len(ds.data))
        idx = rs.choice(len(ds.data), size=n, replace=False)
        out.append(dict(name=f"Digits-{n}", X=ds.data[idx], y=ds.target[idx], r=10))
    for item in out:
        item["X"] = StandardScaler().fit_transform(item["X"])
        item["y"] = np.asarray(item["y"], dtype=int)
        item["k"] = int(np.unique(item["y"]).size)
    return out
