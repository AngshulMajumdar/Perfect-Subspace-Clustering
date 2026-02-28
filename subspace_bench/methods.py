import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso
from .utils import spectral_from_affinity, top_r_projector_from_cov

def _row_normalize(X, eps=1e-12):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)

def ssc_knn_proxy(X, k, knn=8, seed=0):
    Xn = _row_normalize(X)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    n = X.shape[0]
    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        kk = min(knn, n - 1)
        idx = np.argpartition(-S[i], kk - 1)[:kk]
        W[i, idx] = np.maximum(S[i, idx], 0.0)
    W = 0.5 * (W + W.T)
    return spectral_from_affinity(W, k, seed=seed)

def ssc_lasso(X, k, alpha=0.02, seed=0, max_iter=4000):
    n = X.shape[0]
    Xn = _row_normalize(X)
    Xt = Xn.T
    C = np.zeros((n, n), dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        D = Xt[:, mask]
        y = Xt[:, i]
        model = Lasso(alpha=alpha, fit_intercept=False, max_iter=max_iter, random_state=seed)
        model.fit(D, y)
        C[i, mask] = np.abs(model.coef_)
    W = np.abs(C) + np.abs(C.T)
    return spectral_from_affinity(W, k, seed=seed)

def lrr_ridge_proxy(X, k, lam=1.0, seed=0):
    Xc = X.T
    n = X.shape[0]
    G = Xc.T @ Xc
    Z = np.linalg.solve(G + lam * np.eye(n), G)
    np.fill_diagonal(Z, 0.0)
    W = np.abs(Z) + np.abs(Z.T)
    return spectral_from_affinity(W, k, seed=seed)

def ours_grassmannian(X, k, r, n_init=5, max_iter=30, seed=0):
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    rng = np.random.RandomState(seed)
    best_obj = np.inf
    best_labels = None
    for t in range(n_init):
        z = KMeans(n_clusters=k, n_init=10, random_state=seed + 31 * t).fit_predict(X)
        Ps = []
        for j in range(k):
            idx = np.where(z == j)[0]
            if len(idx) < r:
                A = rng.randn(d, r)
                Q, _ = np.linalg.qr(A)
                U = Q[:, :r]
                Ps.append(U @ U.T)
            else:
                Ps.append(top_r_projector_from_cov(X[idx].T @ X[idx], r))
        prev_z = None
        for _ in range(max_iter):
            scores = np.stack([np.sum((X @ P) * X, axis=1) for P in Ps], axis=1)
            z = np.argmax(scores, axis=1)
            for j in range(k):
                if np.sum(z == j) == 0:
                    z[rng.randint(0, n)] = j
            Ps = []
            for j in range(k):
                idx = np.where(z == j)[0]
                Ps.append(top_r_projector_from_cov(X[idx].T @ X[idx], r))
            if prev_z is not None and np.all(prev_z == z):
                break
            prev_z = z.copy()
        obj = 0.0
        for j, P in enumerate(Ps):
            idx = np.where(z == j)[0]
            if len(idx):
                obj -= float(np.sum(np.sum((X[idx] @ P) * X[idx], axis=1)))
        if obj < best_obj:
            best_obj = obj
            best_labels = z.copy()
    return best_labels
