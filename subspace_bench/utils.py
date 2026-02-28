import numpy as np
from sklearn.cluster import SpectralClustering

def spectral_from_affinity(W, k, seed=0, n_init=10):
    W = np.asarray(W, dtype=float)
    W = np.maximum(W, 0.0)
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    if np.allclose(W, 0):
        rng = np.random.RandomState(seed)
        return rng.randint(0, k, size=W.shape[0])
    sc = SpectralClustering(
        n_clusters=k, affinity="precomputed", assign_labels="kmeans",
        random_state=seed, n_init=n_init
    )
    return sc.fit_predict(W)

def top_r_projector_from_cov(S, r):
    vals, vecs = np.linalg.eigh(S)
    U = vecs[:, -r:]
    return U @ U.T
