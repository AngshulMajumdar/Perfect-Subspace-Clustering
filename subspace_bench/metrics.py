import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

def clustering_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    D = int(max(y_true.max(), y_pred.max()) + 1)
    W = np.zeros((D, D), dtype=int)
    for a, b in zip(y_true, y_pred):
        W[a, b] += 1
    r, c = linear_sum_assignment(W.max() - W)
    return W[r, c].sum() / len(y_true)

def compute_metrics(y_true, y_pred):
    return {
        "ACC": float(clustering_accuracy(y_true, y_pred)),
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
    }
