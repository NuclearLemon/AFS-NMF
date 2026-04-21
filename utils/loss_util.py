import numpy as np


def compute_nmf_obj(V, W, H):
    V_approx = np.dot(W, H)
    rec_error_sq = np.sum(np.square(V - V_approx))
    v_norm_sq = np.sum(np.square(V))
    return rec_error_sq / (v_norm_sq + 1e-12)
