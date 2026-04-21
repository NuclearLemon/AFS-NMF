import numpy as np
from sklearn.base import BaseEstimator
from utils.setting import Setting


def compute_nmf_obj(V, W, H):
    V_approx = np.dot(W, H)
    rec_error_sq = np.sum(np.square(V - V_approx))
    v_norm_sq = np.sum(np.square(V))
    return rec_error_sq / (v_norm_sq + 1e-12)


class NMF(BaseEstimator):
    def __init__(self, n_comp=None, init=None, max_iter=100, info=True):
        self.X, self.W, self.H = None, None, None
        self.obj_list, self.time_list = [], []
        self.n_comp = n_comp
        self.init = init
        self.max_iter = max_iter
        self.info = info

    @classmethod
    def init_by_params(cls, setting=Setting()):
        n_comp = setting.get_n_component()
        max_iter = setting.get_max_iter()
        init = setting.get_init()
        info = setting.get_info()
        return cls(n_comp=n_comp, max_iter=max_iter, init=init, info=info)

    def _transform(self):
        return self.H.T

    def fit(self, data, info=True):
        # X: (m * n)
        self.X = data
        self.compute(info=info)
        return self

    def fit_transform(self, data, label=None):
        self.fit(data)
        return self._transform()

    def transform(self, data=None):
        assert self.H is not None
        return self._transform()

    def compute(self, info=True):
        pass

    def get_res(self, obj=False):
        if obj:
            return self.obj_list
        else:
            return [self.W, self.H, self.obj_list]

    def get_time_list(self):
        return self.time_list
