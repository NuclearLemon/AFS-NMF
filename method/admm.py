from time import time
import numpy as np
from method.nmf import NMF
from utils.loss_util import compute_nmf_obj
from utils.setting import Setting


class ADMM(NMF):
    def __init__(self, n_comp=None, init=None, max_iter=100, rho=10, info=True):
        super().__init__()
        self.X = None
        self.n_comp = n_comp
        self.init = init
        self.max_iter = max_iter
        self.rho = rho
        self.info = info

    @classmethod
    def init_by_params(cls, setting=Setting()):
        n_comp = setting.get_n_component()
        max_iter = setting.get_max_iter()
        init = setting.get_init()
        rho = setting.get_rho()
        info = setting.get_info()
        return cls(n_comp=n_comp, max_iter=max_iter, init=init, rho=rho, info=info)

    def compute(self, info=True):
        m, n = self.X.shape
        V = self.X  # V: (m, n)
        W0, H0 = self.init
        W, H = W0.copy(), H0.copy()
        if info:
            print(f"Init Obj: {compute_nmf_obj(V, W, H)}")
        self.obj_list.append(compute_nmf_obj(V, W, H))
        self.time_list.append(0)
        Lamb_w, Lamb_h = np.zeros((m, self.n_comp)), np.zeros((self.n_comp, n))
        W_p, H_p = W.copy(), H.copy()
        if isinstance(self.max_iter, list):
            max_iter = self.max_iter[-1]
            multi_res = True
            self.W, self.H = [W], [H]
        else:
            max_iter = self.max_iter
            multi_res = False
        for i in range(1, max_iter + 1):
            start = time()
            # update W
            hht_alpha_i_inv = np.linalg.inv(np.dot(H, H.T) + self.rho * np.eye(self.n_comp))
            W = np.dot(V.dot(H.T) - Lamb_w + self.rho * W_p, hht_alpha_i_inv)
            # update H
            wtw_beta_i_inv = np.linalg.inv(np.dot(W.T, W) + self.rho * np.eye(self.n_comp))
            H = np.dot(wtw_beta_i_inv, np.dot(W.T, V) - Lamb_h + self.rho * H_p)
            # update W_p, H_p
            W_p = np.maximum(0, W + Lamb_w / self.rho)
            H_p = np.maximum(0, H + Lamb_h / self.rho)
            # update lamb
            Lamb_w += self.rho * (W - W_p)
            Lamb_h += self.rho * (H - H_p)
            # self.obj_list.append(compute_nmf_obj(V, W, H))
            self.obj_list.append(compute_nmf_obj(V, W_p, H_p))
            end = time()
            self.time_list.append(end - start)
            if multi_res and i in self.max_iter:
                # self.W.append(W)
                # self.H.append(H)
                self.W.append(W_p)
                self.H.append(H_p)
            if info:
                print(f"[Iter {i}] f-norm: [W:{np.linalg.norm(W, 'fro'): .2f}, "
                      f"H: {np.linalg.norm(H, 'fro'): .2f}], Loss: {self.obj_list[-1]:.6f}")
        if not multi_res:
            # self.W, self.H = W.copy(), H.copy()
            self.W, self.H = W_p.copy(), H_p.copy()
