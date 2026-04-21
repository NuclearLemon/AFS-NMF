import math
import torch
from torch import nn
import torch.nn.functional as F


class Rectifier(nn.Module):
    def __init__(self, r, device='cpu', dtype=torch.float32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(r, 4 * r),
            nn.GELU(),
            nn.Linear(4 * r, r)
        ).to(device=device, dtype=dtype)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.scale = nn.Parameter(torch.tensor(0.01))

    def forward(self, x):
        return self.net(x) * self.scale


class AFS_NMF(nn.Module):
    def __init__(self, m, r, l=15, rho=10, init=None, device="cpu", seed=1, eps=1e-6, dtype=torch.float32,
                 use_init=True, use_learnable=True, use_refiner=True):
        super(AFS_NMF, self).__init__()
        self.config = {
            'init': use_init,
            'learnable': use_learnable,
            'refiner': use_refiner
        }
        torch.manual_seed(seed)
        self.m, self.r, self.layers = int(m), int(r), int(l)
        self.device = device
        self.dtype = dtype
        self.eps = float(eps)

        if init is None:
            init = torch.empty(m, r, dtype=dtype)
            nn.init.xavier_uniform_(init)
            init = torch.abs(init)
        elif not torch.is_tensor(init):
            init = torch.tensor(init, dtype=dtype)
        self.w_init_raw = nn.Parameter(init.to(device))

        self.base_rho = float(rho)
        if self.config['learnable']:
            rho_vals = torch.logspace(math.log10(self.base_rho), math.log10(self.base_rho * 10), steps=l)
        else:
            rho_vals = torch.full((l,), self.base_rho)

        self.log_rho_w, self.log_rho_h = nn.ParameterList(), nn.ParameterList()
        self.momentum_w, self.momentum_h = nn.ParameterList(), nn.ParameterList()

        for k in range(l):
            p_rw = nn.Parameter(torch.full((r,), math.log(rho_vals[k]), device=device, dtype=dtype))
            p_rh = nn.Parameter(torch.full((r,), math.log(rho_vals[k]), device=device, dtype=dtype))
            p_mw = nn.Parameter(torch.full((r,), 0.0, device=device, dtype=dtype))
            p_mh = nn.Parameter(torch.full((r,), 0.0, device=device, dtype=dtype))
            if not self.config['learnable']:
                p_rw.requires_grad, p_rh.requires_grad = False, False
                p_mw.requires_grad, p_mh.requires_grad = False, False
            self.log_rho_w.append(p_rw)
            self.log_rho_h.append(p_rh)
            self.momentum_w.append(p_mw)
            self.momentum_h.append(p_mh)
        self.w_rectifiers, self.h_rectifiers = nn.ModuleList(), nn.ModuleList()

        for k in range(l):
            if self.config['refiner']:
                self.w_rectifiers.append(Rectifier(r, dtype=dtype, device=device))
                self.h_rectifiers.append(Rectifier(r, dtype=dtype, device=device))
            else:
                self.w_rectifiers.append(None)
                self.h_rectifiers.append(None)

        self.register_buffer('layer_weights', torch.linspace(0.1, 1.0, l, dtype=dtype))

    def get_obj(self, V, W, H):
        return (torch.norm(V - W.mm(H), p="fro") ** 2) / (2.0 * float(V.shape[1]))

    def _safe_rho(self, log_rho):
        return torch.exp(log_rho).clamp(min=1e-2, max=1e5)

    def forward(self, data, test=False):
        V = data.to(self.device, dtype=self.dtype)
        m, b = V.shape
        I_r = torch.eye(self.r, device=self.device, dtype=self.dtype)

        if self.config['init']:
            W0 = F.softplus(self.w_init_raw)
            H0 = F.relu(torch.linalg.solve(W0.t().mm(W0) + 1e-2 * I_r, W0.t().mm(V)))
        else:
            W0 = torch.abs(torch.randn(self.m, self.r, device=self.device, dtype=self.dtype)) * 0.1
            H0 = torch.abs(torch.randn(self.r, b, device=self.device, dtype=self.dtype)) * 0.1

        X, Y = W0.clone(), H0.clone()
        Lamb_w = torch.zeros(m, self.r, device=self.device, dtype=self.dtype)
        Lamb_h = torch.zeros(self.r, b, device=self.device, dtype=self.dtype)
        X_prev, Y_prev = X.clone(), Y.clone()
        Ws, Hs, Objs = [], [], []

        for k in range(self.layers):
            rho_w, rho_h = self._safe_rho(self.log_rho_w[k]), self._safe_rho(self.log_rho_h[k])
            alpha_w, alpha_h = torch.sigmoid(self.momentum_w[k]), torch.sigmoid(self.momentum_h[k])

            X_hat = X + alpha_w.unsqueeze(0) * (X - X_prev)
            RHS_w = V.mm(Y.t()) - Lamb_w + X_hat * rho_w.unsqueeze(0)
            W = torch.linalg.solve((Y.mm(Y.t()) + torch.diag(rho_w)).t(), RHS_w.t()).t()
            if self.w_rectifiers[k] is not None:
                delta_w = self.w_rectifiers[k](W)
                W = W + delta_w
            X_prev = X
            X = F.relu(W + Lamb_w / rho_w.unsqueeze(0))
            Lamb_w = Lamb_w + rho_w.unsqueeze(0) * (W - X)

            Y_hat = Y + alpha_h.unsqueeze(1) * (Y - Y_prev)
            RHS_h = X.t().mm(V) - Lamb_h + Y_hat * rho_h.unsqueeze(1)
            H = torch.linalg.solve(X.t().mm(X) + torch.diag(rho_h), RHS_h)
            if self.h_rectifiers[k] is not None:
                H_T = H.t()
                delta_h = self.h_rectifiers[k](H_T)
                H = (H_T + delta_h).t()
            Y_prev = Y
            Y = F.relu(H + Lamb_h / rho_h.unsqueeze(1))
            Lamb_h = Lamb_h + rho_h.unsqueeze(1) * (H - Y)

            Ws.append(X)
            Hs.append(Y)

            if not test:
                current_obj = self.get_obj(V, X, Y)
                Objs.append(current_obj * self.layer_weights[k])

        if test:
            return Ws, Hs
        return Ws, Hs, Objs

    @torch.no_grad()
    def inspect_params(self):
        print(f"Config: {self.config}")
        print("Rho_W (Layer-wise Mean):")
        print([f"{self._safe_rho(rho).mean().item():.4f}" for rho in self.log_rho_w])
        print("Rho_H (Layer-wise Mean):")
        print([f"{self._safe_rho(rho).mean().item():.4f}" for rho in self.log_rho_h])

    def name(self):
        return (f"AFS-NMF_L{self.layers}_"
                f"Init{int(self.config['init'])}_"
                f"Opt{int(self.config['learnable'])}_"
                f"Ref{int(self.config['refiner'])}")
