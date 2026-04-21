import warnings
from functools import reduce
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from PIL import Image
from sklearn.decomposition import MiniBatchNMF
from torch.utils.data import DataLoader, WeightedRandomSampler
from method.NAGNMF import NAGNMF
from utils.data_loader import RandDataset
from utils.method_util import eval_reconstruct, set_seed
from utils.sbi import SBI, D_CAVIAR1, D_CAVIAR2, D_HIGHWAY1, D_HIGHWAY2, sbi_data_dict


# data_combine_list = [D_HIGHWAY1, D_CAVIAR1, D_HIGHWAY2, D_CAVIAR2]
data_combine_list = [D_CAVIAR2, ]

cuda = True
if not cuda:
    torch.set_default_dtype(torch.float64)
dtype = torch.float32
device = torch.device("cuda") if cuda and torch.cuda.is_available() else torch.device("cpu")

layer = 10
global_seed = 42
set_seed(global_seed)
r = 50
hidden = 64
b = 200
n_sample = 400
indep_epoch, indep_inner = 20, 2
source_epoch, source_inner = 30, 1
target_epoch, target_inner = 10, 1
indep_lr = 1e-3
source_lr = 1e-3
target_lr = 5e-4
noise_std = 0.02
eval_gap = 10
trace_points = [1, 3, 5, 10]
rgb = False

if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def make_fixed_init(m, n, r_, seed, device_, dtype_):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    w = torch.rand(m, r_, generator=g, dtype=dtype_).to(device=device_, dtype=dtype_)
    h = torch.rand(r_, n, generator=g, dtype=dtype_).to(device=device_, dtype=dtype_)
    w = w / (w.sum(dim=0, keepdim=True) + 1e-8)
    h = h / (h.sum(dim=0, keepdim=True) + 1e-8)
    return w, h


def resize_matrix_to_shape(data, src_shape, dst_shape):
    if tuple(src_shape) == tuple(dst_shape):
        return data.astype(np.float32, copy=False)

    h_src, w_src = int(src_shape[0]), int(src_shape[1])
    h_dst, w_dst = int(dst_shape[0]), int(dst_shape[1])
    cols = []
    for j in range(data.shape[1]):
        img = np.clip(data[:, j].reshape(h_src, w_src), 0.0, 1.0)
        pil = Image.fromarray((img * 255.0).astype(np.uint8))
        pil = pil.resize((w_dst, h_dst), Image.BILINEAR)
        cols.append(np.asarray(pil, dtype=np.float32).reshape(-1, 1) / 255.0)
    return np.concatenate(cols, axis=1).astype(np.float32, copy=False)


def classical_source_factorization(data_mn, rank, seed):
    n_samples = int(data_mn.shape[1])
    batch = max(16, min(128, n_samples))
    nmf = MiniBatchNMF(
        n_components=int(rank),
        batch_size=batch,
        random_state=int(seed),
        max_iter=1000,
        beta_loss="frobenius",
        alpha_W=0.0,
        alpha_H=0.0,
        init="random",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h_t = nmf.fit_transform(data_mn.T)
    w = nmf.components_.T.astype(np.float32, copy=False)
    h = h_t.T.astype(np.float32, copy=False)
    return w, h


def eval_snapshot(model, data_tensor, img_shape, rank, seed, init_factors):
    with torch.no_grad():
        Ws, Hs = model(data_tensor, test=True, init_factors=init_factors)
    final_w = Ws[-1].detach().cpu().numpy()
    final_h = Hs[-1].detach().cpu().numpy()
    metrics = eval_reconstruct(
        data_t=data_tensor.detach().cpu().numpy(),
        label=None,
        W_e=final_w,
        H_e=final_h,
        r=rank,
        img_shape=img_shape,
        seed=seed,
    )
    return metrics, Ws, Hs


def run_l2nmf_stage(model, data_np, data_tensor, img_shape, rank, seed, epochs, inner_steps, lr, batch_size, init_factors,
                    stage_name, capture_points=None):
    dataset = RandDataset(data_np, device=device, dtype=dtype)
    sampler = WeightedRandomSampler(
        weights=[1.0] * len(dataset),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(int(seed)),
    )
    loader = DataLoader(dataset=dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    capture_points = set(capture_points or [])

    for ep in range(1, epochs + 1):
        model.train()
        loss_acc = 0.0
        for j, input_bs in enumerate(loader):
            optimizer.zero_grad()
            input_bs = input_bs.T
            _, _, loss_list = model(input_bs)
            loss = sum(loss_list) / model.layers
            loss.backward()
            optimizer.step()
            loss_acc += float(loss.detach().cpu())
            if j >= inner_steps - 1:
                break
        if ep % eval_gap == 0 or ep == epochs or ep in capture_points:
            metrics, _, _ = eval_snapshot(model, data_tensor, img_shape, rank, seed, init_factors)
            print(f"[{stage_name}] epoch {ep:>3d} | loss={loss_acc / max(1, inner_steps):.6f} | PSNR={metrics.iloc[0].get('PSNR', float('nan')):.4f}")


def run_ocpdl_stage(model, data_np, data_tensor, img_shape, rank, seed, epochs, init_factors, stage_name, capture_points=None):
    capture_points = set(capture_points or [])
    for step in range(1, epochs + 1):
        model.partial_fit(data_np.T)
        if step % eval_gap == 0 or step == epochs or step in capture_points:
            W = model.components_.T
            H = model.transform(data_np.T).T
            metrics = eval_reconstruct(
                data_t=data_tensor.detach().cpu().numpy(),
                label=None,
                W_e=W,
                H_e=H,
                r=rank,
                img_shape=img_shape,
                seed=seed,
            )
            print(f"[{stage_name}] step {step:>3d} | PSNR={metrics.iloc[0].get('PSNR', float('nan')):.4f}")


for data_combine in data_combine_list:
    src_name, tgt_name = sbi_data_dict[data_combine]
    sbi = SBI()
    src_np, _, src_shape = sbi.load(mode="random", name=src_name, rgb=rgb, seed=global_seed, n=n_sample)
    tgt_np, _, tgt_shape = sbi.load(mode="random", name=tgt_name, rgb=rgb, seed=global_seed, n=n_sample)
    if tuple(src_shape) != tuple(tgt_shape):
        tgt_np = resize_matrix_to_shape(tgt_np, tgt_shape, src_shape)
        tgt_shape = src_shape

    m, n = src_np.shape
    src_tensor = torch.from_numpy(src_np).to(device=device, dtype=dtype)
    tgt_tensor = torch.from_numpy(tgt_np).to(device=device, dtype=dtype)
    print(f"Data shape: {src_shape}, matrix shape: {src_np.shape}, data combine: {sbi_data_dict[data_combine]}")
    print(f"m: {m}, n: {n}, r: {r}")
    print(f"Model: NAGNMF_L{layer}_H{hidden}_Norm1")
    print(f"b: {b}, layer: {layer}, lr: {source_lr}, epoch: {source_epoch}/{source_inner}")
    print(f"device: {device}, dtype: {dtype}")

    src_init = make_fixed_init(m, n, r, global_seed, device, dtype)
    tgt_init = make_fixed_init(m, n, r, global_seed + 997, device, dtype)
    w_star_np, h_star_np = classical_source_factorization(src_np, r, global_seed)
    w_star = torch.from_numpy(w_star_np).to(device=device, dtype=dtype)
    h_star = torch.from_numpy(h_star_np).to(device=device, dtype=dtype)

    model = NAGNMF(
        m=m,
        r=r,
        l=layer,
        sample_count=n,
        hidden=hidden,
        device=device,
        seed=global_seed,
        dtype=dtype,
        normalize_columns=True,
        learnable_init=False,
    ).to(device)

    # Stage 1
    print("[Stage 1] independent pretraining ...")
    opt = torch.optim.Adam(model.parameters(), lr=indep_lr)
    dataset = RandDataset(src_np, device=device, dtype=dtype)
    sampler = WeightedRandomSampler(
        weights=[1.0] * len(dataset),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(global_seed),
    )
    loader = DataLoader(dataset=dataset, batch_size=b, sampler=sampler, num_workers=0)
    v_norm = torch.norm(src_tensor, p="fro") ** 2 + model.eps
    for ep in range(1, indep_epoch + 1):
        model.train()
        loss_acc = 0.0
        for j, input_bs in enumerate(loader):
            input_bs = input_bs.T
            w_noise = torch.randn(w_star.shape, device=device, dtype=dtype)
            h_noise = torch.randn(h_star.shape, device=device, dtype=dtype)
            w0 = torch.relu(w_star + noise_std * w_noise)
            h0 = torch.relu(h_star + noise_std * h_noise)
            w1 = model.row_step(src_tensor, w0, h_star)
            h1 = model.col_step(src_tensor, w_star, h0)
            loss_w = torch.norm(src_tensor - w1.mm(h_star), p="fro") ** 2 / v_norm
            loss_h = torch.norm(src_tensor - w_star.mm(h1), p="fro") ** 2 / v_norm
            loss = 0.5 * (loss_w + loss_h)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_acc += float(loss.detach().cpu())
            if j >= indep_inner - 1:
                break
        if ep % eval_gap == 0 or ep == indep_epoch:
            metrics, _, _ = eval_snapshot(model, src_tensor, src_shape, r, global_seed, src_init)
            print(f"[independent] epoch {ep:>3d} | loss={loss_acc / max(1, indep_inner):.6f} | PSNR={metrics.iloc[0].get('PSNR', float('nan')):.4f}")

    src_indep_metrics, _, _ = eval_snapshot(model, src_tensor, src_shape, r, global_seed, src_init)
    src_indep_metrics["Method"] = "NAGNMF"
    src_indep_metrics["Phase"] = "Source_Independent"
    src_indep_metrics["Pair"] = data_combine
    src_indep_metrics["Source"] = src_name
    src_indep_metrics["Target"] = tgt_name
    print(src_indep_metrics)

    # Stage 2
    print("[Stage 2] source end-to-end training ...")
    opt = torch.optim.Adam(model.parameters(), lr=source_lr)
    dataset = RandDataset(src_np, device=device, dtype=dtype)
    sampler = WeightedRandomSampler(
        weights=[1.0] * len(dataset),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(global_seed),
    )
    loader = DataLoader(dataset=dataset, batch_size=b, sampler=sampler, num_workers=0)
    layer_w = torch.linspace(0.1, 1.0, model.layers, device=device, dtype=dtype)
    layer_w = layer_w / layer_w.sum()
    for ep in range(1, source_epoch + 1):
        model.train()
        loss_acc = 0.0
        for j, input_bs in enumerate(loader):
            input_bs = input_bs.T
            _, _, objs = model(src_tensor, test=False, init_factors=src_init)
            loss = (layer_w[: len(objs)] * torch.stack(objs)).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_acc += float(loss.detach().cpu())
            if j >= source_inner - 1:
                break
        if ep % eval_gap == 0 or ep == source_epoch:
            metrics, _, _ = eval_snapshot(model, src_tensor, src_shape, r, global_seed, src_init)
            print(f"[e2e] epoch {ep:>3d} | loss={loss_acc / max(1, source_inner):.6f} | PSNR={metrics.iloc[0].get('PSNR', float('nan')):.4f}")

    src_metrics, _, _ = eval_snapshot(model, src_tensor, src_shape, r, global_seed, src_init)
    src_metrics["Method"] = "NAGNMF"
    src_metrics["Phase"] = "Source_E2E"
    src_metrics["Pair"] = data_combine
    src_metrics["Source"] = src_name
    src_metrics["Target"] = tgt_name
    print(src_metrics)

    # Stage 3
    print("[Stage 3] target direct test ...")
    tgt_direct_metrics, _, _ = eval_snapshot(model, tgt_tensor, tgt_shape, r, global_seed, tgt_init)
    tgt_direct_metrics["Method"] = "NAGNMF"
    tgt_direct_metrics["Phase"] = "Target_Direct"
    tgt_direct_metrics["Pair"] = data_combine
    tgt_direct_metrics["Source"] = src_name
    tgt_direct_metrics["Target"] = tgt_name
    print(tgt_direct_metrics)

    # Stage 4
    print("[Stage 4] target fine-tuning ...")
    opt = torch.optim.Adam(model.parameters(), lr=target_lr)
    dataset = RandDataset(tgt_np, device=device, dtype=dtype)
    sampler = WeightedRandomSampler(
        weights=[1.0] * len(dataset),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(global_seed),
    )
    loader = DataLoader(dataset=dataset, batch_size=b, sampler=sampler, num_workers=0)
    ft_trace_rows = []
    ft_trace_rows.append({"epoch": 0, **tgt_direct_metrics.iloc[0].to_dict()})
    for ep in range(1, target_epoch + 1):
        model.train()
        loss_acc = 0.0
        for j, input_bs in enumerate(loader):
            input_bs = input_bs.T
            _, _, objs = model(tgt_tensor, test=False, init_factors=tgt_init)
            loss = (layer_w[: len(objs)] * torch.stack(objs)).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_acc += float(loss.detach().cpu())
            if j >= target_inner - 1:
                break
        if ep in trace_points or ep == target_epoch:
            metrics, _, _ = eval_snapshot(model, tgt_tensor, tgt_shape, r, global_seed, tgt_init)
            ft_trace_rows.append({"epoch": ep, **metrics.iloc[0].to_dict()})
            print(f"[target-ft] epoch={ep:>3d} | PSNR={metrics.iloc[0].get('PSNR', float('nan')):.4f}")

    tgt_adapt_metrics, _, _ = eval_snapshot(model, tgt_tensor, tgt_shape, r, global_seed, tgt_init)
    tgt_adapt_metrics["Method"] = "NAGNMF"
    tgt_adapt_metrics["Phase"] = "Target_Adaptive"
    tgt_adapt_metrics["Pair"] = data_combine
    tgt_adapt_metrics["Source"] = src_name
    tgt_adapt_metrics["Target"] = tgt_name
    print(tgt_adapt_metrics)

    summary = pd.concat(
        [src_indep_metrics, src_metrics, tgt_direct_metrics, tgt_adapt_metrics],
        ignore_index=True,
    )
    print("\n[NAGNMF] summary")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    ft_trace_df = pd.DataFrame(ft_trace_rows)
    if len(ft_trace_df) > 0:
        print("\n[NAGNMF] fine-tune trace")
        print(ft_trace_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
