import random
from time import time
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from utils.data_loader import RandDataset
from torch.utils.data import WeightedRandomSampler
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from utils.method_util import ret_classify_res, ret_cluster_res


def train(model, data_dict, param, print_info=True, cuda=False, eval_gap=20):
    batch_size, layers, lr = param.batch, param.layer, param.lr
    rho, epoch, global_seed, dtype = param.rho, param.epoch, param.seed, param.dtype
    epoch_inner = param.epoch_inner
    device = torch.device("cuda") if cuda and torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    data, label, r = data_dict['data'], data_dict['label'], data_dict['r']
    n, m = data.shape

    dataset = RandDataset(data.T, device=device, dtype=dtype)
    sampler = WeightedRandomSampler(
        weights=[1.0] * len(dataset),
        num_samples=len(dataset),
        replacement=True,
        generator=torch.Generator().manual_seed(global_seed)
    )
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    random_indices = list(range(n))
    random.shuffle(random_indices)
    data = np.array([data[i] for i in random_indices])
    if label is not None:
        label = [label[i] for i in random_indices]
    data_tensor = torch.from_numpy(data).to(device=device, dtype=dtype)
    if print_info:
        print(f'm: {m}, n: {n}, r: {r}, \nModel: {model.name()}\n'
              f'b: {batch_size}, layer: {layers}, lr: {lr}, epoch: {epoch}/{epoch_inner}, \n'
              f'device: {device}, dtype: {dtype}')

    train_time_cost = 0
    optimizer = optim.Adam(model.parameters(), lr=lr)
    for e in range(epoch):
        start = time()
        model.train()
        for j, input_bs in enumerate(train_loader):
            optimizer.zero_grad()
            input_bs = input_bs.T
            W, H, loss_list = model(input_bs)
            total_loss = sum(loss_list) / layers
            total_loss.backward()
            optimizer.step()
            if j >= (epoch_inner - 1):
                break
        train_time_cost += time() - start
        if (e + 1) % eval_gap != 0 and (e + 1) != epoch:
            continue
        model.eval()
        df_res = eval_model(model, data_tensor.T, label, r, seed=global_seed, img_shape=data_dict['shape'])
        if print_info:
            res_dict = df_res.iloc[0].to_dict()
            obj_val = res_dict.pop("Objective", 0.0)
            metrics_str = ", ".join([f"{k}: {v:.3f}" for k, v in res_dict.items()])
            print(f"Epoch {e + 1}, {metrics_str}, Obj: {obj_val:.4f}")
    print(f"Training time cost: {train_time_cost:.4f}")


def compute_nmf_obj(V, W, H):
    V_approx = np.dot(W, H)
    rec_error_sq = np.sum(np.square(V - V_approx))
    v_norm_sq = np.sum(np.square(V))
    return rec_error_sq / (v_norm_sq + 1e-12)


def compute_nmf_obj_tensor(V, W, H):
    V_approx = torch.matmul(W, H)
    rec_error_sq = torch.sum(torch.square(V - V_approx))
    v_norm_sq = torch.sum(torch.square(V))
    return rec_error_sq / (v_norm_sq + 1e-12)


def eval_reconstruct(data_t, label, W_e, H_e, r, img_shape, seed):
    res = {"Objective": compute_nmf_obj(data_t, W_e, H_e)}
    if label is None:
        data_e = np.clip(W_e @ H_e, 0.0, 1.0)
        mse = np.mean((data_t - data_e) ** 2)
        res.update({"MSE": mse, "RMSE": np.sqrt(mse)})
        if img_shape:
            gt_imgs = data_t.T.reshape(-1, *img_shape)
            pred_imgs = data_e.T.reshape(-1, *img_shape)
            res["PSNR"] = np.mean([psnr(g, p, data_range=1.0) for g, p in zip(gt_imgs, pred_imgs)])
            res["SSIM"] = np.mean([ssim(g, p, data_range=1.0) for g, p in zip(gt_imgs, pred_imgs)])
    else:
        res["ACC"] = ret_classify_res(H_e.T, label)
        res["NMI"] = ret_cluster_res(H_e.T, label, r, seed)
    return pd.DataFrame([res])


def eval_model(model, data_input, label=None, r=None, seed=1, img_shape=None, ret_time=False, ret_layer=False):
    start = time()
    Ws, Hs = model(data_input, test=True)
    test_time = time() - start

    W_final, H_final = Ws[-1].detach().cpu().numpy(), Hs[-1].detach().cpu().numpy()
    V_true = data_input.detach().cpu().numpy()
    final_metrics = eval_reconstruct(
        data_t=V_true, label=label, W_e=W_final, H_e=H_final, r=r, img_shape=img_shape, seed=seed
    )

    if not ret_layer:
        if ret_time:
            return final_metrics, test_time
        else:
            return final_metrics

    layer_losses = []

    with torch.no_grad():
        for W_t, H_t in zip(Ws, Hs):
            # rec = torch.norm(data_input - W_t.mm(H_t), p="fro") ** 2 / (2.0 * data_input.shape[1])
            rec = compute_nmf_obj_tensor(data_input, W_t, H_t)
            layer_losses.append(rec.item())

    if ret_time:
        return final_metrics, test_time, layer_losses
    else:
        return final_metrics, layer_losses
