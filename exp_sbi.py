from time import time
import pandas as pd
import torch
from method.AFS_NMF import AFS_NMF
from utils.method_util import set_seed
from utils.model_param import ModelParam
from utils.sbi import SBI, sbi_data_dict, D_CAVIAR1, D_CAVIAR2, D_HIGHWAY1, D_HIGHWAY2
from utils.train_util import train, eval_model

start = time()
cuda = True
if not cuda:
    torch.set_default_dtype(torch.float64)
# dtype = torch.float32
dtype = torch.float64 if not cuda else torch.float32
# dtype = torch.float64
device = torch.device("cuda") if cuda and torch.cuda.is_available() else torch.device("cpu")
layer = 10
global_seed = 1
set_seed(seed=global_seed)
r = 50
batch_size = 200
lr = 1e-2
rho = 10
n_sample = 400
e, e_refine, e_inner = 50, 25, 10
eval_gap = 10
global_seed = 42
set_seed(global_seed)
rgb = False

data_combine_list = [D_HIGHWAY1, D_CAVIAR1, D_HIGHWAY2, D_CAVIAR2]
for data_combine in data_combine_list:
    # data_combine = D_CAVIAR1
    sbi = SBI()
    data1, _, shape = sbi.load(mode="random", name=sbi_data_dict[data_combine][0],
                               rgb=rgb, seed=global_seed, n=n_sample)  # (m, n)
    # data1 = data1.astype(np.float64)
    m, n = data1.shape
    data_tensor1 = torch.from_numpy(data1).to(device=device, dtype=dtype)
    print(f"Data shape: {shape}, matrix shape: {data1.shape}, data combine: {sbi_data_dict[data_combine]}")
    data_dict1 = {
        'data': data1.T,  # (m, n)
        'label': None,
        'r': r,
        'shape': shape,
    }
    param1 = ModelParam(batch=batch_size, layer=layer, lr=lr, seed=global_seed,
                        rho=rho, epoch=e, save=False, epoch_inner=e_inner, dtype=dtype)
    model = AFS_NMF(m, r, l=layer, device=device).to(device)
    train(model, data_dict1, param1, print_info=True, cuda=cuda, eval_gap=eval_gap)
    train_time = time() - start
    df_res1, test_time1 = eval_model(model, data_tensor1, None, r, seed=global_seed, img_shape=shape, ret_time=True)
    df_res1['Time'] = test_time1
    print("-" * 30)
    print(f"Test time cost: {test_time1}")
    print(df_res1)
    model.eval()

    data2, _, shape = sbi.load(mode="random", name=sbi_data_dict[data_combine][1],
                               rgb=rgb, seed=global_seed, n=n_sample)  # (m, n)
    data_tensor2 = torch.from_numpy(data2).to(device=device, dtype=dtype)
    df_res2_direct, test_time_direct = eval_model(model, data_tensor2, None, r,
                                                  seed=global_seed, img_shape=shape, ret_time=True)
    df_res2_direct['Time'] = test_time_direct
    print("-" * 30)
    print(f"Direct test, time cost: {test_time_direct}")
    print(df_res2_direct)
    data_dict2 = {
        'data': data2.T,  # (m, n)
        'label': None,
        'r': r,
        'shape': shape,
    }
    param2 = ModelParam(batch=batch_size, layer=layer, lr=lr, seed=global_seed,
                        rho=rho, epoch=e_refine, save=False, epoch_inner=e_inner, dtype=dtype)
    start = time()
    train(model, data_dict2, param2, print_info=True, cuda=cuda, eval_gap=eval_gap)
    refine_time = time() - start
    model.eval()
    df_res2, test_time2 = eval_model(model, data_tensor2, None, r, seed=global_seed, img_shape=shape, ret_time=True)
    df_res2['Time'] = test_time2
    print("-" * 30)
    print(f"Refined, test time cost: {test_time2}")
    print(df_res2)

    df_res1['Phase'] = 'Scene1_Train'
    df_res2_direct['Phase'] = 'Scene2_DirectTest'
    df_res2['Phase'] = 'Scene2_AdaptiveTest'
    df_final = pd.concat([df_res1, df_res2_direct, df_res2], ignore_index=True)
    print(df_final)
