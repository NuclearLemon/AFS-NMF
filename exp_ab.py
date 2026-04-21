import time
import warnings

import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from method.AFS_NMF import AFS_NMF
from utils.data_util import D_DIGITS, D_OLI, D_USPS, get_dataset_info
from utils.method_util import set_seed
from utils.model_param import ModelParam
from utils.train_util import eval_model, train


warnings.filterwarnings('ignore')
global_seed = 1
set_seed(global_seed)

rho = 10
layers = 10
num_epoch, num_epoch_inner = 100, 20
lr = 1e-2
cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")
print(f'Using Device: {device}')

data_list = [D_DIGITS, D_USPS, D_OLI]

ablation_configs = [
    (True, False, False),
    (False, True, False),
    (False, False, True),
    (False, True, True),
    (True, False, True),
    (True, True, False),
    (True, True, True),
]

df_ablation_all = []

for data_name in data_list:
    print('\n' + '=' * 60)
    print(f"Dataset: {data_name}")

    data, label, r = get_dataset_info(name=data_name)
    data = MinMaxScaler(feature_range=(0, 1)).fit_transform(data)
    n, m = data.shape
    data_tensor = torch.from_numpy(data).to(device=device, dtype=torch.float32)
    batch_size = max(r * 2, n // 10) if n < 10000 else n // 100

    dataset = {'data': data, 'label': label, 'r': r, 'shape': None}

    for use_init, use_learnable, use_refiner in ablation_configs:
        set_seed(global_seed)
        model = AFS_NMF(
            m=m,
            r=r,
            l=layers,
            rho=rho,
            device=device,
            use_init=use_init,
            use_learnable=use_learnable,
            use_refiner=use_refiner,
        ).to(device)

        current_config_name = model.name()
        print(f"\n>>> Running Config: {current_config_name}")

        trainable_signal = use_init or use_learnable or use_refiner
        if trainable_signal:
            param = ModelParam(
                batch=batch_size,
                layer=layers,
                lr=lr,
                seed=global_seed,
                rho=rho,
                epoch=num_epoch,
                save=False,
                epoch_inner=num_epoch_inner,
            )

            t_start = time.time()
            train(model, dataset, param, data_name, cuda=cuda, eval_gap=20)
            t_cost = time.time() - t_start
        else:
            for p in model.parameters():
                p.requires_grad_(False)
            t_cost = 0.0
            print(">>> No trainable components in this ablation; skip training and evaluate directly.")

        model.eval()
        with torch.no_grad():
            df_res = eval_model(model, data_tensor.T, label, r, seed=global_seed, img_shape=None)
        df_res.insert(0, "Dataset", data_name)
        df_res.insert(1, "Config", current_config_name)
        df_res.insert(2, "Init", use_init)
        df_res.insert(3, "Learnable", use_learnable)
        df_res.insert(4, "Refiner", use_refiner)
        df_res["TrainTime"] = t_cost

        df_ablation_all.append(df_res)

df_final = pd.concat(df_ablation_all, ignore_index=True)
print("\n" + "#" * 60)
print("Final Ablation Study Results")
print("#" * 60)
print(df_final.to_string(index=False))
