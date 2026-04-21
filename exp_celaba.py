import warnings
import torch
import numpy as np
from tqdm import tqdm
from method.AFS_NMF import AFS_NMF
from utils.method_util import set_seed, aggregate_df_results
from utils.model_param import ModelParam
from utils.data_util import get_processed_celeba, get_split_data_random
from utils.train_util import train, eval_model

warnings.filterwarnings('ignore')
global_seed = 1
set_seed(global_seed)
rho = 10
layers = 10
e, e_inner = 30, 5
eval_gap = 5
cuda = False
device = torch.device("cuda") if cuda and torch.cuda.is_available() else torch.device("cpu")
if not cuda:
    torch.set_default_dtype(torch.float64)
dtype = torch.float64 if not cuda else torch.float32
print(f'Using Device: {device}')
data_name = 'CeleBA'
batch_size = 500
lr = 1e-2
r = 100
n_split = 40

param = ModelParam(batch=batch_size, layer=layers, lr=lr, seed=global_seed,
                   rho=rho, epoch=e, dtype=dtype, epoch_inner=e_inner)
data, _, _ = get_processed_celeba(split='train', img_size=64)  # data(m, n)
data_slice = get_split_data_random(data.T, [None] * data.shape[1], split=n_split, seed=global_seed)  # (n, m) * n_split
data_train, _ = data_slice[0]  # (n, m)
print(data_train.shape)
m, n = data.shape
dataset = {
    'data': data_train,  # (n, m)
    'label': None,
    'r': r,
    'shape': (64, 64),
}
model = AFS_NMF(m, r, l=layers, device=device).to(device)
train(model, dataset, param, data_name, cuda=cuda, eval_gap=eval_gap)

print("Testing")
model.eval()
df_list = []
loss_records = []
test_time = 0

for i, (data_test, label_test) in enumerate(tqdm(data_slice)):
    data_test_tensor = torch.from_numpy(data_test).to(device=device, dtype=dtype)
    capture_trajectory = (i == 1)

    if capture_trajectory:
        df_res, test_time_i, layer_losses = eval_model(
            model,
            data_test_tensor.T,
            None,
            r,
            seed=global_seed,
            img_shape=dataset['shape'],
            ret_time=True,
            ret_layer=True
        )

        layer_times = np.linspace(test_time_i / layers, test_time_i, layers)

        for step, (l_val, t_val) in enumerate(zip(layer_losses, layer_times)):
            loss_records.append({
                'Slice_ID': i,
                'Method': model.name(),
                'Iteration': step + 1,
                'Time': t_val,
                'Loss': l_val
            })

    else:
        df_res, test_time_i = eval_model(
            model,
            data_test_tensor.T,
            None,
            r,
            seed=global_seed,
            img_shape=dataset['shape'],
            ret_time=True,
            ret_layer=False
        )

    test_time += test_time_i
    df_list.append(df_res)

df_avg = aggregate_df_results(df_list)
print('*' * 50)
print(df_avg)
