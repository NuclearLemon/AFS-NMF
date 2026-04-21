import os
import pickle
import numpy as np
import scipy
import scipy.io as scio
import torch
from sklearn.model_selection import KFold
import gzip
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = str(PROJECT_ROOT / "data")
RES_SAVE = str(PROJECT_ROOT / "res")
D_DIGITS, D_USPS, D_OLI = 'Digits', 'USPS', 'Olivetti'
dataset_list = [
    D_DIGITS,
    D_USPS,
    D_OLI,
]

"""
number of classes for different datasets.
"""
dataset_class_dict = {
    D_DIGITS: 10,
    D_USPS: 10,
    D_OLI: 40,
}


def get_dataset_name_list():
    return dataset_class_dict.keys()


def get_mat(path, feature='feature', label='label'):
    """read mat dataset"""
    data = scio.loadmat(path)
    if label is None:
        return data[feature]
    else:
        images, labels = data[feature], data[label]
        labels = labels.reshape(-1)
        return images, labels


def get_data(dir, name=D_DIGITS):
    """return dataset (n * m)"""
    path = os.path.join(dir, name + '.mat')
    data, label = get_mat(path=path)
    return data, label


def get_dataset_info(data_dir=DATA_PATH, name=None):
    """get dataset info"""
    data, label = get_data(data_dir, name=name)
    n_components = dataset_class_dict.get(name)
    if n_components is None:
        raise ValueError(f"Dataset {name} not found")
    return data, label, n_components


def get_gz_data(path):
    with gzip.open(path, 'rb') as f:
        data, label = pickle.load(f)
    return data, label


def get_split_data_random(data, label, split=10, seed=1):
    # data (n, m)
    n_samples = len(data)
    if split <= 1:
        raise ValueError(f"Number of splits must be > 1, got {split}")
    if split > n_samples:
        raise ValueError(f"Number of splits ({split}) cannot exceed number of samples ({n_samples})")
    if not isinstance(data, np.ndarray):
        data = np.array(data)
    if not isinstance(label, np.ndarray):
        label = np.array(label)
    kf = KFold(n_splits=split, shuffle=True, random_state=seed)
    data_slices = []
    for _, test_index in kf.split(data):
        data_slices.append((data[test_index], label[test_index]))
    return data_slices


def get_processed_celeba(root=DATA_PATH, split='train', max_samples=None, img_size=64):
    cache_dir = os.path.join(root, 'processed_cache')
    os.makedirs(cache_dir, exist_ok=True)
    sample_str = 'all' if max_samples is None else str(max_samples)
    file_name = f"celeba_{split}_{img_size}_{sample_str}.mat"
    file_path = os.path.join(cache_dir, file_name)
    if os.path.exists(file_path):
        print(f"Found cached data: {file_path}")
        print("Loading...")
        try:
            mat_data = scipy.io.loadmat(file_path)
            V_matrix = mat_data['V']
            labels_all = torch.from_numpy(mat_data['labels'])
            attr_names = [str(name).strip() for name in mat_data['attr_names']]
            print(f"Loaded shape: {V_matrix.shape}")
            return V_matrix, labels_all, attr_names
        except Exception as e:
            print(f"Error loading cache: {e}. Re-processing data...")
    print(f"Cache not found or invalid. Processing raw CelebA data from {root}...")

    nmf_transform = transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])
    try:
        dataset = datasets.CelebA(root=root, split=split, target_type='attr',
                                  transform=nmf_transform, download=False)
    except RuntimeError as e:
        print("Download failed")
        raise e

    attr_names = dataset.attr_names[:-1]
    loader = DataLoader(dataset, batch_size=1000, shuffle=False, num_workers=4)
    data_list = []
    label_list = []
    count = 0

    for imgs, targets in tqdm(loader):
        batch_vectors = imgs.view(imgs.size(0), -1)
        data_list.append(batch_vectors)
        label_list.append(targets)
        count += imgs.size(0)
        if max_samples is not None and count >= max_samples:
            break
    V_all = torch.cat(data_list, dim=0)
    if max_samples is not None:
        V_all = V_all[:max_samples]
    labels_all = torch.cat(label_list, dim=0)
    if max_samples is not None:
        labels_all = labels_all[:max_samples]
    V_matrix = V_all.T.numpy()
    labels_numpy = labels_all.numpy()

    print(f"Processed Data shape: {V_matrix.shape}")
    print(f"Saving to cache: {file_path} (This may take a moment)...")
    try:
        scipy.io.savemat(file_path, {
            'V': V_matrix,
            'labels': labels_numpy,
            'attr_names': attr_names
        }, do_compression=True)
        print("Save complete.")
    except Exception as e:
        print(f"Warning: Failed to save cache: {e}")
    return V_matrix, labels_all, attr_names
