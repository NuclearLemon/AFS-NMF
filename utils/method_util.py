import random
import numpy as np
import torch
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def aggregate_df_results(df_list):
    if not df_list:
        return pd.DataFrame()
    combined_df = pd.concat(df_list)
    stats = combined_df.groupby(level=0).agg(['mean', 'std'])
    final_df = pd.DataFrame(index=stats.index)
    ret_metrics = stats.columns.levels[0]

    for metric in ret_metrics:
        m = stats[(metric, 'mean')]
        s = stats[(metric, 'std')]
        final_df[metric] = (m.map(f'{{:.6f}}'.format) + " ± " + s.map(f'{{:.6f}}'.format))

    return final_df


def ret_cluster_res(data, label, r, seed=42, n_repeat=50, ret_res=False):
    random.seed(seed)
    random_integers = random.sample(range(1, 1000), n_repeat)
    avg_nmi = 0.0
    max_nmi = 0
    max_label = None
    max_kmeans = None
    for i in range(n_repeat):
        km = KMeans(n_clusters=r, init='k-means++', n_init=1, random_state=random_integers[i])
        km.fit(data)
        labels_predict = km.labels_
        nmi_i = get_cluster_metrics(label, labels_predict)
        if nmi_i > max_nmi:
            max_label = list(labels_predict)
            max_kmeans = km
            max_nmi = nmi_i
        avg_nmi += nmi_i
    avg_nmi /= n_repeat
    if ret_res:
        return avg_nmi, max_nmi, max_label, max_kmeans
    return avg_nmi


def ret_classify_res(data, label, seed=42, repeat=10):
    all_metrics = []
    for i in range(repeat):
        current_seed = seed + i
        data_train, data_test, label_train, label_test = \
            train_test_split(data, label, test_size=0.3, random_state=current_seed, stratify=label)
        scaler = StandardScaler()
        data_train = scaler.fit_transform(data_train)  # 拟合并转换训练数据
        data_test = scaler.transform(data_test)
        classifier = LogisticRegression(max_iter=100)
        classifier.fit(data_train, label_train)
        labels_predict = classifier.predict(data_test)
        metric_i = get_classify_metrics(label_test, labels_predict)
        all_metrics.append(metric_i)
    if isinstance(all_metrics[0], dict):
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
    elif isinstance(all_metrics[0], (list, tuple, np.ndarray)):
        avg_metrics = np.mean(all_metrics, axis=0)
    else:
        avg_metrics = np.mean(all_metrics)
    return avg_metrics


def get_classify_metrics(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def get_cluster_metrics(y_true, y_pred):
    """return cluster metrics"""
    return metrics.normalized_mutual_info_score(y_true, y_pred)
