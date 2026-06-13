import os
import scipy.io
import numpy as np
import pickle
import joblib
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
import torch
import torch.nn.functional as F


class CustomDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        feature = self.data[idx]
        target = self.labels[idx]
        feature = torch.tensor(feature, dtype=torch.float32)
        target = torch.tensor(target, dtype=torch.float32)
        return feature, target


def LoadAndCreate_data(channel_file, lookback=25, predict_steps=1, exp_mode="full"):
    """
    加载数据
    exp_mode='baseline' → 只用功率（1通道）
    exp_mode='full' → 使用双特征（功率+角度）
    """
    if not os.path.exists(channel_file):
        raise FileNotFoundError(f"文件 {channel_file} 不存在！")

    channel_data = scipy.io.loadmat(channel_file)
    print("Loaded .mat file keys:", channel_data.keys())

    if 'results' not in channel_data:
        raise KeyError(".mat 文件中缺少 'results' 字段")

    results = channel_data['results']
    print("'results' 数据结构:", results.dtype)

    feature_len = lookback
    total_features = []
    total_targets = []

    for user_idx in range(len(results[0])):
        try:
            user_data = results[0, user_idx]

            # 提取数据
            CSI = user_data['pow'].flatten().astype(np.float32)
            ANGLE = user_data['angle'].flatten().astype(np.float32)
            ANGLE = np.degrees(ANGLE)  # 弧度转角度

            print(f"\n=== 用户 {user_idx} ===")
            print(f"CSI 长度: {len(CSI)} | ANGLE 长度: {len(ANGLE)}")

            # ========== 根据 exp_mode 选择特征 ==========
            if exp_mode == "baseline":
                # V1: 只用功率（单特征）
                data = CSI.reshape(1, -1)
                print(f"使用单特征（功率）")
            else:
                # V2/V3/V4: 使用双特征（功率+角度）
                data = np.vstack([CSI, ANGLE])
                print(f"使用双特征（功率+角度）")

            print(f"特征形状: {data.shape}")

            min_required_len = feature_len + predict_steps
            if data.shape[1] < min_required_len:
                print(f"数据长度不足，跳过")
                continue

            # 生成序列（固定窗口）
            valid_features = []
            valid_targets = []
            max_k = data.shape[1] - min_required_len + 1

            for k in range(max_k):
                seq_feature = data[:, k:k + feature_len]
                seq_target = data[0, k + feature_len: k + feature_len + predict_steps]

                if (seq_feature.shape[1] != feature_len or
                        len(seq_target) != predict_steps or
                        np.isnan(seq_feature).any() or
                        np.isinf(seq_feature).any() or
                        np.isnan(seq_target).any() or
                        np.isinf(seq_target).any()):
                    continue

                valid_features.append(seq_feature)
                valid_targets.append(seq_target)

            print(f"有效数据量: {len(valid_features)}")
            total_features.extend(valid_features)
            total_targets.extend(valid_targets)

        except Exception as e:
            print(f"用户 {user_idx} 处理失败: {str(e)}")
            continue

    print(f"\n=== 总数据统计 ===")
    print(f"特征数: {len(total_features)} | 目标数: {len(total_targets)}")
    if len(total_features) == 0:
        raise ValueError("总数据量为零！")

    return creat_samples(total_features, total_targets, predict_steps, exp_mode)


def standardize_features(train_samples, test_samples):
    """特征标准化"""
    if len(train_samples) == 0 or len(test_samples) == 0:
        raise ValueError("输入数据为空！")

    num_features = train_samples[0].shape[0]

    means = []
    stds = []

    for f in range(num_features):
        feature_data = np.concatenate([s[f, :] for s in train_samples], axis=0)
        means.append(feature_data.mean())
        stds.append(feature_data.std())

    def standardize(sample):
        standardized = np.empty_like(sample)
        for f in range(num_features):
            standardized[f, :] = (sample[f, :] - means[f]) / (stds[f] + 1e-8)
        return standardized

    return [standardize(s) for s in train_samples], [standardize(s) for s in test_samples]


def standardize_targets(train_targets, predict_steps=1):
    """标签标准化"""
    if len(train_targets) == 0:
        raise ValueError("训练标签为空！")

    train_targets_arr = np.array(train_targets).reshape(-1, predict_steps)
    scalers = []
    targets_scaled = np.empty_like(train_targets_arr)

    for i in range(predict_steps):
        scaler = StandardScaler()
        targets_scaled[:, i] = scaler.fit_transform(train_targets_arr[:, i].reshape(-1, 1)).flatten()
        scalers.append(scaler)

    save_dir = 'channel-prediction-main'
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(scalers, os.path.join(save_dir, f'label_scalers_{predict_steps}steps.pkl'))

    return targets_scaled


def creat_samples(features, targets, predict_steps=1, exp_mode="full"):
    """数据集划分"""
    total_samples = len(features)
    if total_samples == 0:
        raise ValueError("总数据量为零！")

    print(f"\n=== 数据集划分 ===")
    print(f"总样本数: {total_samples}")

    train_ratio = 0.9
    train_size = int(total_samples * train_ratio)
    test_size = total_samples - train_size

    if test_size < 100:
        train_size = max(0, total_samples - 100)
        test_size = min(100, total_samples)
        print(f"数据量较少，调整划分: 训练集={train_size}, 测试集={test_size}")

    print(f"训练集大小: {train_size} ({train_size / total_samples * 100:.1f}%)")
    print(f"测试集大小: {test_size} ({test_size / total_samples * 100:.1f}%)")

    indices = np.arange(total_samples)
    np.random.shuffle(indices)

    train_features = [features[i] for i in indices[:train_size]]
    train_targets = [targets[i] for i in indices[:train_size]]
    test_features = [features[i] for i in indices[train_size:train_size + test_size]]
    test_targets = [targets[i] for i in indices[train_size:train_size + test_size]]

    if len(test_features) < 100:
        borrow_count = min(100 - len(test_features), len(train_features))
        test_features.extend(train_features[:borrow_count])
        test_targets.extend(train_targets[:borrow_count])
        train_features = train_features[borrow_count:]
        train_targets = train_targets[borrow_count:]
        print(f"补充后: 训练集={len(train_features)}, 测试集={len(test_features)}")

    sample_check = train_features[0]
    print(f"\n=== 原始数据范围 ===")
    for f in range(sample_check.shape[0]):
        feature_name = ["CSI", "ANGLE"][f] if f < 2 else f"Feature{f}"
        print(f"{feature_name}: min={sample_check[f, :].min():.2f}, max={sample_check[f, :].max():.2f}")

    train_features_std, test_features_std = standardize_features(train_features, test_features)
    train_targets_std = standardize_targets(train_targets, predict_steps)

    save_dir = 'channel-prediction-main'
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n=== 最终数据集统计 ===")
    print(f"训练特征: {len(train_features_std)} 个样本")
    print(f"测试特征: {len(test_features_std)} 个样本")
    print(f"训练目标: {np.array(train_targets_std).shape}")

    with open(os.path.join(save_dir, f'datasets_std_{predict_steps}steps_{exp_mode}.pkl'), 'wb') as f:
        pickle.dump({
            'train_features_std': train_features_std,
            'train_targets_std': train_targets_std,
            'test_features_std': test_features_std,
            'test_targets_ori': test_targets,
            'predict_steps': predict_steps,
            'lookback': len(train_features[0][0]) if train_features else 25,
            'exp_mode': exp_mode
        }, f)

    with open(os.path.join(save_dir, f'datasets_{predict_steps}steps_{exp_mode}.pkl'), 'wb') as f:
        pickle.dump({
            'train_features': train_features,
            'train_targets': train_targets,
            'test_features': test_features,
            'test_targets': test_targets
        }, f)

    return train_features_std, train_targets_std, test_features_std, train_features, train_targets, test_features, test_targets


def collate_fn(batch):
    """padding函数"""
    data, labels = zip(*batch)
    max_length = max([s.shape[1] for s in data])

    data = [s.clone().detach() if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.float32) for s in data]
    padded_data = [F.pad(s, (0, max_length - s.shape[1])) for s in data]
    padded_data = torch.stack(padded_data)

    labels = torch.tensor(np.array(labels), dtype=torch.float32)
    return padded_data, labels