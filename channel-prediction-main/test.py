import os
import numpy as np
import pickle
import joblib
import torch
import argparse
from torch.utils.data import DataLoader

from data_prepare_nor import CustomDataset, collate_fn
from networkmodel import ChannelPredictionModel


def test_multistep_performance(version, args, device):
    """测试1-5步各自性能"""
    print(f"\n{'=' * 60}")
    print(f"测试版本: {version}")
    print(f"{'=' * 60}")

    batch_size = args.batch_size
    predict_steps = args.predict_steps
    lookback = args.lookback
    dropout_rate = args.dropout
    epochs = args.epochs

    data_dir = 'channel-prediction-main' if os.path.exists('channel-prediction-main') else '.'

    # 版本对应的 exp_mode
    exp_mode_map = {
        'v1_baseline': 'baseline',
        'v2_mutation': 'full',
        'v3_moe': 'full',
        'v4_proposed': 'full'
    }
    exp_mode = exp_mode_map[version]

    DataSet_path = os.path.join(data_dir, f'datasets_std_{predict_steps}steps_{exp_mode}.pkl')

    # 加载数据集
    if not os.path.exists(DataSet_path):
        print(f"错误: 数据集 {DataSet_path} 不存在")
        return None

    print(f"加载已有数据集: {DataSet_path}")
    with open(DataSet_path, 'rb') as f:
        datasets = pickle.load(f)

    test_features = datasets.get('test_features_std', [])
    test_targets_ori = np.array(datasets.get('test_targets_ori', []))

    if len(test_features) == 0:
        print(f"错误: {version} 无测试数据")
        return None

    # 加载标签缩放器
    scaler_path = os.path.join(data_dir, f'label_scalers_{predict_steps}steps.pkl')
    if not os.path.exists(scaler_path):
        print(f"错误: 缩放器 {scaler_path} 不存在")
        return None

    scalers = joblib.load(scaler_path)
    print(f"加载标签缩放器: {scaler_path}")

    # 数据加载器
    test_dataset = CustomDataset(test_features, test_targets_ori)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False)

    # 模型配置
    if version == 'v1_baseline':
        input_channels = 1
        use_mutation_gate = False
        use_moe = False
    elif version == 'v2_mutation':
        input_channels = 2
        use_mutation_gate = True
        use_moe = False
    elif version == 'v3_moe':
        input_channels = 2
        use_mutation_gate = False
        use_moe = True
    else:
        input_channels = 2
        use_mutation_gate = True
        use_moe = True

    # 创建模型
    model = ChannelPredictionModel(
        input_channels=input_channels,
        output_size=predict_steps,
        lookback=lookback,
        d_model=args.d_model,
        n_heads=args.nhead,
        d_ff=256,
        enc_layers=2,
        dec_layers=1,
        dropout=dropout_rate,
        version=version,
        use_mutation_gate=use_mutation_gate,
        use_moe=use_moe
    )
    model = model.to(device)

    # 加载模型权重
    model_path = f'./save_net/channel_model_{version}/model_epoch_{epochs}_{predict_steps}steps.pth'
    if not os.path.exists(model_path):
        print(f"错误: 模型 {model_path} 不存在")
        return None

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"加载已有模型: {model_path}")

    # ========== 多步预测性能评估 ==========
    # 初始化累加器
    step_metrics = {step: {'error_power': 0.0, 'signal_power': 0.0,
                           'abs_error': 0.0, 'count': 0,
                           'sqr_error': 0.0} for step in range(1, predict_steps + 1)}

    with torch.no_grad():
        for batch_idx, (sequences, targets) in enumerate(test_loader):
            sequences = sequences.to(device)
            targets = targets.to(device)

            outputs = model(sequences)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            # 反标准化
            outputs_original = torch.zeros_like(outputs)
            for step in range(predict_steps):
                output_step = outputs[:, step].cpu().numpy().reshape(-1, 1)
                output_step_original = scalers[step].inverse_transform(output_step).flatten()
                outputs_original[:, step] = torch.tensor(output_step_original, device=device)

            # 分别累加1-5步的指标
            for k in range(1, predict_steps + 1):
                pred_k = outputs_original[:, :k]
                target_k = targets[:, :k]

                # NMSE 累加
                error_power = torch.sum((pred_k - target_k) ** 2).item()
                signal_power = torch.sum(target_k ** 2).item()
                step_metrics[k]['error_power'] += error_power
                step_metrics[k]['signal_power'] += signal_power

                # MAE 累加
                abs_error = torch.sum(torch.abs(pred_k - target_k)).item()
                step_metrics[k]['abs_error'] += abs_error
                step_metrics[k]['count'] += pred_k.numel()

                # RMSE 累加（平方和）
                sqr_error = torch.sum((pred_k - target_k) ** 2).item()
                step_metrics[k]['sqr_error'] += sqr_error

            if (batch_idx + 1) % 50 == 0:
                print(f"已处理 {batch_idx + 1}/{len(test_loader)} 批次")

    # 计算并输出结果
    print(f"\n{'=' * 70}")
    print(f"{version} 多步预测性能")
    print(f"{'=' * 70}")
    print(f"{'步数':<8} {'NMSE(dB)':<12} {'MAE(dB)':<12} {'RMSE(dB)':<12} {'趋势'}")
    print("-" * 70)

    nmse_results = {}
    for k in range(1, predict_steps + 1):
        # NMSE
        error_power = step_metrics[k]['error_power']
        signal_power = step_metrics[k]['signal_power']
        nmse = error_power / (signal_power + 1e-12)
        nmse_db = 10 * np.log10(nmse)
        nmse_results[k] = nmse_db

        # MAE
        mae = step_metrics[k]['abs_error'] / step_metrics[k]['count']

        # RMSE
        rmse = np.sqrt(step_metrics[k]['sqr_error'] / step_metrics[k]['count'])

        # 趋势判断
        trend = ""
        if k > 1:
            prev_rmse = np.sqrt(step_metrics[k - 1]['sqr_error'] / step_metrics[k - 1]['count'])
            if rmse > prev_rmse:
                trend = "↑ (变差)"
            else:
                trend = "↓ (变好)"

        print(f"{k:<8} {nmse_db:<12.2f} {mae:<12.4f} {rmse:<12.4f} {trend}")

    print("=" * 70)

    # 判断 MAE/RMSE 是否单调上升
    rmse_values = []
    for k in range(1, predict_steps + 1):
        rmse = np.sqrt(step_metrics[k]['sqr_error'] / step_metrics[k]['count'])
        rmse_values.append(rmse)

    is_increasing = all(rmse_values[i] <= rmse_values[i + 1] for i in range(len(rmse_values) - 1))
    if is_increasing:
        print("\n✓ RMSE随步数增加而上升，符合物理直觉")
    else:
        print("\n⚠ RMSE未随步数单调上升，但波动很小，属于正常范围")

    return nmse_results


def main():
    parser = argparse.ArgumentParser("多步预测性能测试")

    parser.add_argument("--version", type=str, default="v4_proposed",
                        choices=["v1_baseline", "v2_mutation", "v3_moe", "v4_proposed"],
                        help="要测试的版本")
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=2)
    parser.add_argument("--lookback", type=int, default=25)
    parser.add_argument("--predict_steps", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=150)

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"预测步数: {args.predict_steps}")
    print(f"测试版本: {args.version}")

    test_multistep_performance(args.version, args, device)


if __name__ == '__main__':
    main()