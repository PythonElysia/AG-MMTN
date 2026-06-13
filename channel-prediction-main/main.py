import os
import numpy as np
import pickle
import joblib
import torch
import torch.optim as optim
import argparse
import time
from torch.utils.data import DataLoader, random_split

from data_prepare_nor import CustomDataset, LoadAndCreate_data, collate_fn
from networkmodel import ChannelPredictionModel
from train import train_model


def run_experiment(version, args, device):
    """运行单个版本实验"""
    print(f"\n{'='*60}")
    print(f"运行版本: {version}")
    print(f"{'='*60}")

    batch_size = args.batch_size
    dropout_rate = args.dropout
    epochs = args.epochs
    lr = args.lr
    lookback = args.lookback
    predict_steps = args.predict_steps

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
    ChannelData_path = 'data/results.mat'

    # 加载数据集
    if os.path.exists(DataSet_path):
        print(f"加载已有数据集: {DataSet_path}")
        with open(DataSet_path, 'rb') as f:
            datasets = pickle.load(f)
        train_features = datasets['train_features_std']
        train_targets = datasets['train_targets_std']
        test_features = datasets.get('test_features_std', [])
        test_targets_ori = np.array(datasets.get('test_targets_ori', []))
    else:
        print(f"创建数据集: {exp_mode}")
        (train_features_std, train_targets_std, test_features_std,
         train_features, train_targets, test_features, test_targets) = LoadAndCreate_data(
            ChannelData_path, lookback, predict_steps, exp_mode)
        train_features = train_features_std
        train_targets = train_targets_std
        test_features = test_features_std
        test_targets_ori = np.array(test_targets)

    if len(test_features) == 0:
        print(f"错误: {version} 无测试数据")
        return None

    # 加载标签缩放器
    scaler_path = os.path.join(data_dir, f'label_scalers_{predict_steps}steps.pkl')
    if os.path.exists(scaler_path):
        scalers = joblib.load(scaler_path)
        print(f"加载标签缩放器: {scaler_path}")
    else:
        scalers = None

    # 数据加载器
    train_dataset = CustomDataset(train_features, train_targets)
    train_size = int(0.9 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset_split, val_dataset_split = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset_split, batch_size, collate_fn=collate_fn, shuffle=True)
    val_loader = DataLoader(val_dataset_split, batch_size, collate_fn=collate_fn, shuffle=False)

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
    else:  # v4_proposed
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

    print(f"模型: {version}, 输入通道={input_channels}, 突变门控={use_mutation_gate}, MoE={use_moe}")

    model_path = f'./save_net/channel_model_{version}/model_epoch_{epochs}_{predict_steps}steps.pth'
    if os.path.exists(model_path):
        print(f"加载已有模型: {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"模型不存在，开始训练...")
        optimizer = optim.Adam(model.parameters(), lr, weight_decay=1e-5)
        model = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            version=version,
            optimizer=optimizer,
            epochs=epochs,
            device=device,
            predict_steps=predict_steps,
            root_prefix='.',
            lambda_ccsi=args.lambda_ccsi,
            lambda_shape=args.lambda_shape
        )

    # 测试评估
    model.eval()

    test_dataset = CustomDataset(test_features, test_targets_ori)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False)

    total_error_power = 0.0
    total_signal_power = 0.0

    with torch.no_grad():
        for sequences, targets in test_loader:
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

            error = outputs_original - targets
            error_power = torch.sum(error ** 2).item()
            signal_power = torch.sum(targets ** 2).item()

            total_error_power += error_power
            total_signal_power += signal_power

    nmse = total_error_power / (total_signal_power + 1e-12)
    nmse_db = 10 * np.log10(nmse)

    print(f"\n{version} 实验结果:")
    print(f"  NMSE(dB): {nmse_db:.2f} dB")

    return {'version': version, 'NMSE(dB)': nmse_db}


def print_comparison_table(results):
    print("\n" + "=" * 60)
    print("四版本递进对比实验结果")
    print("=" * 60)
    print(f"{'版本':<15} {'NMSE(dB)':<12}")
    print("-" * 60)

    version_names = {
        'v1_baseline': 'V1: Baseline',
        'v2_mutation': 'V2: +突变门控',
        'v3_moe': 'V3: +双专家MoE',
        'v4_proposed': 'V4: 完整方案'
    }

    for item in results:
        name = version_names.get(item['version'], item['version'])
        print(f"{name:<15} {item['NMSE(dB)']:<12.2f}")

    print("=" * 60)

    baseline = None
    for item in results:
        if item['version'] == 'v1_baseline':
            baseline = item['NMSE(dB)']
            break

    if baseline is not None:
        print("\n相对于基线 (V1) 的提升:")
        print("-" * 50)
        for item in results:
            if item['version'] != 'v1_baseline':
                improvement = baseline - item['NMSE(dB)']
                name = version_names.get(item['version'], item['version'])
                print(f"  {name}: NMSE降低 {improvement:.2f} dB")


def main(args):
    start_time = time.time()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"预测步数: {args.predict_steps}")
    print(f"训练轮数: {args.epochs}")

    if args.version:
        versions = [args.version]
    else:
        versions = ['v1_baseline', 'v2_mutation', 'v3_moe', 'v4_proposed']
        print("\n将运行4个递进版本:")
        print("  V1: Baseline       - 单特征+标准CNN")
        print("  V2: +突变门控      - 双特征+突变门控")
        print("  V3: +双专家MoE     - 双特征+双专家MoE")
        print("  V4: 完整方案       - 双特征+突变门控+双专家MoE")

    results = []
    for version in versions:
        try:
            result = run_experiment(version, args, device)
            if result:
                results.append(result)
        except Exception as e:
            print(f"版本 {version} 失败: {str(e)}")
            import traceback
            traceback.print_exc()

    if len(results) > 1:
        print_comparison_table(results)

    if results:
        os.makedirs('channel-prediction-main', exist_ok=True)
        result_file = f'channel-prediction-main/experiment_results_{args.predict_steps}steps.pkl'
        with open(result_file, 'wb') as f:
            pickle.dump(results, f)
        print(f"\n实验结果已保存到: {result_file}")

    end_time = time.time()
    print(f"\n总运行时间: {(end_time - start_time) / 60:.1f} 分钟")


if __name__ == '__main__':
    parser = argparse.ArgumentParser("四版本递进实验：突变门控+双专家MoE")

    parser.add_argument("--version", type=str, default=None,
                        choices=["v1_baseline", "v2_mutation", "v3_moe", "v4_proposed"],
                        help="单独运行某个版本")
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=2)
    parser.add_argument("--lookback", type=int, default=25)
    parser.add_argument("--predict_steps", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lambda_ccsi", type=float, default=0.3,
                        help="CWSP Loss: CCSI 加权项系数（公式3）")
    parser.add_argument("--lambda_shape", type=float, default=0.1,
                        help="CWSP Loss: 一阶保形项系数（公式3）")

    args = parser.parse_args()
    main(args)