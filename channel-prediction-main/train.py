import torch
import os
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from mutation_gate import CorrentropyWeightedShapeLoss


class StandardMSELoss(nn.Module):
    """标准MSE损失"""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, target):
        return self.mse(pred, target)


def get_loss_function(version, lambda_ccsi=0.3, lambda_shape=0.1):
    """
    根据版本返回对应的损失函数
    V1/V3: 标准 MSE（无突变门控，无 CCSI 权重）
    V2/V4: CWSP Loss（公式3 — CCSI 加权 + 保形正则）
    """
    if version in ["v2_mutation", "v4_proposed"]:
        return CorrentropyWeightedShapeLoss(
            lambda_ccsi=lambda_ccsi, lambda_shape=lambda_shape
        ), True
    else:
        return StandardMSELoss(), False


def savemodel(model, epoch, version, predict_steps, root_prefix):
    """保存模型"""
    filename = f'model_epoch_{epoch}_{predict_steps}steps.pth'
    base_dir = os.path.join(root_prefix, 'save_net', f'channel_model_{version}')
    os.makedirs(base_dir, exist_ok=True)
    directory = os.path.join(base_dir, filename)
    torch.save(model.state_dict(), directory)
    print(f'Model saved to {directory}')


def plot_loss_curve(train_losses, val_losses, epochs, version, predict_steps, root_prefix):
    """绘制损失曲线"""
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(range(1, epochs + 1), val_losses, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(f'{version} Loss Curve ({predict_steps} Steps Prediction)', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(root_prefix, f'loss_curve_{version}_{predict_steps}steps.png')
    plt.savefig(save_path, dpi=300)
    print(f'Loss curve saved to {save_path}')
    plt.close()


def train_model(model, train_loader, val_loader, version, optimizer, epochs,
                device, predict_steps, root_prefix, lambda_ccsi=0.3, lambda_shape=0.1):
    """统一的训练函数"""
    criterion, use_mutation_weight = get_loss_function(version, lambda_ccsi, lambda_shape)
    train_losses = []
    val_losses = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        if epoch % 25 == 0:
            savemodel(model, epoch, version, predict_steps, root_prefix)

        for i, (sequences, targets) in enumerate(train_loader):
            sequences = sequences.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(sequences)
            if isinstance(outputs, tuple):
                pred, mutation_weights, _ = outputs
                if mutation_weights is not None and use_mutation_weight:
                    loss = criterion(pred, targets, mutation_weights)
                else:
                    loss = criterion(pred, targets)
            else:
                loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if (i + 1) % 100 == 0:
                print(f'Epoch {epoch}/{epochs}, Batch {i + 1}/{len(train_loader)}, Loss: {loss.item():.8f}')

        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        print(f'Epoch [{epoch}/{epochs}], Avg Train Loss: {avg_train_loss:.8f}')

        # 验证
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(device)
                targets = targets.to(device)
                outputs = model(sequences)
                if isinstance(outputs, tuple):
                    pred = outputs[0]
                    val_loss = criterion(pred, targets)
                else:
                    val_loss = criterion(outputs, targets)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        print(f'Epoch [{epoch}/{epochs}], Avg Val Loss: {avg_val_loss:.8f}')

    savemodel(model, epochs, version, predict_steps, root_prefix)
    plot_loss_curve(train_losses, val_losses, epochs, version, predict_steps, root_prefix)

    return model