"""
mutation_gate.py — 快时变信道感知模块

公式1: CCSI (Correntropy Channel Stability Index)
  偶次熵信道稳定性指数 — 首次将 Correntropy 用作信道状态变化检测算子

公式3: CWSP Loss (Correntropy-Weighted Shape-Preserving Loss)
  偶次熵加权保形损失 — CCSI 驱动的自适应加权 + 一阶保形正则项
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MutationGate(nn.Module):
    """
    基于 CCSI（偶次熵信道稳定性指数）的突变增强门控模块

    核心创新（公式1）：
      将功率-角度双通道序列视为联合信号，用 Correntropy 核函数
      exp(-ΔE/(2σ²)) 度量相邻时刻的信道状态稳定性。
      CCSI → 0 表示突变，CCSI → 1 表示稳定。
      替代原有的简单角度差分 clamp 检测。

    可学习参数：
      - sigma: 核带宽，控制检测灵敏度
      - alpha: 自适应归一化缩放因子
    """

    def __init__(self, feature_dim=64, hidden_dim=32, momentum=0.99):
        super().__init__()
        self.feature_dim = feature_dim
        self.momentum = momentum

        # === 公式1: CCSI 可学习参数 ===
        # 核带宽 σ — 控制 Correntropy 对差分能量的敏感度
        self.sigma = nn.Parameter(torch.tensor(1.0))

        # 自适应归一化缩放因子 α
        self.alpha = nn.Parameter(torch.tensor(1.0))

        # === 增益因子生成器（保留） ===
        self.gain_generator = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.ReLU(),
            nn.Linear(32, feature_dim),
            nn.Sigmoid()
        )

        # 运行基线 μ_baseline — 长时滑动平均，用于自适应归一化
        self.register_buffer('mu_baseline', torch.tensor(0.1))

    def forward(self, cnn_features, power_sequence, angle_sequence):
        """
        Args:
            cnn_features:    (B, D, L)  CNN/MoE 提取的特征
            power_sequence:  (B, L)     原始功率序列（双通道之一）
            angle_sequence:  (B, L)     原始角度序列（双通道之一）

        Returns:
            enhanced_features: (B, D, L)  突变增强后的特征
            mutation_prob:     (B,)       每样本不稳定度，供 CWSP 损失使用
        """
        batch_size = cnn_features.shape[0]
        device = cnn_features.device

        # ============================================================
        # 公式1: CCSI — 偶次熵信道稳定性指数
        # ============================================================

        # ── 第一步：联合差分能量 ──
        # ΔE_t = (Δp_t)² + (Δθ_t)²，同时融合功率和角度两个通道
        dp = power_sequence[:, 1:] - power_sequence[:, :-1]          # (B, L-1)
        dtheta = angle_sequence[:, 1:] - angle_sequence[:, :-1]      # (B, L-1)
        delta_E = dp ** 2 + dtheta ** 2                               # (B, L-1)

        # ── 第二步：瞬时偶次熵 ──
        # CCSI_t = exp(-ΔE_t / (2σ²))，核化度量相邻样本的稳定性
        sigma2 = 2.0 * self.sigma ** 2 + 1e-8
        ccsi_t = torch.exp(-delta_E / sigma2)                         # (B, L-1), ∈ (0, 1]

        # ── 第三步：窗口不稳定度 ──
        # μ_instab = 1 - mean(CCSI_t)，聚合整个窗口的不稳定程度
        mu_instab = 1.0 - ccsi_t.mean(dim=1)                          # (B,)

        # ── 第四步：自适应归一化 ──
        # CCSI_norm = tanh(α · (μ_instab - μ_baseline) / μ_baseline)
        # 减去长时基线使指标对环境自适应，tanh 约束到 (-1, 1)
        if self.training:
            with torch.no_grad():
                batch_mean = mu_instab.mean()
                self.mu_baseline = (
                    self.momentum * self.mu_baseline
                    + (1.0 - self.momentum) * batch_mean
                )

        ccsi_norm = torch.tanh(
            self.alpha * (mu_instab - self.mu_baseline)
            / (self.mu_baseline + 1e-8)
        )                                                             # (B,), ∈ (-1, 1)
        # ccsi_norm > 0 → 当前窗口比基线更不稳定（快时变）
        # ccsi_norm < 0 → 当前窗口比基线更稳定（慢时变）

        # ============================================================
        # 特征增强（保留原有增强结构，但用 CCSI 驱动）
        # ============================================================
        feat_pooled = cnn_features.mean(dim=2)                        # (B, D)
        gain = self.gain_generator(feat_pooled)                       # (B, D), ∈ (0,1)

        # 将 ccsi_norm ∈ (-1,1) 映射为不稳定因子 ∈ (0,1)
        instab_factor = (ccsi_norm + 1.0) / 2.0                       # (B,)

        # 增强公式：稳定时≈1，快时变时放大特征
        enhancement = (
            1.0
            + instab_factor.unsqueeze(1) * (gain - 1.0) * 2.0
        )                                                             # (B, D)
        enhanced_features = cnn_features * enhancement.unsqueeze(2)   # (B, D, L)

        # μ_instab 作为损失函数的样本权重
        mutation_prob = mu_instab                                     # (B,)

        return enhanced_features, mutation_prob


class CorrentropyWeightedShapeLoss(nn.Module):
    """
    CWSP Loss（偶次熵加权保形损失）— 公式3

    从三个维度约束预测：
      L_mse   — 逐点精度（标准 MSE）
      L_ccsi  — CCSI 加权：快时变样本自动获得更高惩罚
      L_shape — 一阶保形项：预测序列的相邻差分必须与真值一致

    创新性：
      - CCSI 驱动权重，无需人工标注突变时刻
      - 一阶保形正则项在信道预测领域首次使用
    """

    def __init__(self, lambda_ccsi=0.3, lambda_shape=0.1):
        """
        Args:
            lambda_ccsi:  CCSI 加权项的系数（典型值 0.3）
            lambda_shape: 一阶保形项的系数（典型值 0.1）
        """
        super().__init__()
        self.lambda_ccsi = lambda_ccsi
        self.lambda_shape = lambda_shape
        self.mse = nn.MSELoss()

    def forward(self, pred, target, mutation_weights=None):
        """
        Args:
            pred:             (B, T) 预测值
            target:           (B, T) 真值
            mutation_weights: (B,)   每样本 CCSI 不稳定度 μ_instab

        Returns:
            total_loss: scalar
        """
        # ── L_base: 标准 MSE ──
        l_mse = self.mse(pred, target)

        # ── L_ccsi: CCSI 驱动的自适应加权 ──
        mse_per_sample = ((pred - target) ** 2).mean(dim=1)           # (B,)

        if mutation_weights is not None:
            # 快时变区域（高 μ_instab）自动获得更大惩罚
            l_ccsi = (mutation_weights * mse_per_sample).mean()
        else:
            l_ccsi = mse_per_sample.mean()

        # ── L_shape: 一阶保形项 ──
        # |(ŷ_{t+1} - ŷ_t) - (y_{t+1} - y_t)| — 约束预测的局部趋势与真值一致
        pred_diff = pred[:, 1:] - pred[:, :-1]                        # (B, T-1)
        target_diff = target[:, 1:] - target[:, :-1]                  # (B, T-1)
        l_shape = torch.abs(pred_diff - target_diff).mean()

        # ── 总损失 ──
        total_loss = l_mse + self.lambda_ccsi * l_ccsi + self.lambda_shape * l_shape

        return total_loss
