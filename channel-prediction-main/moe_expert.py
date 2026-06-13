"""
moe_expert.py — 双专家 MoE 模块（功率专家 + 角度专家）

公式2: CBG (Correntropy-Biased Gating)
  偶次熵偏置门控 — 首次将 Correntropy 用于 MoE 门控偏置
  根据各专家特征内部稳定性动态调整路由权重
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PowerExpert(nn.Module):
    """功率专家：大卷积核，捕捉慢变特性"""

    def __init__(self, input_dim=1, output_dim=64):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, output_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv_net(x)


class AngleExpert(nn.Module):
    """角度专家：小卷积核，捕捉快变特性"""

    def __init__(self, input_dim=1, output_dim=64):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, output_dim, kernel_size=1),
            nn.BatchNorm1d(output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.conv_net(x)


class GatedMoEFusion(nn.Module):
    """
    CBG — 偶次熵偏置门控（公式2）

    核心创新：
      1. 计算每个专家输出特征的内部 Correntropy 稳定性 S_i
      2. 稳定性差异产生偏置 b_i = γ · (S_i - S_j) / (S_i + S_j)
      3. 偏置注入门控 logits：越稳定的专家获得正向偏置
      4. "稳定性驱动"策略：当前谁稳定就多信谁

    与标准 Softmax 门控的本质区别：
      - 标准门控：g = softmax(W·s)，路由完全由学习到的参数决定
      - CBG：g = softmax(W·s + b_stability)，路由受专家即时稳定性调制
    """

    def __init__(self, expert_dim=64, context_dim=32):
        super().__init__()
        self.expert_dim = expert_dim

        # === 公式2: CBG 可学习参数 ===
        # 核带宽 σ_g — 控制专家稳定性得分的敏感度
        self.sigma_g = nn.Parameter(torch.tensor(1.0))

        # 偏置强度 γ — 控制稳定性偏置对门控的影响幅度
        self.gamma = nn.Parameter(torch.tensor(0.5))

        # 门控网络（输出 logits，不含 Softmax——偏置注入后再 Softmax）
        self.gate_fc = nn.Sequential(
            nn.Linear(expert_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2)
        )

    def forward(self, power_features, angle_features):
        """
        Args:
            power_features: (B, D, L)  功率专家输出
            angle_features: (B, D, L)  角度专家输出

        Returns:
            fused:        (B, D, L)  门控融合后的特征
            gate_weights: (B, 2)     门控权重（用于监控）
        """
        B, D, L = power_features.shape
        eps = 1e-8

        # ============================================================
        # 公式2: CBG — 偶次熵偏置门控
        # ============================================================

        # ── 第一步：各专家特征的内部稳定性 ──
        # 计算相邻时间步特征向量的均方差分能量
        # E_i = mean_{t} ||F_i[:,:,t] - F_i[:,:,t-1]||² / D
        dp_feat = power_features[:, :, 1:] - power_features[:, :, :-1]   # (B, D, L-1)
        da_feat = angle_features[:, :, 1:] - angle_features[:, :, :-1]   # (B, D, L-1)

        E_p = (dp_feat ** 2).sum(dim=1).mean(dim=1)                      # (B,)
        E_theta = (da_feat ** 2).sum(dim=1).mean(dim=1)                  # (B,)

        # ── 第二步：专家稳定性得分（偶次熵形式） ──
        # S_i = exp(-E_i / (2σ_g²))，得分越高 → 特征越稳定
        sigma2_g = 2.0 * self.sigma_g ** 2 + eps
        S_p = torch.exp(-E_p / sigma2_g)                                  # (B,), ∈ (0,1]
        S_theta = torch.exp(-E_theta / sigma2_g)                          # (B,), ∈ (0,1]

        # ── 第三步：稳定性偏置 ──
        # b_i = γ · (S_i - S_j) / (S_i + S_j)
        # 对称且互相制衡：b_p + b_θ = 0
        S_sum = S_p + S_theta + eps
        b_p = self.gamma * (S_p - S_theta) / S_sum                        # (B,)
        b_theta = self.gamma * (S_theta - S_p) / S_sum                    # (B,)

        # ── 第四步：偏置注入门控 logits ──
        power_pooled = power_features.mean(dim=2)                         # (B, D)
        angle_pooled = angle_features.mean(dim=2)                         # (B, D)
        gate_input = torch.cat([power_pooled, angle_pooled], dim=1)       # (B, 2D)
        z = self.gate_fc(gate_input)                                      # (B, 2)

        # 稳定性偏置注入
        z[:, 0] = z[:, 0] + b_p
        z[:, 1] = z[:, 1] + b_theta

        # ── 第五步：Softmax 门控 ──
        gate_weights = F.softmax(z, dim=-1)                               # (B, 2)

        # ── 第六步：门控融合 ──
        fused = (
            gate_weights[:, 0:1].unsqueeze(2) * power_features
            + gate_weights[:, 1:2].unsqueeze(2) * angle_features
        )                                                                 # (B, D, L)

        return fused, gate_weights


class PowerAngleMoE(nn.Module):
    """双专家完整模块"""

    def __init__(self, expert_dim=64, context_dim=32):
        super().__init__()
        self.power_expert = PowerExpert(input_dim=1, output_dim=expert_dim)
        self.angle_expert = AngleExpert(input_dim=1, output_dim=expert_dim)
        self.fusion = GatedMoEFusion(expert_dim=expert_dim, context_dim=context_dim)

    def forward(self, power_input, angle_input):
        power_features = self.power_expert(power_input)
        angle_features = self.angle_expert(angle_input)
        fused_features, gate_weights = self.fusion(power_features, angle_features)
        return fused_features, gate_weights
