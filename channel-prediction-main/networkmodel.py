import torch
import torch.nn as nn
import numpy as np

from mutation_gate import MutationGate
from moe_expert import PowerAngleMoE


class TimePositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-np.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):
    def __init__(self, input_dim=64, output_dim=1, lookback=25,
                 d_model=64, n_heads=2, d_ff=256, n_enc_layers=2, n_dec_layers=1, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.output_dim = output_dim

        self.input_proj = nn.Linear(input_dim, d_model)
        self.output_proj = nn.Linear(d_model, 1)
        self.ar_proj = nn.Linear(1, d_model)

        pos_enc = self._generate_positional_encoding(lookback + 100, d_model)
        self.register_buffer('pos_encoding', pos_enc)
        self.pos_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='relu', batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_enc_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='relu', batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_dec_layers)

        self._init_weights()

    def _generate_positional_encoding(self, seq_len, d_model):
        pos = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pos_enc = torch.zeros(1, seq_len, d_model)
        pos_enc[0, :, 0::2] = torch.sin(pos * div_term)
        pos_enc[0, :, 1::2] = torch.cos(pos * div_term)
        return pos_enc

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.dim() == 3 and x.shape[2] != self.d_model:
            x = self.input_proj(x)
        seq_len = x.shape[1]

        if seq_len > self.pos_encoding.shape[1]:
            seq_len = self.pos_encoding.shape[1]
            x = x[:, :seq_len, :]
        x = x + self.pos_encoding[:, :seq_len, :]
        x = self.pos_dropout(x)

        encoder_out = self.encoder(x)
        decoder_input = encoder_out[:, -1:, :]
        multi_step_outputs = []

        for _ in range(self.output_dim):
            current_pos = seq_len + len(multi_step_outputs)
            if current_pos < self.pos_encoding.shape[1]:
                decoder_input = decoder_input + self.pos_encoding[:, current_pos:current_pos + 1, :]
            dec_out = self.decoder(tgt=decoder_input, memory=encoder_out)
            step_out = self.output_proj(dec_out.squeeze(1))
            multi_step_outputs.append(step_out)
            decoder_input = self.ar_proj(step_out.unsqueeze(1))

        return torch.cat(multi_step_outputs, dim=1)


class ChannelPredictionModel(nn.Module):
    """
    信道预测模型 - 支持四个递进版本
    V1: baseline - 单特征(CSI) + 标准CNN
    V2: +突变门控
    V3: +双专家MoE
    V4: 完整方案
    """
    def __init__(self, input_channels=2, output_size=1, lookback=25,
                 d_model=64, n_heads=2, d_ff=256, enc_layers=2, dec_layers=1,
                 dropout=0.1, version="v1_baseline", use_mutation_gate=False, use_moe=False):
        super().__init__()

        self.version = version
        self.input_channels = input_channels
        self.lookback = lookback
        self.expert_dim = 64
        self.use_mutation_gate = use_mutation_gate
        self.use_moe = use_moe

        # ========== 特征提取层 ==========
        if use_moe and input_channels >= 2:
            # V3/V4: 双专家MoE
            self.moe = PowerAngleMoE(expert_dim=self.expert_dim, context_dim=32)
            self.cnn = None
        else:
            # V1/V2: 标准CNN
            self.cnn = nn.Sequential(
                nn.Conv1d(input_channels, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(128, 64, kernel_size=3, padding=1),
                nn.ReLU()
            )
            self.moe = None

        # ========== 突变门控（V2, V4） ==========
        if use_mutation_gate:
            self.mutation_gate = MutationGate(feature_dim=self.expert_dim, hidden_dim=32)
        else:
            self.mutation_gate = None

        # ========== Transformer ==========
        self.transformer = TransformerModel(
            input_dim=self.expert_dim, output_dim=output_size, lookback=lookback,
            d_model=d_model, n_heads=n_heads, d_ff=d_ff,
            n_enc_layers=enc_layers, n_dec_layers=dec_layers, dropout=dropout
        )

    def forward(self, x):
        # 确保输入格式为 (batch, channels, seq_len)
        if x.dim() == 3:
            if x.shape[1] != self.input_channels and x.shape[2] == self.input_channels:
                x = x.transpose(1, 2)

        # 提取双通道原始序列用于 CCSI 突变检测（公式1需要功率+角度）
        if self.mutation_gate is not None and self.input_channels >= 2:
            power_sequence = x[:, 0, :]      # 功率通道
            angle_sequence = x[:, 1, :]      # 角度通道
        else:
            power_sequence = None
            angle_sequence = None

        # ========== 特征提取 ==========
        if self.moe is not None:
            # V3/V4: 双专家MoE
            power_input = x[:, 0:1, :]
            if self.input_channels >= 2:
                angle_input = x[:, 1:2, :]
            else:
                angle_input = power_input
            features, gate_weights = self.moe(power_input, angle_input)
        else:
            # V1/V2: 标准CNN
            features = self.cnn(x)
            gate_weights = None

        # ========== 突变门控增强（CCSI 需要双通道原始序列） ==========
        mutation_weights = None
        if self.mutation_gate is not None and angle_sequence is not None:
            features, mutation_weights = self.mutation_gate(features, power_sequence, angle_sequence)

        # ========== Transformer预测 ==========
        x_trans = features.transpose(1, 2)
        output = self.transformer(x_trans)

        if mutation_weights is not None:
            return output, mutation_weights, gate_weights
        else:
            return output