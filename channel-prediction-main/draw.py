import matplotlib.pyplot as plt
import numpy as np
import pickle

# ========== 1. 设置中文字体 + 全局基础字号 ==========
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
# 全局基础字号兜底
plt.rcParams['font.size'] = 24

# ========== 2. 读取数据 ==========
with open('channel-prediction-main/experiment_results_5steps.pkl', 'rb') as f:
    results = pickle.load(f)

# ========== 3. 提取数据 ==========
version_order = ['v1_baseline', 'v2_mutation', 'v3_moe', 'v4_proposed']
# X轴两行标签，和原图完全一致
version_labels = [
    'V1\nBaseline',
    'V2\n+突变门控',
    'V3\n+双专家MoE',
    'V4\nAG-MMTN'
]
# 分段连线颜色：V1-V2红，V2-V3橙，V3-V4绿
seg_colors = ['#ff2222', '#ffaa00', '#22aa22']
marker_color = '#0000cc'  # 深蓝色圆点

nmse_values = []
for v in version_order:
    for item in results:
        if item['version'] == v:
            nmse_values.append(item['NMSE(dB)'])
            break

baseline = nmse_values[0]
# 每一段提升量（负数代表NMSE更小，性能更好，绝对值是提升dB）
gain_list = [
    nmse_values[1] - nmse_values[0],
    nmse_values[2] - nmse_values[1],
    nmse_values[3] - nmse_values[2]
]

# ========== 4. 绘图 ==========
# 大幅放大画布适配24号超大字号，避免文字挤压重叠
fig, ax = plt.subplots(figsize=(20, 14))

# 1. 分段绘制不同颜色连线+箭头
for seg_idx in range(3):
    x0, x1 = seg_idx, seg_idx + 1
    y0, y1 = nmse_values[seg_idx], nmse_values[seg_idx+1]
    c = seg_colors[seg_idx]
    # 画线段
    ax.plot([x0, x1], [y0, y1], color=c, linewidth=2.5)
    # 画箭头在段中间
    mid_x = (x0 + x1) / 2
    mid_y = (y0 + y1) / 2
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="->", color=c, lw=2.5)
    )
    # 标注提升文字（字号24）
    gain_abs = abs(gain_list[seg_idx])
    ax.text(
        mid_x, mid_y + 0.022,
        f"提升{gain_abs:.2f}dB",
        color=c, fontsize=24, fontweight='bold', ha='center'
    )

# 2. 绘制深蓝色实心标记点，放大圆点匹配24号大字
ax.scatter(range(len(version_labels)), nmse_values, color=marker_color, s=260, zorder=10, label="NMSE")

# 3. 每个点标注NMSE数值（字号24，加大文字偏移防止遮挡）
for i, y in enumerate(nmse_values):
    ax.annotate(
        f"{y:.2f} dB",
        xy=(i, y), xytext=(-28, 22),
        textcoords='offset points', ha='center', fontsize=24, fontweight='bold'
    )

# 坐标轴与标题，全部字号24
ax.set_xlabel('实验版本', fontsize=24)
ax.set_ylabel('NMSE (dB)', fontsize=24)
ax.set_title('四版本递进对比实验结果', fontsize=24, fontweight='bold', pad=24)
ax.set_xticks(range(len(version_labels)))
ax.set_xticklabels(version_labels, fontsize=24)
# Y轴范围
ax.set_ylim(-28.75, -28.5)
# 网格虚线浅色
ax.grid(True, alpha=0.35, linestyle='--')
# 右上角图例字号24
ax.legend(loc="upper right", fontsize=24)

plt.tight_layout()
plt.savefig('nmse_curve_target_bigfont24.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"NMSE: {dict(zip(version_labels, nmse_values))}")
print(f"每段递进提升dB(差值，越小越好): {gain_list}")