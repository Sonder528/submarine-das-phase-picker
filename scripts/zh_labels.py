"""Optional Chinese reader labels. No changes to data, axes or processing."""

import os

from matplotlib import font_manager as fm
from matplotlib.text import Text

LABELS = {
    "P/S probabilities": "P、S 波概率",
    "Phase probabilities": "震相概率",
    "Sampling (b)": "时间采样 (b)",
    "Four heads": "4 头注意力",
    "4 heads": "4 个注意力头",
    "E2′ to D2": "E2′ 至 D2",
    "Encoder (4× down)": "编码器（4 倍下采样）",
    "Decoder (4× up)": "解码器（4 倍上采样）",
    "1,024 channels": "1,024 道",
    "Interval rule (c)": "区间选峰 (c)",
    "Centre-anchored temporal sampling (head 1)": "中心锚定时间采样（注意力头 1）",
    "1×1 proj.": "1×1 投影",
    "Interval peak selection": "区间选峰",
    "G = 10 samples": "G = 10 个样点",
    "Centre fixed at t": "中心道固定在 t",
    "Neighbour at t + 7b": "邻道采样于 t + 7b",
    "Zero centre shift": "中心道偏移置零",
    "Phase\nprobability": "震相概率",
    "Keep separate": "两段分开",
    "Time of maximum p": "取概率最大的时刻",
    "Picking interval": "拾取区间",
    "Layer\nnorm": "层归一化",
    "3×3 conv\ntanh": "3×3 卷积\ntanh",
    "Bias b": "偏置 b",
    "Query Q": "查询 Q",
    "Keep centre bias": "保留中心道偏置",
    "Key K": "键 K",
    "Value V": "值 V",
    "Linear interpolation of K and V": "对 K 和 V 线性插值",
    "Weighted sum": "加权求和",
    "Centre V": "中心道的 V",
    "Other heads": "其余注意力头",
    "Concatenate": "拼接各头",
    "Residual connection from E2": "E2 残差连接",
    "Active run": "连续激活段",
    "Threshold\np > τ": "按阈值筛选\np > τ",
    "Count inactive\nsamples g": "统计间隔内的\n未激活样点数 g",
    "Merge runs": "合并两段",
    "Pick B": "保留 B",
    "Pick A and B": "保留 A 和 B",
    "Adapted backbone": "适配主干模型",
    "Temporal sampling": "加入时间采样",
    "Fibre channel": "光纤通道号",
    "P picks": "P 波拾取",
    "Reference": "参考到时",
    "Channel count": "通道数",
    "Time (s)": "时间 (s)",
    "P pick − reference time (ms)": "P 波拾取时刻 − 参考到时 (ms)",
    "S pick − reference time (ms)": "S 波拾取时刻 − 参考到时 (ms)",
    "DAS input": "输入波场",
    "Encoder": "编码器",
    "Decoder": "解码器",
    "Skip connections": "跳跃连接",
    "Temporal sampling (b)": "时间采样 (b)",
    "Probability": "概率",
    "Channel 3805": "第 3805 道",
    "Channel 3933": "第 3933 道",
    "Sampling times in head 1": "注意力头 1 的采样时刻",
    "8.80 s (fixed)": "8.80 s（固定）",
    "S peak selection on channel 3": "第 3 道的 S 波选峰",
    "S probability": "S 波概率",
    "Threshold 0.30": "阈值 0.30",
    "Pick at 21.99 s": "拾取时刻 21.99 s",
    "Two candidate probability peaks in one interval on channel 7294": "第 7294 道同一区间内的两个候选概率峰",
    "P-wave probability": "P 波预测概率",
    "Threshold": "阈值",
    "Local rule only": "仅局部极大值法保留",
    "Both rules": "两种方法均保留",
    "Local peak selection": "局部极大值选峰",
    "13 matched, 6 unmatched": "匹配 13 个，未匹配 6 个",
    "13 matched, 0 unmatched": "匹配 13 个，未匹配 0 个",
    "Matched": "匹配",
    "Unmatched": "未匹配",
    "±100 ms window": "±100 ms 匹配窗",
    "Weak P": "微弱 P 波",
    "Weak S": "微弱 S 波",
    "Lower recall": "召回率下降",
    "No change": "无变化",
    "Higher recall": "召回率提高",
    "12 of 14 improved": "14 次地震中 12 次提高",
    "17 of 34 improved": "34 次地震中 17 次提高",
    "One earthquake": "一次地震",
    "Pooled change (95% CI)": "汇总变化及 95% 置信区间",
    "Change in recall with temporal sampling (percentage points)": "加入时间采样后的召回率变化（百分点）",
    "S reference": "S 波参考到时",
    "KKFLS wavefield": "KKFLS 波场",
    "TERRA wavefield": "TERRA 波场",
    "Sampling offset (s)": "采样时间偏移 (s)",
    "Fixed at 8.80 s": "固定在 8.80 s",
    "Query time (s)": "查询时刻 (s)",
    "Zero offsets": "固定在查询时刻",
    "Learned offsets": "使用学习到的偏移",
    "First weighted component": "加权值向量第一分量",
    "S probability on channel 3": "第 3 道的 S 波概率",
    "Discarded": "舍弃",
    "Selected": "保留",
    "Discarded\n21.86 s": "舍弃\n21.86 s",
    "Selected\n21.99 s": "保留\n21.99 s",
    "10 inactive samples": "间隔 10 个样点",
    "11 inactive samples": "间隔 11 个样点",
    "Sample index": "样点序号",
}
for n in [155, 286]:
    LABELS[f"{n}/600 within ±100 ms"] = f"±100 ms 内匹配 {n}/600"
for n in [120, 95]:
    LABELS[f"Median +{n} ms"] = f"中位数 +{n} ms"
for n, k in [(132, 207), (162, 207), (82, 143), (117, 143)]:
    LABELS[f"{n} of {k} matched"] = f"{n}/{k} 道匹配"


def translate(fig):
    names = {x.name for x in fm.fontManager.ttflist}
    family = next(
        (
            n
            for n in [
                os.environ.get("ZH_FONT"),
                "Arial Unicode MS",
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "Hiragino Sans GB",
            ]
            if n in names
        ),
        None,
    )
    if not family:
        raise RuntimeError("Please specify an installed Simplified Chinese font in ZH_FONT.")
    for x in fig.findobj(Text):
        value = x.get_text()
        if value in LABELS:
            x.set_text(LABELS[value])
            x.set_fontfamily(["DejaVu Sans", family])
    for ax in fig.axes:
        if ax.axison and ax.get_yticklabels() and ax.get_yticklabels()[0].get_text() == "Head 1":
            ax.set_yticks(
                [1, 2, 3, 4],
                labels=[f"头 {i}" for i in range(1, 5)],
                fontfamily=["DejaVu Sans", family],
            )
