# -*- coding: utf-8 -*-
"""从 outputs/transfer/*/*/metrics.json 生成直接迁移 vs 适配后训练对比图。"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
base = ROOT / "outputs"
models = [("tfidf", "TF-IDF + LR"), ("embedding", "BGE + LR"), ("transformer", "BERT 微调")]
settings = [("direct", "直接迁移", "#F3B562"), ("adapted", "适配后训练", "#3B6FB6")]
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

data = {}
for key, _ in models:
    for setting, _, _ in settings:
        p = base / "transfer" / setting / key / "metrics.json"
        data[(key, setting)] = json.loads(p.read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5))
x = list(range(len(models)))
width = 0.34
for ax, (mkey, mlabel) in zip(axes, [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]):
    for i, (setting, sname, color) in enumerate(settings):
        vals = [data[(key, setting)][mkey] for key, _ in models]
        offset = -width / 2 if i == 0 else width / 2
        bars = ax.bar([xi + offset for xi in x], vals, width=width, label=sname,
                      color=color, edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in models], fontsize=10.5)
    ax.set_ylim(0.30, 0.96)
    ax.set_ylabel(mlabel, fontsize=11)
    ax.set_title(mlabel, fontsize=12, pad=8)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].legend(loc="upper left", fontsize=9.5, frameon=False)
fig.suptitle("QNLI 测试集：直接迁移与适配后训练（n=5463）", fontsize=13, y=1.01)
fig.tight_layout()
out = base / "figures" / "transfer_direct_vs_adapted.png"
fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="white")
print("saved:", out)
