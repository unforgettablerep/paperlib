# main 项目的图：M2Patch 改标为 “Ours”

这里是 `main.zip` 里需要改动的文件，目录结构和压缩包里一样，复制到项目根目录即可覆盖：

```bash
cp -r main-ours/output main-ours/scripts <main 项目的目录>/
```

`main.zip` 本身没有改。

| 图 | 改动 | 画图代码 |
|---|---|---|
| `output/efficiency/exp_2_efficiency.png` | 气泡标签、图例 | `output/efficiency/efficiency_plot.ipynb` |
| `output/lookback/exp_4_lookback.png` | 图例 | `output/lookback/lookback.ipynb` |
| `output/robustness/exp_3_robustness.png`、`exp_3_robustness_ETTm1.png` | 标题 | `output/robustness/robustness.ipynb` |
| `output/case_study/figures/case_study_comparison_96.png` | 图例、行名 | `output/case_study/case_study.ipynb` |
| `output/statistics/critical_difference.png` | 纵轴标签 | `scripts/statistics/nonparametric_tests.py` |
| `output/mechanism/figures/m2patch_mechanism_cross_dataset.png` | 纵轴标签（`Full M2Patch` → `Ours (full)`） | `scripts/mechanism/mechanism_config.py` |

- 只改了图上显示的名字。数据、文件名、TSV 里的模型名和代码里的类名仍然是 `M2Patch`，所以读取结果的脚本不受影响。
- 每张图都先用原来的代码重画并和压缩包里的原图比较，逐像素一致，然后才换标签。
- 个例图的预测记录（`record_*/…npy`）不在压缩包里，不能整张重画：图例和行名用同一段代码重新画出来，其余部分是原图的像素。
- 超参数图和单个数据集的机制图里没有模型名，没有改动。
