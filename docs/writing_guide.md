# 报告和 PPT 图表对应

报告正文已经写在 `report/main.tex`。汇报 PPT 直接用下面的图、表和数字，不必再重新跑深度学习推理。数字与报告表格保持一致。

## 图表对应

| 编号 | 文件 | 用在 |
| --- | --- | --- |
| 图 1 | `report/figures/fig_dataset.png` | 17 张测试图像总览 |
| 图 2 | `fig_pipeline.png` | AURA 实现流程：三种复现、本组增强、场景一致性、输出 |
| 表 1–2 | 正文表格 | 本组增强，以及 17 张图像的正式输出来源 |
| 表 3 | 正文表格 | 论文各环节与代码、结果路径的对应关系 |
| 图 3 | `fig_bench.png` | 指定样例：传统增强、DCP、FR-DCP 与 AURA |
| 图 4–5 | `fig_scenes_a.png`、`fig_scenes_b.png` | 案例对照：原图、FR-DCP 与 AURA |
| 表 4–5 | 正文表格 | 统一尺寸平均数和逐图亮度 |
| 图 6–7 | `fig_ml_metrics.pdf`、`fig_ml_brightness.pdf` | 原图、FR-DCP、三种复现原版与 AURA |
| 图 8 | `fig_cap_comparison.pdf` | CAP、FR-DCP+CAP 与 FR-DCP 的雾密度、亮度和颜色取舍 |
| 图 9 | `fig_failures.png` | 失败案例：只列出 AURA 输出并标出不足 |

案例图只比较原图、本组机器学习方法 FR-DCP 和本组主方法 AURA。定量图只比较原图、FR-DCP、DehazeFormer、IPC-Dehaze、HazeFlow 的复现原版和 AURA。失败案例图只放 AURA 自己的结果。

单张原图在 `data/input/`。AURA 结果在 `results/batch/dl_select/`。FR-DCP 结果在 `results/batch/fr_dcp/`。重新出图运行 `python scripts/make_report_figures.py`。

## PPT 建议页

1. 题目、成员、AURA 一句话定义
2. 任务：去背景雾、留前景；指定样例 `foggy_bench.jpg`
3. 图 1：17 张测试图像
4. 图 2：AURA 实现流程，并说明新评分选择 10 张 IPC-T4、3 张 IPC-TTA，其余四路各 1 张
5. baseline：原图、CLAHE、MSR，指出背景雾还在
6. 图 3：指定样例上的 DCP、FR-DCP 与 AURA
7. 图 4 和图 5：案例对照 FR-DCP 与 AURA
8. 表 4 和图 6：平均数
9. 图 8：CAP 与 FR-DCP+CAP，强调强去雾但偏暗过饱和
10. 图 9：只放 AURA 失败输出，指出残雾、色斑或亮部问题
11. 结论
12. 分工

每页只放一个对比结论。浅青框标出的是 AURA。

## 做 PPT 时直接取这些文件

- 原图：`data/input/`
- 指定样例结果：`results/batch/dl_select/foggy_bench_dl_select.png`
- 机器学习对照：`results/batch/fr_dcp/`
- CAP 与级联结果：`results/batch/cap/`、`results/batch/fr_dcp_cap/`
- 三种复现：`results/candidates/<图像名>/DehazeFormer.png`、`IPC-Original.png`、`HazeFlow.png`
- 报告图：`report/figures/fig_dataset.png`、`fig_pipeline.png`、`fig_bench.png`、`fig_scenes_a.png`、`fig_scenes_b.png`、`fig_ml_metrics.png`、`fig_ml_brightness.png`、`fig_cap_comparison.png`、`fig_failures.png`
- 平均数：`results/metrics/all_methods.json`

标题页作者为徐榆航、黄子赫、梁灿、宋一凡。成员分工已按最新版报告补齐，学号栏仍留空待填写。
