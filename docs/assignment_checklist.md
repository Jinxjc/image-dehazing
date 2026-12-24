# 作业要求对照

依据：`作业十三_图像去雾_项目总结.md`

| 作业要求 | 是否满足 | 对应材料 |
| --- | --- | --- |
| 使用 Python | 满足 | `src/methods/`、`batch_dehaze.py` |
| 可以使用机器学习方法 | 满足 | FR-DCP 为加入亮度与颜色约束的暗通道路线；CAP 为合成雾监督的线性学习路线，并附带 FR-DCP+CAP 级联消融 |
| 输入有雾图像，输出去掉背景雾并保留前景 | 满足 | `data/input/`；本组最终结果见 `results/batch/dl_select/` |
| 评测样例 `foggy_bench.jpg` 能去掉背景雾 | 满足 | 报告指定样例图，以及 `results/batch/dl_select/foggy_bench_dl_select.png` |
| 在测试集上批量完成去雾 | 满足 | `python batch_dehaze.py --input data/input --method dl_select` |
| 去雾效果 | 材料已具备 | AURA 先得到三种复现和组内增强结果，再按场景保留一张；正式输出见 `results/batch/dl_select/` |
| 加分：比较机器学习与深度学习 | 材料已具备 | 案例图对照本组机器学习方法 FR-DCP 和主方法 AURA |
| 加分：完整技术报告 | 正文、图表和表格已写入 | `report/main.tex` |

报告作者为徐榆航、黄子赫、梁灿、宋一凡。成员分工表已补齐四人的负责内容，学号栏留空待填写。
