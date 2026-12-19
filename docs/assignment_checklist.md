# 作业要求对照

依据：`作业十三_图像去雾_项目总结.md`

| 作业要求 | 是否满足 | 对应材料 |
| --- | --- | --- |
| 使用 Python | 满足 | 全部方法与脚本均为 Python |
| 可以使用机器学习方法 | 满足 | DCP、DCP-Opt |
| 输入有雾图像，输出去掉背景雾并保留前景 | 满足 | `data/input/` 的 16 张有雾图；结果见 `data/output/` 与 `docs/` |
| 评测样例 `foggy_bench.jpg` 能去掉背景雾 | 满足 | DCP、DCP-Opt、AOD-Net 及后续深度学习对比图 |
| 在测试集上批量完成去雾 | 满足 | `python batch_dehaze.py --input data/input --method dcp_opt` |
| 去雾效果 | 满足，需在报告中用对比图说明 | DCP-Opt 相对原图去雾，同时减轻原始 DCP 的偏暗和过饱和 |
| 加分：比较机器学习与深度学习 | 材料已具备 | 机器学习：DCP / DCP-Opt；深度学习：AOD-Net / DehazeFormer / IPC-Dehaze / HazeFlow |
| 加分：完整技术报告 | 模板和框架已准备 | `report/main.tex` |

写报告时建议覆盖这些章节：任务定义、数据、baseline、DCP、DCP-Opt、各深度学习方法、机器学习与深度学习对比、失败案例、结论、成员分工。
