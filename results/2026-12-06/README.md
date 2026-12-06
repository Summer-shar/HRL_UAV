# DH-TPCO 实验报告 · 2026-12-06

## v3 主实验

使用训练种子 4101、4102、4103，测试场景编号为 21–40。下表数值先按场景取均值，再按训练种子取均值。

| 指标 | DH-TPCO | TFOO | 相对变化 |
| --- | ---: | ---: | ---: |
| 加权平均时延（s） | 0.5911 | 0.6278 | −5.8% |
| 高优先级平均时延（s） | 0.4370 | 0.5053 | −13.5% |
| 联合代价（每秒） | 5.868 | 6.064 | −3.2% |
| 计算与通信平均功率（W） | 233.9 | 224.9 | +4.0% |

![v3 主实验指标对照](main-v3/figures/fig_main_bars.png)

[完整主实验报告](main-v3/summary.md) · [主结果 CSV](main-v3/main_table.csv) · [训练曲线](main-v3/figures/fig_convergence.png) · [分阶段时延图](main-v3/figures/fig_stage_delay.png)

## 零样本参数扫描

标称模型在 15 个非标称参数点上直接评估。各方法在同一参数点使用相同的测试场景。终端数扫描保持每台终端的业务负载，终端数越多，总业务负载越高。

下图对照 DH-TPCO 和 TFOO。标记为三种子均值，误差棒为种子间最小值至最大值，灰色虚线为标称值。

![CPU 频率、业务负载、终端数和机间带宽的加权时延扫描](zeroshot-v3/figures/weighted-delay.png)

[完整扫参报告](zeroshot-v3/zeroshot_summary.md) · [逐种子结果 CSV](zeroshot-v3/zeroshot_per_seed.csv) · [配对统计 CSV](zeroshot-v3/zeroshot_paired.csv)

## 混合终端数微调

种子 4101 的混合微调在每区 13 个终端时将加权平均时延从 0.545 s 降到 0.536 s。在每区 15 个终端时，两版模型的加权平均时延分别为 1.180 s 和 1.256 s。每组对照使用同一终端数和同一批 20 个场景。

[微调对照报告](m3-terminal-mix/README.md) · [原始汇总 JSON](m3-terminal-mix/summary.json)
