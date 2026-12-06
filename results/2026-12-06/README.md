# DH-TPCO 2026-12-06

- [v3 主实验](main-v3/summary.md)使用 4101、4102、4103 三个训练种子和 20 个测试场景。
- [零样本参数扫描](zeroshot-v3/zeroshot_summary.md)在 15 个非标称点上评估各方法的标称模型。
- [混合终端数微调试验](m3-terminal-mix/summary.json)只使用 4101。M3 每四轮依次使用每区 13、13、13、14 个终端。检查点按 13 终端验证集的联合代价选出，新旧模型分别在 13 和 15 终端条件下对照同一批场景 41–60。

已有 v3 检查点时，可用仓库中的代码重跑第三项。

```bash
python tools/run_m3_terminal_mix.py --main outputs/dual_01s_v3 --out outputs/m3_terminal_mix_4101
```
