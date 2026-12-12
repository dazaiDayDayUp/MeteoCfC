# MeteoCfC

MeteoCfC 在 HRRR 原生 3 km 网格的固定 64×64 裁块上，用过去六小时的 25 张历史场，预测未来 15、30、45、60 分钟的五项近地面气象变量。CfC 在整点更新状态，15 分钟输送诊断、边界层和降水柱信息参与调制。[年度报告写作约定](AGENT.md)

## 2024 年初步验证

使用 2021–2023 年的 13,312 条窗口训练，在 2024 年的 2,926 条窗口上以 HRRR 场为参照进行验证。预测起点为同轮 HRRR 起报后的第 6 小时，WAPE 汇总四个预测时效。2025 年数据留作独立测试。

| 10 米 U 风 | 10 米 V 风 | 2 米气温 | 地面气压 | 降水率 |
|---:|---:|---:|---:|---:|
| 15.027% | 11.632% | 0.071% | 0.029% | 76.432% |

本地验证报告和逐时效指标分别位于 `runs/hrrr_6h_research/physical_context/formal/report.md` 和同目录的 `paired_2024.json`。

## 实验复现

`meteocfc/` 包含模型与评估入口，`meteocfc/acquisition/` 负责 HRRR 采集和裁剪，`tests/` 保存工程测试。参考代码保留在各自的独立 Git 仓库中。

`datasets/` 保存六小时主档、物理上下文和 2024 年高频历史。`runs/` 保存权重、审计和验证结果。两处均由 Git 忽略，复评需要配置指定的本地数据和权重。[运行配置](configs/hrrr_6h_physical_context.yaml)

依赖安装和代码运行统一使用现有 `MeteoCfC` Conda 环境。以下命令在项目根目录执行。

```bash
conda run --no-capture-output -n MeteoCfC python -m meteocfc.physical_experiment audit
conda run --no-capture-output -n MeteoCfC python -m meteocfc.physical_experiment verify
conda run --no-capture-output -n MeteoCfC python -m unittest discover -s tests
```

复现训练时，同一入口使用 `train --output runs/physical_cfc_retrain`。保留该目录的检查点即可按同一配置续训。
