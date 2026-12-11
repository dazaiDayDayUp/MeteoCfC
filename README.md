# MeteoCfC

边界层与降水柱物理增强 CfC 在固定 64×64 HRRR 裁块上，使用过去六小时的 25 张历史场，预测未来 15、30、45、60 分钟的近地面气象场。输入和输出包含 10 米 U 风、10 米 V 风、2 米气温、地面气压、降水率。输出保留原生 3 km 网格。

主 CfC 使用整点状态更新，15 分钟输送诊断用于调制候选状态和时间门控。边界层和降水柱分支编码预报前一小时的 80 米风、水汽、反射率、边界层诊断及等压面状态。PixelShuffle 解码后，在原生网格进行风场与雨率修正。

## 2024 年验证

| 验证样本 | U 风 WAPE | V 风 WAPE | 降水率 WAPE |
|---:|---:|---:|---:|
| 2,926 | 15.027% | 11.632% | 76.432% |

指标合计四个预测时效。训练使用 2021–2023 年 13,312 条窗口，验证使用 2024 年，预测起点固定为每轮 HRRR 的 +6 小时。三项指标均未达到 5% 目标，2025 年测试集尚未用于正式评估。本地验证报告位于 `runs/hrrr_6h_research/physical_context/formal/report.md`。

`datasets/` 保存正式实验所需的六小时主档、物理上下文和 2024 年高频历史。主档保留训练窗口及其重叠特征实际读取的 19,589 轮起报、全部 2,926 轮验证和 2,918 轮封存测试。原始清单及其校验和保留，复现时沿用原始审计记录的归一化统计量。删减记录和已退役采集的流量账本保存在主档的 `.pipeline/` 下。

## 运行

使用现有 `MeteoCfC` Conda 环境，在项目根目录执行。数据清单、训练初始化权重与已验证权重均由同一份配置指定。 [运行配置](configs/hrrr_6h_physical_context.yaml)

```bash
conda run --no-capture-output -n MeteoCfC python -m meteocfc.physical_experiment audit
conda run --no-capture-output -n MeteoCfC python -m meteocfc.physical_experiment verify
conda run --no-capture-output -n MeteoCfC python -m unittest discover -s tests
```

需要重新训练时，用 `--output` 指定新的运行目录。新目录中的轮次检查点可用同一配置继续训练。

```bash
conda run --no-capture-output -n MeteoCfC python -m meteocfc.physical_experiment train --output runs/physical_cfc_retrain
```

`meteocfc/acquisition/` 提供从公共 HRRR 归档准备固定裁块、验证历史和物理上下文的采集入口。

```bash
conda run -n MeteoCfC python -m meteocfc.acquisition --help
conda run -n MeteoCfC python -m meteocfc.acquisition.dense_validation --help
conda run -n MeteoCfC python -m meteocfc.acquisition.physical_context --help
```
