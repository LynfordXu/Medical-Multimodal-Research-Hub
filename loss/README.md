# Multimodal Loss Odyssey

医学多模态学习中的训练目标与优化方法。主表优先收录 2025–2026 年顶刊顶会原创研究，早期工作用于追溯方法来源。方向表按主要贡献分组；`Loss Function`、`Loss Weighting`、`Data Augmentation`、`Sampling Strategy`、`Forward Intervention`、`Gradient Manipulation`、`Optimization Strategy` 与 `Training Strategy` 作为交叉标签，避免把采样、前向或梯度操作误计为新的标量损失。

[按论文查找](records/loss_taxonomy.md#按论文查找) · [按公式查找](records/loss_taxonomy.md#按数学机制查找) · [参考文献](references.md) · [BibTeX](references.bib)

## 研究方向

| 方向 | 主要约束 | 医学场景举例 |
|---|---|---|
| [跨模态对齐 Alignment](alignment.md) | 样本、局部结构或分布之间的对应关系 | 胸片区域与报告描述匹配 |
| [模态互补 Complementarity](complementarity.md) | 共享、独有与协同信息 | 病理与组学联合表征 |
| [模态平衡 Balance](balance.md) | 模态竞争、贡献差异与梯度冲突 | 影像与临床变量联合预测 |
| [缺失与鲁棒性 Robustness](robustness.md) | 缺失、噪声与质量变化下的预测稳定性 | MRI 序列缺失 |
| [重建与生成 Generation](generation.md) | 条件生成、重建与内容保持 | 多序列 MRI 合成与血管连续性 |
| [多模态大模型 MLLM](mllm.md) | 指令微调、偏好优化与奖励设计 | 医学报告生成与疾病集合预测 |
| [领域特定目标 Domain-specific](domain-specific.md) | 解剖、病灶或临床知识直接参与监督 | 阿尔茨海默病诊断中的脑区关系蒸馏 |

## 会议论文笔记

[CVPR 2025](records/cvpr25.md) · [CVPR 2026](records/cvpr26.md) · [MICCAI 2025](records/miccai25.md) · [MICCAI 2026](records/miccai26.md)
