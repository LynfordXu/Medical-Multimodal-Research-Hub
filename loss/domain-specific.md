# Domain-specific Objectives

解剖图谱、病理状态和疾病标注可以直接决定模型向谁学习、哪些样本共享目标，以及如何评价生成结果。

## 方法索引

### Loss

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | Medical Image Analysis | E2AD | 脑 MRI / PET | 仅在配对数据上向 MRI 学生蒸馏脑区路由分布、受试者间关系和分类输出。论文的 Gram 范数形式与固定实现的元素余弦及聚合次序需分开理解 | [Paper](https://doi.org/10.1016/j.media.2026.104099) · [Cite](references.md#wang2026e2ad) | [Eq. (13)–(23), Algorithm 1](records/domain-specific.md#e2ad) | [作者实现](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/models/knowledge_distiller.py#L107-L170) |
| 2026 | MICCAI | EndoVLM | 内镜图像 / 报告 | 同部位且均正常赋 1，至少一方异常时按同部位文本相似度赋权，跨部位置零，再逐行归一化。固定实现先用可学习尺度排序和 top-k，再将入选分数除以 0.07 做 softmax；跨卡远端候选可承担正例权重但不接收本进程梯度 | [Paper](https://papers.miccai.org/miccai-2026/0348-Paper0285.html) · [Cite](references.md#yi2026endovlm) | [Eq. (1), (3)–(6)](records/domain-specific.md#endovlm) | [作者实现](https://github.com/Scatteredrain/EndoVLM/blob/788ec521dade7aaebd69a71d7d73623496ef8adb/endovlm.py#L495-L550) |
| 2025 | CVPR | DART | 胸片 / 报告 | 以二类疾病分类交叉熵比较输入胸片与检索报告的疾病标注。硬检索后的匹配项梯度待核，第二阶段仅训练校正模块 | [Paper](https://doi.org/10.1109/CVPR52734.2025.01452) · [Cite](references.md#park2025dart) | [Eq. (4)–(8)](records/domain-specific.md#dart) | 作者实现待核 |

### Optimization

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | MICCAI | PRC-AdaLN + 混合奖励 | 胸片 / 报告 | 同一参数调节解码器和临床精确率、召回率的权重，按同图候选的相对奖励更新生成策略。固定训练器若 METEOR 异常会清零该分量且不重新归一化 | [Paper](https://papers.miccai.org/miccai-2026/0804-Paper4076.html) · [Cite](references.md#chen2026prcadaln) | [Eq. (2)–(7)](records/domain-specific.md#prc-adaln) | [作者实现](https://github.com/98lingchen/MICCAI2026/blob/02ccd94f7723a0fbb7e63e8cabef113b34b84e48/modules/trainer.py#L274-L305) |

## 监督信号的区别

E2AD 的图谱规定同一受试者的脑区对应关系，教师给出各区的相对重要性。EndoVLM 用报告抽取的部位和病理状态跨受试者分配正例权重。两者都依赖标签空间一致，前者要对齐脑区索引，后者要统一部位名称与正常、异常编码。

胸片生成的两种干预发生在不同位置。DART 在生成前比较检索结果的疾病标注，PRC-AdaLN 在生成后比较候选报告的临床表现。后者通过策略梯度使用离散评分，两篇的医学实验均覆盖 MIMIC-CXR。
