# Modality Balance

模态竞争、模态贡献差异与梯度冲突的训练目标和优化机制。按干预位置分组；跨类别方法只在其主要干预位置列出一次。

## 方法索引

### Data / Forward

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2025 | NeurIPS | CMoB | 音频/视频/文本/多视图 | 以因果效应估计样本级模态贡献，用增强与掩码重构弱模态样本 | [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/76a0f4215050c7d4e88c03cb8a11fee6-Abstract-Conference.html) · [Cite](references.md#wang2025cmob) | [Eq. (1)–(5), Algorithm 1](records/balance.md#cmob) | [固定提交 CMoB.py](https://github.com/perpetual1859/CMoB/blob/517e1aa4e5bd97010f846649f89e3837fd8a41a9/CMoB.py#L98-L153) |
| 2025 | IEEE TPAMI | OPM | 通用多模态 | 根据模态判别能力，前向动态丢弃主导模态特征 | [Paper](https://doi.org/10.1109/TPAMI.2024.3468315) · [Cite](references.md#wei2025modulation) | [Eq. (6)–(8), Algorithm 1](records/balance.md#opm) | 待核 |

### Loss

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | IEEE TPAMI | IBML (Loss + Data) | 音频-视觉、图文、2D-3D | BIO：MIB 损失；TCM：强模态噪声调制 | [Paper](https://doi.org/10.1109/TPAMI.2026.3681770) · [Cite](references.md#qin2026ibml) | [Eq. (12)–(16), Algorithm 1](records/balance.md#ibml) | [作者 AV 入口 main_AV.py](https://github.com/QinYang79/IBML/blob/5f0d9e2042a6acd874f778d1222524dc32fc520e/main_AV.py#L114-L187) |
| 2025 | IEEE JBHI | DMMKD | 音频 + 文本，AD 识别 | Z-test 显著时由强模态指导弱模态；否则分别执行模态内 MSE 蒸馏 | [Paper](https://doi.org/10.1109/JBHI.2025.3546950) · [Cite](references.md#dong2025dmmkd) | [Eq. (3), (6), (8)–(10), Algorithm 1](records/balance.md#dmmkd) | 待核 |
| 2025 | MICCAI | MIBF-Net | 皮肤镜影像 + 合成患者叙述 | 双向 KL 量化预测分歧，并仅加权融合分支的未平方二范数误差；叙述由 RANGM 检索知识并用 GPT-4 生成 | [Paper](https://papers.miccai.org/miccai-2025/paper/5428_paper.pdf) · [Cite](references.md#tang2025mibfnet) | [Eq. (4)–(5)](records/balance.md#mibf-net) | 匿名仓库；同名实现未确认同源 |
| 2025 | ICCV | G²D | 音频/视频/文本 | 复合特征-Logit 蒸馏目标，配合阶段性二值梯度门控 | [Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Rakib_G2D_Boosting_Multimodal_Learning_with_Gradient-Guided_Distillation_ICCV_2025_paper.html) · [Cite](references.md#rakib2025g2d) | [Eq. (1)–(8)](records/balance.md#g2d) | 论文称提供代码；URL 待核 |

### Gradient

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | MICCAI | FGDL | CFP + OCT | 论文定义以融合梯度为参考的向量投影；固定提交按参数张量执行投影，三开关同时开启的拼接路径会覆盖共享头的投影修正 | [Paper](https://papers.miccai.org/miccai-2026/paper/3644_paper.pdf) · [Cite](references.md#liu2026fgdl) | [Eq. (4)–(6)](records/balance.md#fgdl) | [固定提交 train.py](https://github.com/lxz8763/FGDL-Fundus/blob/0e426e9a15f36f0026da3efc13d4cb72f8d81345/train.py#L16-L35) |
| 2026 | AAAI | RGM | 通用音频-视频等多模态 | CGE/EAR 重标定、Syn 协同投影、Orth 正交化及 SynOrth 软组合 | [Paper](https://doi.org/10.1609/aaai.v40i25.39267) · [Cite](references.md#gao2026rgm) | [Eq. (3), (5)–(15)](records/balance.md#rgm) | 待核 |
| 2025 | IEEE TPAMI | OGM | 通用多模态 | 按模态判别比缩放反向梯度，并分析调制后与补偿噪声的协方差 | [Paper](https://doi.org/10.1109/TPAMI.2024.3468315) · [Cite](references.md#wei2025modulation) | [Eq. (11)–(17), Algorithm 2](records/balance.md#ogm) | 待核 |

### Optimization

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2025 | NeurIPS | M-SAM | 音频-视觉-文本 | Shapley 选择主导模态，仅扰动主导损失并组合主导/非主导梯度 | [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f6b2c67ebf84bc15d0b63cccb91cf1e8-Abstract-Conference.html) · [Cite](references.md#rajolinowdeh2025msam) | [Eq. (11)–(12), Algorithm 1](records/balance.md#m-sam) | 论文称接收后发布；URL 待核 |

## 详细记录

- [Balance 方法记录](records/balance.md)
