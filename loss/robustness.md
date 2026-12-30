# Missing Modalities and Robustness

缺失时，模型能否仅凭可用模态预测，取决于训练中转移了哪些信息，以及推理时还需补全哪些特征。模态仍在但受噪声污染时，还需判断哪些特征与梯度可信。

## 方法索引

### Data / Forward

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | IEEE JBHI | CLRS | 多序列 MRI 分割 | 从可用序列起步循环生成特征，用同一患者的其他序列作负样本，另预测序列身份；公开训练器先算辅助监督，再将 detach 后的合成特征送入解码器 | [Paper](https://doi.org/10.1109/JBHI.2025.3637570) · [Cite](references.md#he2026clrs) | [Eq. (4), (10)–(14), Algorithm 1](records/robustness.md#clrs) | [训练](https://github.com/comphsh/CLRS/blob/c36d617cdf5aff3c62f0299282a80c1cf77f6cce/segmentor/model_trainer.py#L184-L267) |
| 2026 | CVPR | MUST | 病理全切片 + 组学 | 约束共享与私有分量，冻结主网后学习条件扩散，缺测时只采样私有分量 | [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_MUST_Modality-Specific_Representation-Aware_Transformer_for_Diffusion-Enhanced_Survival_Prediction_with_Missing_CVPR_2026_paper.html) · [Cite](references.md#kim2026must) | [Eq. (12)–(16), (19)–(22)](records/robustness.md#must) | [发布清单](https://github.com/KyleKWKim/MUST/blob/c5a8cdb7ab89a2f7b6a3ccc722817519f0f9de73/README.md#L36-L40) |

### Loss Weighting / Distillation

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2025 | IEEE JBHI | PLOT | 联邦多序列脑 MRI | 特征相似度与预测 KL 各自超阈值才下调相应蒸馏权重，服务端对齐参数后聚合 | [Paper](https://doi.org/10.1109/JBHI.2025.3525854) · [Cite](references.md#yang2025plot) | [Eq. (1)–(6), (10)–(11), Algorithm 1](records/robustness.md#plot) | 待核 |
| 2025 | MICCAI | AGMD | MRI + PET → MRI | 按教师分类熵调节局部特征、脑区图和全局向量三层蒸馏；学生训练需显式进入对应分支 | [Paper](https://papers.miccai.org/miccai-2025/0063-Paper3438.html) · [Cite](references.md#liu2025agmd) | [Eq. (2), (7)–(10)](records/robustness.md#agmd) | [蒸馏](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/train_test.py#L25-L62) |

### Gradient

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | CVPR | CPSC | 音视频、RGB-D、图文 | 训练时按真值在保形预测集中的排名筛特征，再按融合预测类别的排名加权单模态梯度；CREMA-D 实现从混合分布分别向两端计算 KL 并取平均，用于原特征一致性与变体间多样性 | [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Multimodal_Learning_on_Low-Quality_Data_with_Conformal_Predictive_Self-Calibration_CVPR_2026_paper.html) · [Cite](references.md#jiang2026cpsc) | [Eq. (7), (9)–(12), (14)–(17), Algorithm 1](records/robustness.md#cpsc) | [CREMA-D](https://github.com/XunCHN/CPSC/blob/bd92f20751d75a0f8169d1277c0324529784a910/CPSC_CREMAD/CPSC_cremad.py#L235-L286) |

## 医学证据与边界

AGMD 在 ADNI 上验证固定缺 PET 的诊断，PLOT 在 BraTS 2021 上验证不同输入子集的联邦分割。两者都把教师知识转入学生。CLRS 在脑、乳腺和前列腺分割中循环补全特征，MUST 则在五个 TCGA 癌种中分别评估缺病理与缺组学时的生存预测。

这四项医学实验主要回答整种模态缺失的问题。CPSC 的噪声实验来自通用数据集。临床采集伪影、检查选择造成的非随机缺失，以及二者同时出现时的预测稳定性仍需专门验证。
