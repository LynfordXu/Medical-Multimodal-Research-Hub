# Modality Complementarity

模态互补关注共享、独有和协同信息。训练目标可以直接约束共享与私有特征的距离或相关性，也可以用临床标签或增强视图监督融合表示。

## 方法索引

### Loss Function

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | MICCAI | SYNPRED | 乳腺 DCE-MRI + RNA 表达 | 用病理完全缓解标签约束融合与模态独有后验，个体差异分量匹配标准正态先验；表 2 以消融 AUROC 比较分量贡献 | [Paper](https://papers.miccai.org/miccai-2026/1029-Paper2011.html) · [Cite](references.md#janickova2026synpred) | [Eq. (3)–(6)](records/complementarity.md#synpred) | [作者实现，另加对齐 KL](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/models/VAEMultiModal/synVAEMM.py#L1605-L1683) |
| 2025 | IEEE JBHI | DRLSurv | 病理 + 基因表达 + 拷贝数改变 | 同一患者内汇总各模态的私有分离距离与共享聚合距离之比，整体施加间隔约束，重建后再核对表征和生存风险 | [Paper](https://doi.org/10.1109/JBHI.2025.3578859) · [Cite](references.md#xu2025drlsurv) | [Eq. (6)–(8), (11)–(15), Algorithm 1](records/complementarity.md#drlsurv) | 作者实现待核 |
| 2025 | MICCAI | EDRL | 眼底彩照 + OCT | 跨模态相关矩阵的共享块逼近单位阵，独有块逼近零阵，另用自蒸馏处理缺失 | [Paper](https://papers.miccai.org/miccai-2025/0791-Paper0678.html) · [Cite](references.md#wang2025edrl) | [Eq. (2)–(4)](records/complementarity.md#edrl) | [作者模块，入口待核](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/fusion_net.py#L656-L677) |
| 2025 | ICLR | CoMM | ICU 静态表格 + 时序等 | 两个增强融合视图互相比对，每个单模态视图再分别与两者比对 | [Paper](https://proceedings.iclr.cc/paper/2025/file/108030643e640ac050e0ed5e6aace48f-Paper-Conference.pdf) · [Cite](references.md#dufumier2025comm) | [Eq. (7), Algorithm 1](records/complementarity.md#comm) | [作者实现，分支取均值](https://github.com/Duplums/CoMM/blob/f1fc87f889892ac6d61ee31659e0f1c46c249d58/losses/comm_loss.py#L20-L74) |

## 医学证据与边界

DRLSurv 用 TCGA 生存结局监督共享与私有特征的拼接结果。EDRL 在 Harvard-30k 眼病分级中直接约束两种影像各自的独有维度，约束强度取决于批内统计。两者都显式划分表示，但分离程度本身无法说明私有特征对预测的增益。

SYNPRED 在预训练时用临床结局塑造潜变量分布，在乳腺癌疗效预测中分别移除融合与独有分量，比较预测增益。CoMM 预训练依赖同一样本的增强配对，在合成数据上单独检验协同信息，在 MIMIC 上评估疾病分类。两篇论文的临床实验都以预测性能为指标，尚缺直接量化临床协同信息的证据。

## 详细记录

- [Complementarity 方法记录](records/complementarity.md)
