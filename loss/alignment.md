# Cross-Modal Alignment

对齐监督取决于能观察到的对应关系。配对图文可以细化到图块与词，多视图检查可以共享报告原型，只有诊断标签时可以比较类内分布。

## 方法索引

### Sampling Strategy

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | CVPR | FALCON | 通用图文 | 用同一掩码下的 MLM 损失下降量训练负例难度调度器，组批后再选匹配负例 | [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_FALCON_False-Negative_Aware_Learning_of_Contrastive_Negatives_in_Vision-Language_Alignment_CVPR_2026_paper.html) · [Cite](references.md#kim2026falcon) | [§3.3, Algorithms 1–2](records/alignment.md#falcon) | [Pretrain.py](https://github.com/ku-dmlab/FALCON/blob/5fefc552e87ff6ed023bf170dc45d152b136f7d7/Pretrain.py#L166-L309) |

### Loss Function

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | IEEE TMI | 多视图高阶对齐 | 正侧位胸片 + 报告 | 用报告查询对齐两视图的局部特征，以报告原型分配监督两视图，联合全局对比及语义掩码预测；缺侧位样本在实现中以极小特征值补齐 | [Paper](https://doi.org/10.1109/TMI.2026.3700856) · [Cite](references.md#qiao2026multiview) | [Eq. (7), (10)–(19)](records/alignment.md#多视图高阶对齐) | [build.py](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/build.py#L227-L291) |
| 2026 | IEEE JBHI | ERN | 胸片 + 报告 | 共享任一诊断即为正例，仅同模态无交集者为负例，按病种计算图文最优传输后取平均 | [Paper](https://doi.org/10.1109/JBHI.2026.3683892) · [Cite](references.md#lahmar2026ern) | [Eq. (3), (5)–(12), (23)](records/alignment.md#ern) | 待核 |
| 2026 | MICCAI | CALM | 非配对脑影像 + 遗传数据 | 论文按诊断类别匹配核均值并做跨模态对比，源码的候选集合、正例归约和正交项实现有差异 | [Paper](https://doi.org/10.1007/978-3-032-38079-1_6) · [Cite](references.md#wang2026calm) | [Eq. (2)–(5)](records/alignment.md#calm) | [main.py](https://github.com/jueqiw/CALM/blob/9b053c6b8445555bea888266c6b005cde6bff594/code/main.py#L585-L638) |
| 2026 | ICLR | CS-Aligner | 通用图文 | 配对图文用 InfoNCE，对两组特征另算 Cauchy–Schwarz 散度，分布项允许样本数不同 | [Paper](https://openreview.net/pdf?id=UUAjF4xL0e) · [Cite](references.md#yin2026csaligner) | [Eq. (6)–(8)](records/alignment.md#cs-aligner) | [公开实现，归属待核](https://github.com/ywzcode/CS-Aligner/blob/d7174e6aaf3a5d0f46bfb0a5835199441eecdd90/cs_aligner/losses.py#L14-L44) |
| 2026 | MICCAI | CoNNS | 胸片 + 概念文本 | 按概念状态、位置和属性划分跨患者正负例与忽略项，取对数前合并正例概率 | [Paper](https://papers.miccai.org/miccai-2026/0189-Paper0377.html) · [Cite](references.md#lian2026conns) | [arXiv Eq. (2)–(4)](records/alignment.md#conns) | [loss.py](https://github.com/DopamineLcy/conns/blob/fd33a448029c24e0c59134462e8193a4829408fe/conns/loss.py#L390-L477) |
| 2025 | MICCAI | MCA-RG | 胸片 + 报告 | 跨胸片对比同一解剖结构的视觉特征，用病变与解剖结构的关系标签监督匹配，联合分类和报告生成 | [Paper](https://papers.miccai.org/miccai-2025/paper/0297_paper.pdf) · [Cite](references.md#xing2025mcarg) | [Eq. (4), (5), (8)](records/alignment.md#mca-rg) | 待核 |
| 2025 | IEEE TMI | AMVLM | 医学图像 + 文本 | 用分布差异修正局部匹配相似度，联合模态内对比预训练，再以文本掩码辅助半监督分割 | [Paper](https://doi.org/10.1109/TMI.2025.3573018) · [Cite](references.md#pan2025amvlm) | [Eq. (6)–(9), (11)–(19)](records/alignment.md#amvlm) | [作者代码包](https://github.com/QingtaoPan/AMVLM/blob/37d742a1dae8a8336d300b5bd7dbfd1d8f3abe73/code.zip) |

## 医学证据与边界

- **局部对应**。AMVLM 在胸片、CT、组织病理与脊柱 MRI 分割上检验文本引导。多视图高阶对齐在 MIMIC-CXR 上预训练，用同一报告位置连接两张胸片，局部对应由注意力学习。
- **诊断监督**。ERN 的多标签交集决定哪些样本进入对比分母。CALM 允许两侧来自不同人群，验证的是诊断类条件下的分布对齐，个体配对准确度仍待验证。
- **负例选择**。FALCON 提供通用图文采样对照。对同患者复查、相似报告的误负例改善仍需医学实验。

[方法记录与实现差异](records/alignment.md) · [专题导航](README.md)
