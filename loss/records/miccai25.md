# MICCAI 2025 多模态损失精读

页码采用会议 PDF 的文件页序。公式沿用原文或等价改写，批量维省略。代码对应静态阅读，复用建议为推论。

## 1836 · AGMD

[Anatomical Graph-based Multilevel Distillation for Robust Alzheimer’s Disease Diagnosis with Missing Modalities](https://papers.miccai.org/miccai-2025/paper/3438_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0063-Paper3438.html)

**目的与输入**　用配准 MRI、PET 教师指导单模态学生诊断阿尔茨海默病。每例体数据为 $113\times113\times137$，浅层特征逐位置匹配，图节点矩阵 $H^l\in\mathbb R^{N_V\times C_l}$ 按脑区对齐，全局向量 $G$ 比较方向。配对单位为同一受试者，无负样本。

**目标**　第 4、6 页式 (2)、(7)–(10)。教师类别概率 $p$ 越平坦，蒸馏权重 $w$ 越低。$\alpha_l,\beta_l$ 分别控制浅层和脑区图的层权重。

$$
w=1+\frac{\sum_{c=1}^C p_c\log p_c}{\log C},\qquad
L=L_{\rm CE}+w\left[\sum_l\alpha_l\|F^l_{\rm fused}-F^l_S\|_2^2+
\sum_l\beta_l\|H^l_T-H^l_S\|_F^2+1-\cos(G_T,G_S)\right].
$$

**代码与复用**　[train_test.py · cal_distill_loss](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/train_test.py#L25-L57) 调用 distiller.calc_weights，含额外分布蒸馏分支。[calculate_entropy](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/train_test.py#L395-L412) 默认按 4 类归一化。迁移时按实际类别数计算熵，先逐例求距离再乘权重，避免代码中先对全局余弦取均值导致样本权重失去对应关系。

## 1844 · CXR–CTPA 扩散先验

[Cross-Modal CXR-CTPA Knowledge Distillation using latent diffusion priors towards CXR Pulmonary Embolism Diagnosis](https://papers.miccai.org/miccai-2025/paper/3177_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0192-Paper3177.html)

**目的与输入**　利用同一患者 24 小时内配对的 $224\times224$ 胸片与三维 CTPA，训练从胸片补全 CTPA 表征的先验。两端编码器冻结，$z_X\in\mathbb R^{d_X}$ 为条件，$z_C\in\mathbb R^{d_C}$ 为干净靶向量。每例独立回归，无批内负样本。

**目标**　第 5 页式 (1)、第 6 页 §2.4。先验阶段以单项平方误差预测干净向量，推理时将生成表征送入 CTPA 分类模型对应层。论文 Transformer 宽 2048、深 24 层。

$$
L_{\rm prior}=\mathbb E_{t\sim[1,T],\,z_C^{(t)}\sim q_t}
\left\|f_\theta(z_C^{(t)},t,z_X)-z_C\right\|_2^2.
$$

**代码与复用**　[DiffusionPrior.p_losses](https://github.com/meshims/Cross-Modal_CXR-CTPA_Knowledge_Distillation/blob/fa748419c9f57c1bad3406bde41d1365eb3861c9/xray2ctpa_knowledge_distilattion_dalle2/xray2ctpa_knowledge_distillation_dalle2_pytorch.py#L1480-L1512) 在 predict_x_start 分支以原向量为靶。[示例配置](https://github.com/meshims/Cross-Modal_CXR-CTPA_Knowledge_Distillation/blob/fa748419c9f57c1bad3406bde41d1365eb3861c9/configs/train_prior_config.json#L3-L28) 为 512 维、12 层、custom。[混合函数](https://github.com/meshims/Cross-Modal_CXR-CTPA_Knowledge_Distillation/blob/fa748419c9f57c1bad3406bde41d1365eb3861c9/xray2ctpa_knowledge_distilattion_dalle2/xray2ctpa_knowledge_distillation_dalle2_pytorch.py#L582-L588) 写成 $0.8L_{\rm MSE}+0.2L_{\rm cls}$，仅收两个参数，调用处传三个。复用论文目标时选 l2，开启 predict_x_start 并关闭 predict_v。

## 1845 · ECG–EEG 双尺度对比

[Cross-Modal Contrastive Learning for Emotion Recognition: Aligning ECG with EEG-Derived Features](https://papers.miccai.org/miccai-2025/paper/4191_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0191-Paper4191.html)

**目的与输入**　冻结 EEG 编码器，令 ECG 学到同步脑电的情绪信息。每批 $B$ 条配对序列，按长度 $M$ 切成 $N_p=\lfloor L/M\rfloor$ 块，记编码块 $x_{ij},e_{ij}\in\mathbb R^d$，整序列为 $X_i,E_i$。

**目标**　第 5 页式 (2)–(4)。令 $\ell_\tau(q,k,Z)=-\log\frac{\exp(\operatorname{sim}(q,k)/\tau)}{\sum_{z\in Z}\exp(\operatorname{sim}(q,z)/\tau)}$。只以 ECG 作查询，块级正对同序同刻，负对来自其他序列的全部块，同序错时块排除。整序列以同序为正，其他序列为负。

$$
Z_{ij}=\{e_{ij}\}\cup\{e_{mn}:m\ne i\},\qquad
L=\frac{\alpha}{BN_p}\sum_{ij}\ell_{\tau_p}(x_{ij},e_{ij},Z_{ij})
+\frac{1-\alpha}{B}\sum_i\ell_{\tau_S}(X_i,E_i,\{E_m\}_{m=1}^B).
$$

**代码与复用**　$\alpha\in(0,1)$ 固定，两尺度各有温度。迁移到同步生理信号时，分母每行应有 $1+(B-1)N_p$ 个候选，可据此检查掩码。论文所链[仓库快照](https://github.com/pokking/ECG_EEG_alignment/blob/7c9ad072d665902f6ccdf6c352f0142811f8979f/README.md) 仅有 README，具体相似度实现与默认值待核。

## 1846 · C²MAOT

[C²MAOT: Cross-modal Complementary Masked Autoencoder with Optimal Transport for Cancer Segmentation in PET-CT Images](https://papers.miccai.org/miccai-2025/paper/2322_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0124-Paper2322.html)

**目的与输入**　为肿瘤分割预训练双编码器。配对 PET 与 CT 以 $8^3$ 体素为块，各掩蔽 50%，同位置恰好有一端可见。以 $A_m$ 表示模态 $m$ 的被掩体素集合，$F_m^l$ 为第 $l$ 层特征分布，样本向量维度为该层通道数。重建靶是原体素，分布间以运输计划匹配，无显式负对。

**目标**　第 4–5 页式 (1)–(4)。两模态重建损失等权，越深的层赋予越大运输权重，$\alpha>1$。$\Gamma$ 为满足两端边缘分布的耦合集合。

$$
L=\sum_{m\in\{\mathrm{PET,CT}\}}\frac{1}{|A_m|}\sum_{i\in A_m}(P_i^m-\hat P_i^m)^2+
\sum_l\alpha^l\inf_{\gamma\in\Gamma(F^l_{\rm PET},F^l_{\rm CT})}
\mathbb E_{(x,y)\sim\gamma}\|x-y\|.
$$

**代码与复用**　论文所链[仓库快照](https://github.com/hjj194/c2maot/blob/6a5edfd77ca175f07fa6fe5a714a074d49a9e8f9/README.md) 仅有 README，运输求解器与特征采样方式待核。复用时可先检查两端掩码并集覆盖整幅图、交集为空，再分别统计各层运输项与重建项量级。

## 1889 · SFDA-CCRC

[Source-Free Domain Adaptation for Cross-Modality Cardiac Image Segmentation with Contrastive Class Relationship Consistency](https://papers.miccai.org/miccai-2025/paper/0496_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0843-Paper0496.html)

**目的与输入**　在源域数据不可用时做 CT 与 MRI 心脏分割迁移。师生两视图输出 $u,v\in\mathbb R^{C\times H\times W}$。在每个像素构造 $M_1=uv^\top,M_2=uu^\top$，均为 $C\times C$。跨视图同类为正，跨视图和视图内异类为负。

**目标**　第 4–5 页式 (2)–(5)。记 $a=\mathrm{tr}(M_1),b_r=\sum_{i\ne j}M_{r,ij}$。按第 5 页原文 $H(x)=\exp(x)/\tau,\tau=0.07$，此写法中温度会约掉。两辅助项系数均为 1，教师 EMA 系数 0.98。

$$
L_{\rm cl}=-\log\frac{H(a)}{H(a)+H(b_1)+H(b_2)},\qquad
L=L_{\rm seg}+L_{\rm cl}+\mathbb E_{x\sim D_t} b_1.
$$

**代码与复用**　[train_targetWhs.py · adapt_epoch](https://github.com/aoge1993/SFDA-CCRC/blob/d40e88848d2a45b0bf133f119f105259cd64e23b/train_targetWhs.py#L212-L229) 对伪标签用交叉熵，式 (2) 印作正号对数似然。代码先对概率求 $\exp(x/0.07)$ 再相乘，且第 224 行只将第一项放在除号后。[discrepancy_calc_contra](https://github.com/aoge1993/SFDA-CCRC/blob/d40e88848d2a45b0bf133f119f105259cd64e23b/train_targetWhs.py#L157-L167) 返回 $C\times C\times H\times W$，调用处取最后两维的对角线。复用式 (3) 时需显式指定类别轴并核对分母括号。

## 1865 · QGAF 与 GPFC 肺区监督

[Location-Aware Parameter Fine-Tuning for Multimodal Image Segmentation](https://papers.miccai.org/miccai-2025/paper/2608_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0507-Paper2608.html)

**目的与输入**　从 $H\times W\times3$ 影像与报告提取 $N\times C_i$ 视觉特征和 $L\times C_t$ 文本特征。粗掩码 $M$ 与最终掩码 $S$ 都对照病灶真值。每层拼接全局图文向量，预测左、右肺各上中下六区是否受累，按区独立判定阳性或阴性，无批间负样本。

**目标**　第 5–6 页 §2.4、式 (4) 及实验设置。令 $g_i$ 为第 $i$ 个编码阶段的位置分类头，$Y$ 为六区标签。四层 BCE 求和。

$$
\ell_s(A)=\tfrac12(\ell_{\rm Dice}(A)+\ell_{\rm CE}(A)),\quad
\ell=0.3\ell_s(M)+0.6\ell_s(S)+0.1\sum_{i=1}^4
\operatorname{BCEWithLogits}\big(g_i([V_g^i,T_g^i]),Y\big).
$$

**代码与复用**　论文全文及 [GitHub 题名检索](https://github.com/search?q=%22Location-Aware+Parameter+Fine-Tuning+for+Multimodal+Image+Segmentation%22&type=repositories) 未定位作者实现。迁移到其他器官时先定义可从报告提取的位置标签。若改为对四层取平均，需同步调整辅助项系数以保留原尺度。

## 1867 · TIFCMamba

[MAMBA-Based Weakly Supervised Medical Image Segmentation with Cross-Modal Textual Information](https://papers.miccai.org/miccai-2025/paper/0648_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0523-Paper0648.html)

**目的与输入**　以文本弱监督病灶分割。每批 $B$ 组图像、文本、选中名词，CLIP 将局部区域和对应词段映到共同空间，构成余弦矩阵 $S\in\mathbb R^{B\times B}$。同一组为正，行列其余组为负。重复名词依然按实例区分。

**目标**　第 5–6 页式 (7)–(9)。$L_{\rm img}$ 沿用 TCL，$L_{\rm txt}$ 是长度 $L$ 的词掩码与词级伪标签之间的交叉熵。温度 $\tau$ 可学习，令 $a_{ij}=\exp(S_{ij}/\tau)$。

$$
L_{\rm align}=-\frac{1}{2B}\sum_i
\left(\log\frac{a_{ii}}{\sum_j a_{ij}}+\log\frac{a_{ii}}{\sum_j a_{ji}}\right),\qquad
L_{\rm DMCA}=L_{\rm img}+L_{\rm txt}+0.5L_{\rm align}.
$$

**代码与复用**　[论文指定仓库](https://github.com/PZalio/TIFCMamba) 查询返回 404，尚无法核实 TCL 子项与填充策略实现。迁移时保持区域和词段的实例顺序一致，分开统计同名词跨实例的负对占比，以评估误负对风险。

## 1869 · MIBF-Net

[MIBF-Net: Multi-modal Information Balanced Fusion Network for Clinical Diagnosis via Patient Narratives and Lesion Image](https://papers.miccai.org/miccai-2025/paper/5428_paper.pdf) · [MICCAI 2025](https://papers.miccai.org/miccai-2025/0564-Paper5428.html)

**目的与输入**　以皮肤镜图像与合成患者叙述的预测分歧给融合诊断加权。叙述由 RANGM 检索知识并用 GPT-4 生成第一人称文本，不等同于真实患者主诉。令 $p,q,r\in\mathbb R^C$ 依次表示图像、文本及融合输出，$y$ 为疾病标签。HAM10000 有 7 类，ISIC2019 有 8 类。每例计算两路分歧，无跨病例负对。

**目标**　第 6 页式 (4)–(5) 与实验设置。单模态预测越不一致，融合误差权重越大。两者相同时该项权重为零。

$$
D=\tfrac12[\mathrm{KL}(p\|q)+\mathrm{KL}(q\|p)],\qquad
L_{\rm MP}=\mathbb E[0.6\lVert y-p\rVert_2+0.4\lVert y-q\rVert_2+0.1D\lVert y-r\rVert_2].
$$

**代码与复用**　论文给出[匿名仓库](https://anonymous.4open.science/r/MIBF-Net-2B52/)。另查到同名 GitHub 实现，尚未确认与匿名版一致。[train.py](https://github.com/sysu19351118/MIBF-Net/blob/6a8d2a5d313a1eeeb8a7fef44e7355e43040d03a/train.py#L133-L188) 默认选择 KL_loss。[OurClassfierConvnextV5.compute_kl_loss](https://github.com/sysu19351118/MIBF-Net/blob/6a8d2a5d313a1eeeb8a7fef44e7355e43040d03a/model/ourmodel.py#L424-L448) 使用三路交叉熵、系数 0.3、0.6、1.1 及指数权重 $\exp(D)$。代码先对融合交叉熵求批均值，复用逐例加权时应保留每例误差到加权之后再归约。
