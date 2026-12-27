# MICCAI 2026 · 六篇医学多模态目标

页码按会议 PDF。用 $B$ 表示批大小、$d$ 表示特征维度，$CE$ 的输入依次为 logits 和目标。复用建议基于静态阅读。

## 1904 · CALM

[CALM: Interpretable Cross-Modal Alignment for Biomarker Discovery from Unpaired Data](https://papers.miccai.org/miccai-2026/paper/2961_paper.pdf#page=4)

脑影像与遗传数据来自不同人群。第 4–5 页式 (2)–(5) 将两种表示展平到相同维数，按诊断类别 $c$ 分别取核特征均值 $\mu_{I,c},\mu_{G,c}$。批内除自身外的同类样本组成 $P(i)$，其余类别为负。令 $q_{ij}$ 为排除自身后按相似度与温度 $0.07$ 计算的 softmax 概率。第二阶段目标为

$$
L=5\sum_c\|\mu_{I,c}-\mu_{G,c}\|_{\mathcal H}^2
-5\sum_i\frac{\sum_{p\in P(i)}\log q_{ip}}{|P(i)|}
+0.01 L_{orth}.
$$

[compute_alignment_losses](https://github.com/jueqiw/CALM/blob/9b053c6b8445555bea888266c6b005cde6bff594/code/main.py#L585-L638) 的 [MMD 分支](https://github.com/jueqiw/CALM/blob/9b053c6b8445555bea888266c6b005cde6bff594/code/models/losses.py#L109-L114) 对传入整批计算方差标准化统计量，未在该分支按类别分组。[contrastive_loss](https://github.com/jueqiw/CALM/blob/9b053c6b8445555bea888266c6b005cde6bff594/code/models/losses.py#L187-L247) 在取对数前合并正例，跳过无正例锚点。复用时分别测试同类多正例和某类只出现于一侧两种情形。

## 1906 · CMD-AD

[CMD-AD: Cross-Modality Distillation from fMRI-EEG for Single-Modality Alzheimer’s Disease Diagnosis](https://papers.miccai.org/miccai-2026/paper/1174_paper.pdf#page=5)

将融合分支的知识分别传给 fMRI、EEG 学生，推理时只需一种模态。先单模态预训练，再用配对数据训练融合教师。第 5 页式 (6)–(8) 冻结教师，对同一受试者的 $S$ 组同尺度向量 $g_s\in\mathbb R^d$ 与类别 logits 蒸馏。无需批内负例。记 $p=\mathrm{softmax}(z/\tau)$。

$$
L_3=\sum_m\left[CE(z_m,y)+\eta\sum_{s=1}^S\|g_s^m-g_s^{fuse}\|_2^2+\kappa\tau^2 KL(p_{fuse}\Vert p_m)\right].
$$

第 6 页取 $\eta=\kappa=0.5,\tau=2$。复用时特征项按尺度求和，改变尺度数会改变相对权重。全文和 [GitHub 题名检索](https://github.com/search?q=CMD-AD+fMRI+EEG&type=repositories) 暂未定位作者实现。

## 1911 · CAMMST

[Contrastive and Adaptive Multi-modal Masked Autoencoder for Spatial Transcriptomics](https://papers.miccai.org/miccai-2026/paper/1131_paper.pdf#page=5)

病理斑块与基因表达的可见点表示为 $X,H\in\mathbb R^{V\times c}$。相邻点可能有相似表达，式 (8) 用两套模态内关系生成软标签，允许非对角点获得正权重。令 $A=XH^\top/\tau$，下式 CE 按行取均值。

$$
T=\mathrm{softmax}_{row}((XX^\top+HH^\top)/(2\tau)),\quad L_{con}=[CE(A,T)+CE(A^\top,T)]/2.
$$

第 6 页式 (9) 与实验设置给出 $L=L_{mse}+0.5L_{pcc}+0.001L_{rank}+0.05L_{con}$，$\tau=1$。前两项监督掩码点表达，排序项训练采样器。

[CAMMST.compute_loss](https://github.com/Kyyle2114/CAMMST/blob/a72bd52f9e6b49b36b50a54a3f14b38b5feb16af/models/cammst.py#L370-L449) 将可见点展平到批级，soft 分支直接用同一批特征生成目标，未 `detach`，因此上游特征可导时目标路径也参与反传；hard 分支仅保留单向项。反向使用 $T^\top$，转置后行和可能改变，复用时需显式检查。[PCC 与排序实现](https://github.com/Kyyle2114/CAMMST/blob/a72bd52f9e6b49b36b50a54a3f14b38b5feb16af/models/loss.py#L43-L202)

## 1912 · EyeDEM

[Cross-Modal Alignment and Distillation for Retinal Imaging Dementia Screening](https://papers.miccai.org/miccai-2026/paper/0746_paper.pdf#page=5)

用脑 MRI 指导视网膜 OCTA 单模态筛查。共享特征 $E,B_r$ 各有 $B$ 个样本，判别器 $D$ 为每对输出一个概率。同一受试者为正，批内置换脑特征构造负例。第 5 页式 (3) 为

$$
L_{JSD}=-\mathbb E\log D(E,B_r)-\mathbb E\log(1-D(E,\pi B_r)).
$$

第 4–6 页式 (2)–(7) 合并为 $L=L_{HSIC}+0.5L_{ins}+0.6L_{JSD}+0.5L_{MoCA}+0.5L_{strong}+0.3L_{weak}+0.6L_{KL}+L_{cls}$。实例项匹配注意力读出的脑表征，MoCA 项回归认知分数，强蒸馏对齐共享向量，弱蒸馏保留样本间关系。复用时按受试者检查置换，防止同一人的多张眼图成为负对。全文及 [GitHub 检索](https://github.com/search?q=EyeDEM+retinal&type=repositories) 暂未定位作者实现。

## 1954 · Multimodal contrastive regression

[Multimodal Contrastive Regression for Organ-Resolved Biological Age Prediction](https://papers.miccai.org/miccai-2026/paper/3491_paper.pdf#page=4)

第 4 页 §2.3 无编号公式以年龄距离替代二元正负标签。每个受试者提供影像与表格两个向量。$w_{ij}=K_\sigma(y_i-y_j)$ 为高斯核，$s_{im,jn}=\exp(\cos(z_{im},z_{jn}))$。保留原文候选指示符 $I_{im,jn}=\mathbf 1_{j\ne i,n\ne m}$。

$$
L=-\frac1{BM}\sum_{i,m}\sum_{j,n}I_{im,jn}\frac{w_{ij}}{\sum_{k\ne i}w_{ik}}\log\frac{s_{im,jn}}{\sum_{k,l}I_{im,kl}s_{im,kl}},\quad M=2.
$$

[KernelizedLoss.compute_quadrant_loss](https://github.com/lab-midas/multimodal-age/blob/b9c38cd021b21d65bbcaffd836df9795876cd092/losses/KernelizedLoss.py#L55-L219) 的整矩阵模式在 $2B\times d$ 上仅排除自身，保留同人跨模态项和同模态其他人，与同时要求两个索引不同的读法有差别。分块模式独立归一化。[示例配置](https://github.com/lab-midas/multimodal-age/blob/b9c38cd021b21d65bbcaffd836df9795876cd092/configs/single_run_multimodal_config_example.json#L18-L27) 取 $\sigma=0.5,\tau=0.07$。之后冻结编码器训练年龄头，§2.4 文字称 MSE，排印公式为绝对误差，复用时需确认。

## 1956 · NEARL

[NEARL: Interacted Query Adaptation with Orthogonal Regularization for Medical Vision-Language Understanding](https://papers.miccai.org/miccai-2026/paper/0040_paper.pdf#page=3)

冻结 CLIP，图像向量 $v\in\mathbb R^d$ 与 $C$ 个类别提示 $s_i$ 比较。真实类为正，其余类为负。第 3 页式 (3) 与第 5 页式 (8)–(9) 分别给出完整分类损失和前向投影。

$$
L=-\log\frac{\exp(v^\top s_y/\tau)}{\sum_{i=1}^{C}\exp(v^\top s_i/\tau)},\quad
\tilde f_n=f_n+\Delta f_n-\frac{\langle\Delta f_n,f_n\rangle}{\langle f_n,f_n\rangle+\epsilon}f_n.
$$

$\tau$ 控制温度，$\epsilon$ 稳定分母。正交性来自残差投影，无额外惩罚项。此卡用于界定收录边界，迁移到多标签疾病时需调整类别归一化。全文和 [GitHub 题名检索](https://github.com/search?q=%22Interacted+Query+Adaptation%22&type=repositories) 暂未定位作者实现。
