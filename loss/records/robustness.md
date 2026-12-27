# Robustness 方法记录

[方法索引](../robustness.md) · 期刊按卷期页码，会议稿和预印本按 PDF 页序。源码结论来自固定提交的静态核查，实验结果取自论文。

## CLRS

*Cyclic Contrastive Representation Learning for Incomplete Multi-Modal Medical Image Segmentation*，IEEE JBHI 30(6), 5193–5205，2026 年 6 月，2025 年在线发表。[期刊版](https://doi.org/10.1109/JBHI.2025.3637570)

**循环输入。** 第 5197–5199 页式（4）及 Algorithm 1。从非空可用集合中随机选起点，按 $j=(i+1)\bmod M$ 走完 $M$ 个序列。$z_i$ 是观测特征，$z_i^g$ 是已合成特征。生成器 $G_i$ 接收转移提示 $p_i$ 和下表拼接对，输出 $z_j^g$。$\epsilon$ 为标准高斯噪声。

| 序列 $i$ 可用 | 已生成 $z_i^g$ | 拼接对 |
|---|---|---|
| 是 | 否 | $z_i,\ z_i+\epsilon$ |
| 是 | 是 | $z_i,\ z_i^g$ |
| 否 | 是 | $z_i^g,\ z_i^g+\epsilon$ |

**分割监督。** 论文先在完整输入上以 MSE 预训练生成器 50 个 epoch，再随机缺失序列训练分割。注意力产生的模态向量 $v_i$ 与自身加噪版本配正对，同一患者其余模态为负对。以下将式（10）–（14）的负样本集合改写为索引，$\tau$ 为温度，$z_{\mathrm{cls},i}$ 预测序列编号。

$$
v_i^+=v_i+\epsilon,\qquad
L_c=-\frac1M\sum_{i=0}^{M-1}
\log\frac{\exp(v_i^\top v_i^+/\tau)}
{\exp(v_i^\top v_i^+/\tau)+\sum_{j\ne i}\exp(v_i^\top v_j/\tau)}.
$$

$$
L_{\mathrm{con}}=\frac1M\sum_{i=0}^{M-1}\mathrm{CE}(z_{\mathrm{cls},i},i),\qquad
L_{\mathrm{total}}=L_{\mathrm{Dice}}+L_{\mathrm{CE,seg}}+0.1L_c+0.1L_{\mathrm{con}}.
$$

只观测到一个模态时，合成特征仍参与 $M$ 项平均。Algorithm 1 以总损失反传至编码器和解码器。实验涵盖 BraTS 2018、BreastTS、ProstateZS。

**作者实现。** 入口用命令行参数覆盖两项系数，默认均为 0.1。训练器先对已掩码输入的编码分块计算 `spec_info_vector` 和 `spec_logtis_cat`，随后才执行循环合成，因此对比项和序列分类项使用的是合成前的编码结果。循环合成结果仅在 detach 后拼接到解码器输入，分割梯度在该处截断，单独的重建项仍更新生成器。公开实现还在拼接四路时直接取每个合成结果的第一个输出，因而依赖该实现的单输出假设。主网与生成器分别清梯度，共用一次反传后分别更新。[入口](https://github.com/comphsh/CLRS/blob/c36d617cdf5aff3c62f0299282a80c1cf77f6cce/train.py#L20-L25) · [调用](https://github.com/comphsh/CLRS/blob/c36d617cdf5aff3c62f0299282a80c1cf77f6cce/train.py#L228-L263) · [编码与循环顺序](https://github.com/comphsh/CLRS/blob/c36d617cdf5aff3c62f0299282a80c1cf77f6cce/networks/model.py#L509-L546) · [损失与更新](https://github.com/comphsh/CLRS/blob/c36d617cdf5aff3c62f0299282a80c1cf77f6cce/segmentor/model_trainer.py#L184-L267)

实现对 $v_i$ 和所有 $v_j+\epsilon_j$ 分别归一化后构造相似度矩阵，温度为 0.05，行内对角线作正对。因此负样本也经过扰动。分割交叉熵使用 BCE 模式。循环合成函数以算术平均合并输入，首步将输入截断梯度，后续步骤保留上一步生成结果的计算图，各步 MSE 的目标均 detach。[向量堆叠](https://github.com/comphsh/CLRS/blob/c36d617cdf5aff3c62f0299282a80c1cf77f6cce/networks/model.py#L528-L546) · [生成与对比归约](https://github.com/comphsh/CLRS/blob/c36d617cdf5aff3c62f0299282a80c1cf77f6cce/segmentor/model_trainer.py#L390-L449)

## MUST

*MUST: Modality-Specific Representation-Aware Transformer for Diffusion-Enhanced Survival Prediction with Missing Modality*，CVPR 2026。下列式号按预印本第 4–5 页。[会议入口](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_MUST_Modality-Specific_Representation-Aware_Transformer_for_Diffusion-Enhanced_Survival_Prediction_with_Missing_CVPR_2026_paper.html) · [arXiv v1](https://arxiv.org/pdf/2603.26071v1)

病理 $P$ 与组学 $G$ 各产生 256 维全局向量 $g_m$。式（12）先将各自的 $g_m$ 拼接高斯噪声，两个单模态生存负对数似然相加预热 30 个 epoch，噪声标准差为 0.1。随后以秩 64 的共享子空间分解特征，再训练 30 个 epoch。

令 $a=\hat c_{P\leftarrow G}$、$b=\hat c_{G\leftarrow P}$ 为双向注意力经共享投影的输出，$u_m$ 在下式简记投到补空间后的 $\hat u_m$。按式（13）–（16）及 §4.1 代入权重，注意重建与正交项的配对方向。

$$
\begin{aligned}
L_{\mathrm{dec}}&=\|g_P-(u_P+b)\|_2^2+\|g_G-(u_G+a)\|_2^2,\\
L_{\mathrm{orth}}&=|\cos(u_P,u_G)|+|\cos(u_P,a)|+|\cos(u_G,b)|,\\
L_{\mathrm{main}}&=L_{\mathrm{surv}}+L_{\mathrm{dec}}+\|a-b\|_2^2+0.5L_{\mathrm{orth}}.
\end{aligned}
$$

主网收敛后冻结全部主网参数。式（19）以目标私有分量为 $z_0$，对加噪后的 $z_t$ 预测噪声。条件由共享表示和目标模态的已学习类别标记拼接，更新去噪器 $\theta$。

$$
L_{\mathrm{LDM}}=\mathbb E_{t,z_0,\epsilon}
\left[\|\epsilon-\epsilon_\theta(z_t,t,[\hat c;\mathrm{CLS}_u])\|_2^2\right].
$$

式（20）–（22）仅有病理时，用 $g_P-u_P$ 估计共享部分，条件采样缺失的组学私有分量。反向缺失时对称处理。五个 TCGA 队列的实验采用 50 步 DDIM，每例采样 5 次，先平均特征再送入风险头。式（8）写 $P_\cap=B_\cap B_\cap^\top$ 并要求幂等，满列秩时需 $B_\cap^\top B_\cap=I$。项目页所列提交只有展示材料，正交化实现待核。[项目记录](https://github.com/KyleKWKim/MUST/blob/c5a8cdb7ab89a2f7b6a3ccc722817519f0f9de73/README.md#L36-L40)

## PLOT

*Progressive Distillation With Optimal Transport for Federated Incomplete Multi-Modal Learning of Brain Tumor Segmentation*，IEEE JBHI 29(5), 3159–3170，2025 年 5 月。[期刊版](https://doi.org/10.1109/JBHI.2025.3525854)

**客户端蒸馏。** 第 3161–3162 页。$K$ 个客户端各用本地分割掩码训练接收不同数量 MRI 序列的教师。例如四序列中随机缺一时，由三序列教师提供指导。学生训练时将随机缺失的序列置零。式（1）–（5）分别按特征相似度和预测差异调权，记 $s_i=\langle\|v^S\|_2,\|v_i^T\|_2\rangle$（沿用原式）、$d_i=\mathrm{KL}(p^S,p_i^T)$，$\sigma$ 为 sigmoid。

$$
w_i^f=\begin{cases}
1 & s_i\le\eta_1,\\
(1-s_i)/(1-\eta_1) & s_i>\eta_1,
\end{cases}
\qquad
w_i^p=\begin{cases}
1 & d_i\le\eta_2,\\
(1-\sigma(d_i))/(1-\eta_2) & d_i>\eta_2.
\end{cases}
$$

$$
L_{\mathrm{KD}}=
\sum_{i=1}^M w_i^f\|v^S-v_i^T\|_2^2
+\sum_{i=1}^K w_i^p\mathrm{KL}(p_i^S,p_i^T).
$$

**原文疑点。** 正文把尖括号定义为特征余弦，若按字面先取两个非零标量范数再算余弦，结果恒为 1，特征权重会归零。式（4）预测分支求和到客户端数 $K$，式（2）及本地教师定义均用 $M$。式（3）比较原始 KL，只有超阈值分支的分子应用 sigmoid。图 4 附近讨论了 $\sigma(\eta_2)$，并报告阈值 0.5、0.3。按原式代入 $d_i=\eta_2=0.3$ 时权重为 1，从右侧趋近时约为 0.608。阈值尺度、求和范围以及权重是否参与反传均待源码核实。

**早期正则与聚合。** 第 3163–3164 页。式（6）的印刷形式为

$$
L_{\mathrm{MR}}^i=-\sum_{j\ne i}^{K}(\gamma_i-\gamma_j)^2+(\beta_i-\beta_j)^2.
$$

作者描述为训练早期拉开客户端间两种 BN 参数的距离。原式缺少包住两项的括号，若按该描述实现，应将两项之和同置于负求和下，这一解释待核。式（11）的本地目标为

$$
L=L_{\mathrm{Dice}}+L_{\mathrm{CE}}+\lambda_1L_{\mathrm{MR}}+\lambda_2L_{\mathrm{KD}},
\qquad(\lambda_1,\lambda_2)=(1,0.5).
$$

Algorithm 1 在服务端按 Fisher 信息选锚点，按客户端相似度排序，用匈牙利算法匹配层内卷积核。式（10）对匹配后的 $K$ 组参数等权平均，回传全局模型更新本地学生。BraTS 2021 实验每轮本地训练 2 个 epoch，共同步 200 轮，推理用全局学生。教师冻结策略和早期正则的停止轮次待核。

## AGMD

*Anatomical Graph-based Multilevel Distillation for Robust Alzheimer’s Disease Diagnosis with Missing Modalities*，MICCAI 2025，DOI `10.1007/978-3-032-04984-1_8`。[会议页](https://papers.miccai.org/miccai-2025/0063-Paper3438.html) · [会议稿](https://papers.miccai.org/miccai-2025/paper/3438_paper.pdf)

第 4、6 页图 1 及式（2）、（7）–（10）。ADNI 的 269 名受试者分为四组。教师接收配准的 MRI 与 FDG-PET，学生仅接收同一人的 MRI。$F$ 表示局部特征，$H$ 的行对应脑区图节点，$G$ 为图融合后的全局向量。以 $T,S$ 指教师和学生，按原式展开三项蒸馏。

$$
\begin{aligned}
L_{\mathrm{shallow}}&=\sum_{l=1}^K\alpha_l\|F^l_{\mathrm{fused}}-F^l_S\|_2^2,\\
L_{\mathrm{graph}}&=\sum_l\beta_l\|H^l_T-H^l_S\|_F^2,\\
L_{\mathrm{global}}&=1-\cos(G_T,G_S).
\end{aligned}
$$

教师对 $C$ 类的预测概率 $p$ 决定每个样本的蒸馏强度，学生始终接收真值交叉熵。教师预测均匀时 $w=0$，集中到单类时 $w=1$。

$$
w=1+\frac{\sum_{c=1}^C p_c\log p_c}{\log C},\qquad
L_{\mathrm{total}}=L_{\mathrm{CE}}+w(L_{\mathrm{shallow}}+L_{\mathrm{graph}}+L_{\mathrm{global}}).
$$

**作者实现。** 学生训练时教师处于 eval 和 no_grad，mode 为 0 时仅用学生分类损失，否则加入蒸馏字典各项之和。固定提交的 `main.py` 没有注册 `discriminate_distill` 参数，直接按默认命令行启动时会在学生分支读取该属性并触发 `AttributeError`。因此下列学生更新路径仅适用于直接调用 `train_student` 或补全该参数后的运行。每批清梯度，由 GradScaler 反传并更新学生优化器。蒸馏 KL 采用教师到学生方向，并在 batchmean 归约后乘样本权重。[入口](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/main.py#L11-L30) · [学生分支](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/main.py#L52-L54) · [训练](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/train_test.py#L25-L62) · [更新](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/train_test.py#L430-L433)

启用加权时，mid、deep 由空间平均后的通道分布计算熵，图和全局项共用全局特征熵权。另有分布 KL，其权重按教师最大类概率与标签值的绝对差截断后取补数。默认 MSE 已归约后才乘权重，全局项也是余弦距离均值乘权重均值。以两例距离 $(0,2)$、权重 $(1,0)$ 为例，均值相乘为 0.5，逐例加权再平均为 0。该差异会改变低置信样本的实际贡献。[权重](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/model.py#L356-L368) · [蒸馏分支](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/train_test.py#L25-L57) · [归约](https://github.com/LiuFei-AHU/AGMD/blob/dc676d96711584710c98b8bbfdaed29bb7d65721/train_test.py#L382-L392)

## CPSC

*Multimodal Learning on Low-Quality Data with Conformal Predictive Self-Calibration*，CVPR 2026。式号按预印本第 4–5 页。六个通用数据集覆盖模态失衡与合成噪声，医学场景待验证。[会议入口](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Multimodal_Learning_on_Low-Quality_Data_with_Conformal_Predictive_Self-Calibration_CVPR_2026_paper.html) · [arXiv v1](https://arxiv.org/pdf/2605.03820v1)

**训练期特征选择。** 模态 $m$ 的表示 $h^m$ 经投影、ReLU 后切成 $n$ 个分量 $c_k^m$。式（7）以特征 softmax 分布 $P$ 约束各分量接近原表示并拉开分量间距离。第二项遍历有序异索引对，§4.1 给出 $\lambda_1=0.8,\lambda_2=0.2$。

$$
L_{\mathrm{div}}^m=
\frac{\lambda_1}{n}\sum_{k=1}^n D_{\mathrm{KL}}(P(h^m)\|P(c_k^m))
-\frac{\lambda_2}{n(n-1)}\sum_{i\ne j}D_{\mathrm{KL}}(P(c_i^m)\|P(c_j^m)).
$$

式（9）–（12）以单模态分类器的类别概率构造集合 $C(c)=\{y:1-p(y\mid c)\le\hat q_t\}$，按非一致性分数升序排名。真值 $y$ 落在集合内时，可靠度为 $1-\mathrm{rank}(y,C(c))/|C(c)|$，集合外取零。每模态取最高的 $K$ 个分量平均为 $\tilde h^m$。主目标为融合分类交叉熵加 $\sum_m L_{\mathrm{div}}^m$。

**梯度校准。** 式（14）改用融合预测类别 $y'$ 在各单模态 $C(\tilde h^m)$ 中的排名计算 $\rho^m$。单模态交叉熵仍以真值为目标。式（15）补出样本下标后为

$$
\nabla_\theta L_{\mathrm{GSC}}^m=
\frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}
(a\rho_i^m+b)\nabla_\theta L_{\mathrm{CE}}^m(\hat y_i^m,y_i).
$$

Algorithm 1 将校准梯度加到主梯度上更新模型，再按式（16）–（17）对 $N$ 个校准样本重算真值分数 $1-p_\theta(y_i\mid x_i)$，取 $\lceil(N+1)(1-\alpha)\rceil/N$ 分位数供下一轮使用。测试跳过分解与筛选。式（11）未指定排名从 0 还是 1 起算，单元素集合对此尤其敏感。

**作者实现，限 CREMA-D。** 校准模型和两个阈值就绪且 epoch 索引至少为 70 时，从每模态十个变体中按零基排名倒数 $1/(1+\mathrm{rank})$ 取前三个平均，集合外给零。变体对取 $i<j$，先计算原始变体损失，再按变体匹配范数筛选；启用筛选时，输入为 $0.95$ 的原特征与 $0.05$ 的选中变体混合。代码中的 `js_divergence` 以 $m=(p+q)/2$ 为目标，实际计算单对量

$$
R(p,q)=\frac{1}{2}\left[D_{\mathrm{KL}}(m\|p)+D_{\mathrm{KL}}(m\|q)\right],
$$

而不是标准 JS 的 $D_{\mathrm{KL}}(p\|m)$ 与 $D_{\mathrm{KL}}(q\|m)$。令 $h^a$ 为模态 $a$ 的原特征，$c_i^a$ 为范数匹配和残差混合前的第 $i$ 个变体，$n=10$，则源码的完整变体项为

$$
L_{\mathrm{ib}}=
\sum_{a\in\{\mathrm{audio},\mathrm{video}\}}
\left[
\frac{0.8}{n}\sum_{i=1}^{n}R(c_i^a,h^a)
-\frac{0.2}{\binom n2}\sum_{i<j}R(c_i^a,c_j^a)
\right].
$$

其中 $p=P(x),q=P(y)$，每个 $R$ 按批均值归约；$i<j$ 的 45 个无序对与按 90 个有序异索引对平均等价。训练目标实际为 $2[0.8L_{\mathrm{mm}}+0.2(L_a+L_v)+L_{\mathrm{alignment}}+L_{\mathrm{ib}}]$，融合分类使用两个单模态输出均值。[散度](https://github.com/XunCHN/CPSC/blob/bd92f20751d75a0f8169d1277c0324529784a910/CPSC_CREMAD/model/AudioVideo.py#L80-L126) · [变体前向](https://github.com/XunCHN/CPSC/blob/bd92f20751d75a0f8169d1277c0324529784a910/CPSC_CREMAD/model/AudioVideo.py#L151-L214) · [筛选与目标](https://github.com/XunCHN/CPSC/blob/bd92f20751d75a0f8169d1277c0324529784a910/CPSC_CREMAD/CPSC_cremad.py#L135-L233)

实现中的变体生成网络不是论文文字的“投影、ReLU、切分”直译：`AudioVideo.py:18–44,136–141` 的两路独立 MLP 均为 $512\rightarrow1024\rightarrow5120$，仅中间层使用 ReLU，末层直接 reshape 为 $10\times512$，没有在末层再施加 ReLU。校准默认从训练集随机留出 16 条，$\alpha=0.2$，排序后取零基索引 13，即第 14 个顺序统计量。

梯度校准处两个分类头均接收 selected_audio，集合阈值取音频侧，存在输入误用疑点。反传后，两编码器梯度共乘 $0.6\bar\rho+0.6$，其中 $\bar\rho$ 是全批融合可靠度均值，分类头跳过缩放。优化器随后更新，每轮同步校准模型并在验证加载器重算阈值。此路径与式（15）的逐样本、逐模态加权有差异。[梯度处理](https://github.com/XunCHN/CPSC/blob/bd92f20751d75a0f8169d1277c0324529784a910/CPSC_CREMAD/CPSC_cremad.py#L235-L286) · [训练入口](https://github.com/XunCHN/CPSC/blob/bd92f20751d75a0f8169d1277c0324529784a910/CPSC_CREMAD/CPSC_cremad.py#L437-L462)
