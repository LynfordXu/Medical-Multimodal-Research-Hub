# Alignment 方法记录

[方法索引](../alignment.md) · 下文的代码结论来自固定提交的静态阅读，实验复现待核。

## FALCON

*FALCON: False-Negative Aware Learning of Contrastive Negatives in Vision-Language Alignment*，[CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_FALCON_False-Negative_Aware_Learning_of_Contrastive_Negatives_in_Vision-Language_Alignment_CVPR_2026_paper.html)。沿用 [CVPR 记录](cvpr26.md#856--falcon) 所读的 [arXiv v1 第 6 页](https://arxiv.org/pdf/2505.11192v1#page=6)，该版题名末词为 Pretraining。

§3.3 的奖励定义与算法 1–2 中，策略 $\pi_\phi$ 根据候选相似度分布选择难度分位数组批。匹配分支从批内选择最相似的错配项。设 $\theta_k$ 为第 $k$ 步图文模型参数，模型和采样器分别优化

$$
L_{\rm VLP}=L_{\rm ITC}+L_{\rm ITM}+L_{\rm MLM},\qquad
\max_\phi\mathbb E_{\pi_\phi}[\Delta_k],\quad
\Delta_k=L_{\rm MLM}(\theta_k)-L_{\rm MLM}(\theta_{k+1}).
$$

前后用同一掩码测量下降量。算法 2 第 6–8 步才落到模型和策略更新，正式版算法编号仍以本轮所读 arXiv v1 为准。[训练入口与更新](https://github.com/ku-dmlab/FALCON/blob/5fefc552e87ff6ed023bf170dc45d152b136f7d7/Pretrain.py#L166-L309) 显示默认首轮预热，分组时每逢 $i$ 为 10 的倍数才重算策略并更新，间隔步使用缓存分布重采样。源码的 $L_{\rm ita}$ 还含 $0.2$ 倍双向一致性项，ITM 对角项清零后取 top-1。[一致性与 ITM](https://github.com/ku-dmlab/FALCON/blob/5fefc552e87ff6ed023bf170dc45d152b136f7d7/models/model_pretrain_FALCON.py#L87-L130) 将入选索引的对数概率相加，乘以 $-\Delta_k$ 后最小化。若下降量为零，该动作对策略的奖励梯度也为零。

## 多视图高阶对齐

*Multi-View Chest X-Ray Vision-Language Pre-Training via Semantic-Aware Masked Language Modeling and High-Order Alignment*，[IEEE TMI 45(8), 2026](https://doi.org/10.1109/TMI.2026.3700856)，期刊版第 4410–4412 页。正位 $F$、侧位 $L$ 共用报告 $T$。在 MIMIC-CXR 2.0.0 上联合预训练。

- **掩码预测**。式（2）–（7）用视图内与图文注意力的平均分选取图块，聚合后辅助预测报告中被掩盖的词。论文给出的实体和其余词掩码率为 75% 和 65%。式（7）对掩码位置和词表求和，除以 $|H||I|$。词表大小在该式的归约因子中写作 $|I|$，在 softmax 分母中写作 $|V|$。
- **视图内的局部索引**。式（8）–（10）用报告同一位置 $j$ 查询两张图，得到 $f_{i,j},l_{i,j}$。在同一检查 $i$ 的 $M$ 个查询位置中做双向对比，正例位置相同，按 $2NM$ 归约。
- **全局对应**。式（11）–（15）将同次检查的图文视为正例，分母遍历批内 $B$ 个候选。正位和侧位各自对报告的双向损失取平均，再加上两视图拼接投影后与报告的双向损失。原文对样本求和上界记 $N$，归约因子为 $1/(2N)$。论文报告约 24 万对中约 12 万对有双视图。实现对缺侧位样本以 $10^{-8}$ 特征补齐并返回 `valid_mask`，但后续原型、全局和局部损失未按该掩码筛除，因此混批时缺侧位样本仍进入这些计算，实际训练清单待核。

设 $g_i^v$ 为视图 $v$ 的全局特征，$o_j$ 为共享原型。对报告全局特征做 Sinkhorn–Knopp 分配得到 $c_i$。式（16）–（17）合写为

$$
p_{v,i}^{(j)}=
\frac{\exp(\operatorname{sim}(g_i^v,o_j)/\tau_4)}
{\sum_{j'}\exp(\operatorname{sim}(g_i^v,o_{j'})/\tau_4)},\qquad v\in\{F,L\}.
$$

式（18）按印刷符号保留。式（19）的四个系数在实验中均为 1。

$$
L_{\rm PROTO}=\frac{1}{2N}\sum_{i=1}^N\sum_{j=1}^J
(c_i^{(j)}\log p_{F,i}^{(j)}+c_i^{(j)}\log p_{L,i}^{(j)}).
\tag{18}
$$

$$
L=\lambda_1 L_{\rm MLM}+\lambda_2 L_{\rm FL}
+\lambda_3\left[\tfrac12(L_{FT}+L_{LT})+L_{(F,L)T}\right]
+\lambda_4 L_{\rm PROTO}.
\tag{15,19}
$$

**符号与更新**。若报告只指向一个原型，最小化印刷式（18）会压低两视图对该原型的概率。[作者前向](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/build.py#L227-L291) 实际取负，在无梯度区生成报告分配码，梯度沿两视图概率回到图像分支及原型层。[原型配置](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/build.py#L72-L76) 为 500 个原型、3 次迭代、分配尺度 0.07、预测温度 0.1。论文 §IV-A 列出 $\tau_1=\tau_2=0.1,\tau_3=0.07$，源码三个全局对比调用共用同一缩放量。局部默认温度由 `options.py` 与 `build.py` 设为 0.07，三种全局调用为 0.1，和论文的局部 0.1、单视图全局 0.1、拼接全局 0.07 不同。[温度默认值](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/options.py#L19-L20)。

[默认开关](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/options.py#L35-L40) 同时启用四项。[数据集](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/data/dataset.py#L271-L319) 在整段无实体时将普通词掩码率调为 70%，[MLM 实现](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/new_objectives.py#L6-L10) 用忽略标签 0 的平均交叉熵，省去论文的词表除数。[训练入口](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/train.py#L91-L104) 调用[训练循环](https://github.com/sajiutea/F-L/blob/90638bcb85fbc960c3e49090f1c2a54ab30509c5/F-L/processor.py#L48-L72)，每批清梯度后将四项相加，一次反传并更新。

## ERN

*Bridging the Modality Gap in Medical Vision-Language Models: A Hybrid Contrastive-Optimal Transport Framework for Enhanced Cross-Modal Alignment*，[IEEE JBHI 2026](https://doi.org/10.1109/JBHI.2026.3683892)，作者录用稿第 4–8 页。图 1 与式（2）–（3）冻结 BiomedCLIP，对 $N$ 对图文的预计算嵌入 $x_k$ 使用共享残差 MLP，更新 Embedding Refinement Network 的参数 $\varphi$，令 $z_k=\varphi(x_k)/\|\varphi(x_k)\|_2$。实验使用 MIMIC-CXR 和 CheXpert。

以 $Y_i$ 表示样本阳性诊断集合，$m_i$ 表示模态。式（5）–（7）用集合记号整理如下，$s_{ij}$ 为余弦相似度。

$$
\begin{aligned}
\mathcal P(i)&=\{j\ne i:Y_i\cap Y_j\ne\varnothing\},\\
\mathcal N(i)&=\{k:m_k=m_i,\ Y_i\cap Y_k=\varnothing\},\\
\mathcal C(i)&=\mathcal P(i)\cup\mathcal N(i),\\
L_{\rm contrastive}&=-\sum_{i=1}^{2N}\frac1{|\mathcal P(i)|}
\sum_{j\in\mathcal P(i)}\log
\frac{\exp(s_{ij}/\tau)}{\sum_{k\in\mathcal C(i)}\exp(s_{ik}/\tau)}.
\end{aligned}
$$

同诊断的另一张影像也可成为正例。无交集的异模态样本从分母排除。原式在正例内取平均、对锚点求和。若锚点无阳性诊断，则正例集合为空，式（6）甚至可纳入自身，空集处理待核。

式（8）–（12）按批内病种分别构建图像与报告的经验分布 $P,Q$，约束 $\sum_j\pi_{ij}=P_i,\sum_i\pi_{ij}=Q_j$。下式以 $c$ 标注病种，横线表示对批内病种取算术平均，按第 6 页文字展开式（23）。

$$
L_{{\rm OT},c}=\min_{\pi\in\Pi(P_c,Q_c)}
\left[\sum_{i,j}\|z_i-z_j\|_2^2\pi_{ij}+\epsilon H(\pi)\right],
\qquad H(\pi)=-\sum_{i,j}\pi_{ij}\log\pi_{ij}.
$$

$$
L_{\rm total}=\alpha L_{\rm contrastive}+\beta\overline{L_{{\rm OT},c}}.
\tag{23}
$$

**熵符号待核**。按式（9）的正熵定义，最小化 $+\epsilon H$ 偏向低熵计划。两侧各两个等权点、代价全相等时，对角计划熵为 $\log 2$，均匀计划熵为 $\log 4$，式（10）的指数核经边际缩放却给出均匀计划。实验段报告使用 GeomLoss，批大小 64，正负比 1:1，$\alpha=1,\beta=0.5,\tau=0.07,\epsilon=0.5$。实际熵符号和库调用参数仍需作者实现确认。

## CALM

*CALM: Interpretable Cross-Modal Alignment for Biomarker Discovery from Unpaired Data*，[MICCAI 2026](https://doi.org/10.1007/978-3-032-38079-1_6)。沿用 [MICCAI 记录](miccai26.md#1904--calm) 的[会议版第 4–5 页](https://papers.miccai.org/miccai-2026/paper/2961_paper.pdf#page=4)。

第二阶段把不同人群的脑影像和遗传表示展平到相同维数，按诊断类 $c$ 匹配核特征均值 $\mu_{I,c},\mu_{G,c}$。$P(i)$ 是排除锚点后的**跨模态**同类候选集合，$q_{ip}$ 是排除自身、以温度 0.07 归一化的相似度概率。论文式（4）把两模态混合，锚点外的同模态样本也可参与。式（2）–（5）代入权重后为

$$
L=5\sum_c\|\mu_{I,c}-\mu_{G,c}\|_{\mathcal H}^2
-5\sum_i\frac{1}{|P(i)|}\sum_{p\in P(i)}\log q_{ip}
+0.01 L_{\rm orth},
\qquad
L_{\rm orth}=\|W_IW_I^\top-I\|_F^2+\|W_GW_G^\top-I\|_F^2.
$$

[联合损失入口](https://github.com/jueqiw/CALM/blob/9b053c6b8445555bea888266c6b005cde6bff594/code/main.py#L585-L638) 的 [MMD 分支](https://github.com/jueqiw/CALM/blob/9b053c6b8445555bea888266c6b005cde6bff594/code/models/losses.py#L109-L114) 对传入整批计算方差标准化统计量，分支内省去按类拆分。[对比分支](https://github.com/jueqiw/CALM/blob/9b053c6b8445555bea888266c6b005cde6bff594/code/models/losses.py#L187-L247) 分别传入两模态，只构造影像乘遗传转置的相似度矩阵，对两方向有正例的锚点取平均；同类样本只存在于本模态时，源码会跳过而论文仍有正例。脚本的正交项用逐元素均方实现，投影维数 $d=6$ 时每项为纸面 Frobenius 平方的 $1/36$。脚本还以权重 1 加入两项分类 BCE，重建默认关闭，两个 AdamW 分别更新可训练影像参数以及遗传网络和投影器。多正例时，论文会单独惩罚概率很低的正例，源码合并后只约束正例总概率。训练在 ABIDE 脑影像与 SSC 遗传样本上进行，198 人配对 ACE 用于平均分类概率预测，未测个体配对准确度。

## AMVLM

*AMVLM: Alignment-Multiplicity Aware Vision-Language Model for Semi-Supervised Medical Image Segmentation*，[IEEE TMI 44(11), 2025](https://doi.org/10.1109/TMI.2025.3573018)，期刊版第 4312–4315 页。实验涉及 QaTa-COV19、BM-Seg、MoNuSeg 和 MRSpineSeg。

**预训练**。在每个图文对内，用图块查询词得到对应的加权词向量，反向也用词查询图块。PDT 为局部表示输出均值和方差。式（6）–（7）对一组待比较表示 $V,T$ 的余弦相似度 $s$ 作如下修正，$a,\lambda>0$。

$$
\begin{aligned}
D_{2W}&=\|\mu_v-\mu_t\|_2^2+\|\sigma_v-\sigma_t\|_2^2,\\
D_u&=aD_{2W}+b,\qquad D_s=\|V-T\|_2,\\
\widehat D_u&=\exp(-\lambda D_u/D_s),\qquad
\widehat s=1-(1-s)\widehat D_u .
\end{aligned}
$$

当 $D_s>0$ 且 $s<1$，比值从零增大时 $\widehat s$ 从 $s$ 趋近 1。式（10）末行写成正比，前面的指数式只保证上述单调关系。$D_s=0$ 时的处理待核。式（8）用 $\widehat s/\tau$ 在局部匹配矩阵的行、列上分别做对角正例对比。原式外层位置上界为 $S$，系数为 $-1/(2BS)$，两个分母上界分别为 $P,S$，按相同位置集实现时需核对 $P=S$。固定提交按同轴 `stack` 直接形成 $B\times N\times N\times D$ 再沿最后一维求和，门控轴向行为见“作者实现”段；这不是先均值再广播，也不等于对每个候选重新计算 PDT 统计量。代码的 $p_1$ 出现在分母，$p_1=0$ 时未见稳定项时校正因子会产生除零，后续 sigmoid 与交叉熵可能为 NaN，不能把它视为有限的温度或相似度值。

式（9）、（13）及其后文字将两方向的跨模态监督与模态内粗细粒度对比结合。模态内分别比较原始 CLS 与增强 CLS、增强局部表示，图像和文本侧取平均。代入实验权重得

$$
L_{\rm AMVLM}
=\tfrac12(L^{\rm CSS}_{V2T}+L^{\rm CSS}_{T2V})
+0.3\cdot\tfrac12(L^{\rm ICL}_{V2V}+L^{\rm ICL}_{T2T}).
$$

**半监督分割**。式（14）用文本引导的图像表示和文本 CLS 做批内双向对比，得到 $L_{tg}$。学生接受有标签的真值与无标签的三种逐像素监督。教师用学生参数的指数移动平均更新。式（16）中合并目标按印刷位置写为

$$
y^{\rm merge}_{u_{n,m}}
=\sigma\!\left(y^{\rm pseudo}_{u_{n,m}}\kappa+y^{\rm text}_{u_{n,m}}\right),
\qquad \kappa=\operatorname{sim}(t_{\rm cls},v_{\rm dense}).
$$

$\kappa$ 在公式中乘教师伪标签，正文却称它调节文本掩码。令 $\kappa=0$，印刷式仍保留文本项。式（16）、（18）还在称为交叉熵的 $\ell_{ce}$ 均值前写负号，采用正值交叉熵时须核对符号。式（17）、（19）代入实验权重为

$$
L_{\rm SSMIS}=L_{\rm sup}+L_{tg}
+0.5L^{\rm pseudo}_{\rm semi}
+0.5L^{\rm text}_{\rm semi}
+L^{\rm merge}_{\rm semi}.
$$

推理仅运行学生网络。

**作者实现**。[固定提交的 code.zip](https://github.com/QingtaoPan/AMVLM/blob/37d742a1dae8a8336d300b5bd7dbfd1d8f3abe73/code.zip) 以压缩包发布，下列行号指包内文件。

- VLM-pretrain/my_model.py 第 15–28、180–258 行用均值差平方和 $p_1$、第二分支输出差平方和 $p_2$ 计算 $g=\operatorname{sigmoid}((p_1+p_2)/p_1)$，替代论文的指数门控因子 $h$。令 $s$ 为原始相似度，$\tau$ 为温度参数。论文的 logit 是 $[1-(1-s)h]/\tau$，源码则先把点积除以 $\tau$，再用 $1-(1-s/\tau)g$ 修正。源码减论文的完整差值为

$$
\left[1-(1-s/\tau)g\right]-\frac{1-(1-s)h}{\tau}
=(1-g)\left(1-\frac1\tau\right)
+(h-g)\frac{1-s}{\tau}.
$$

当 $h=g$ 或 $s=1$ 时，第二项 $(h-g)(1-s)/\tau$ 为零；一般情况下还包含该项，不能把局部特例写成完整差异。固定提交的 `my_model.py:19–28,191,198–217` 不是先均值再广播：两组同轴张量先分别 `stack`，中间形状为 $\mathbb R^{B\times N\times N\times D}$，沿最后一维求平方和后直接得到 $p_1,p_2\in\mathbb R^{B\times N\times N}$。正向固定 $j$、改变 $i$ 时门控不变，因此两行使用同一个候选权重向量，但行内两个候选仍可不同；反向计算先转置该矩阵，第一行所有列共享一个标量，第二行所有列共享另一个标量。若 $p_1=0,p_2>0$，比值趋于正无穷，sigmoid 饱和到 1；若二者均为 0，则为 $0/0$，两种边界的梯度稳定性都不能由有限 logit 推断。`word_sim` 与门控矩阵的逐对对应取决于该转置方向，不能仅凭变量名推断。局部双向交叉熵另乘注意力权重，注意力权重来源已脱离计算图，权重只缩放交叉熵而不把梯度传回注意力分支。`loss_intra` 的全局项比较增强图像与增强文本的 CLS 分布，局部项才按模态分别计算。train_model.py 第 8、15、92–106 行的复杂度统计调用 `profile(model_novel, inputs=(input, text))` 少传了 `image_aug`，而 `my_model.py:129` 的 `forward(self, image, image_aug, texts)` 要求三个必填参数；按所查 THOP 调用约定会在训练循环前报告缺少 `texts`（未据此推断作者实际实验一定失败）。训练循环的三参数调用通过检查。train_model.py 第 116、147 行和 train_one_epoch.py 第 96–128 行使用 Adam，实际反传目标为 `loss_ori + 0.5*loss_global + 0.1*loss_local + 0.1*loss_intra`，其中 `loss_global` 汇总图块和词的局部对齐。`my_model.py:264–294` 的 `loss_local` 先对每个位置取批内默认均值 CE，再乘批内权重向量后汇总；权重未 `detach`，因此该路径会向权重计算分支传递梯度。两样本 CE 为 1、3 且权重为 1、0 时，源码的“均值 CE × 均值权重”为 1，不是逐例加权后再平均得到的 0.5。`my_model.py:101,124–127,155–169,323–334` 还以 0.995 动量更新两套辅助编码器；文本侧仍传入同一 `texts`，两种注意力输出共享 `text_gau_encoder_atten`，增强文本复用 `text_gau_encoder`，不能按变量名拆成独立文本分支。

取 $s=0.2,\tau=0.5,h=0.7,g=0.8$（代数示例；源码在 $p_1>0,p_2\geq0$ 时有 $g\geq\operatorname{sigmoid}(1)\approx0.73106$）时，论文 logit 为 $0.88$，源码 logit 为 $0.52$，差值 $-0.36$；上式两项分别为 $(1-0.8)(1-2)=-0.20$ 与 $(0.7-0.8)(0.8)/0.5=-0.16$，和为 $-0.36$。按源码的同轴 `stack`，$\mu_1=(0,2),\mu_2=(1,5)$ 产生正向 $p_1=[[1,9],[1,9]]$；转置后反向第一行变为 `[1,1]`。逐对平方距离若按常规配对则为 `[[1,25],[1,9]]`，因此转置方向会改变候选的相对门控，不能把正向矩阵概括成“先均值后广播”。
- `SSMIS/TextMask_generation.py:86–93,127–142,145–169,172–176` 调用 `apply_pamr` 并把结果保存到 `self.mask`，但函数返回输入的原始 `mask`；后续 `kp_branch` 实际接收初始 `soft_mask`，按 0.3 倍 KP 掩码与 0.7 倍初始掩码混合后再插值、跨文本平均和激活。`train_SSL.py:143–149,181`、`train_SSL_one_epoch.py:47–50,79–110` 的文本引导损失也使用初始软掩码。因此该提交计算了 PAMR 结果，但返回路径未将其直接送入后续监督；复现时不能把 `self.mask` 当作实际伪标签。教师伪掩码与文本掩码随后逐元素相加再做 sigmoid，合并处省去显式 $\kappa$；再把有标签真值与合并后的无标签目标拼批，以等权 Dice 和 BCE 反传更新学生，并用学生参数做教师 EMA 更新。文本引导分支在另一段清梯度后单独以 $L_{tg}$ 反传，故该分支梯度不会由合并分割损失共享。教师掩码和文本掩码的逐元素相加依赖形状可广播，代码没有额外的形状检查或除零稳定项。

## CS-Aligner

*Distributional Vision-Language Alignment by Cauchy-Schwarz Divergence*，ICLR 2026。

InfoNCE 利用已知图文配对。另取图像特征集合 $X$ 和文本特征集合 $Y$，以 $\bar k(A,B)$ 表示两集合所有有序对的核值均值，同集合包含对角项。式 (8) 可写成

$$
\widehat D_{\rm CS}=\log\bar k(X,X)+\log\bar k(Y,Y)-2\log\bar k(X,Y).
$$

式 (6) 的理论目标为 $-I(X;Y)+\lambda D_{\rm CS}$，实践中以 InfoNCE 估计互信息下界。分布项允许两侧样本数不同。可用一个小测试理解两项的区别：固定图像顺序，打乱文本且保持原配对标签，核均值保持相同，配对损失通常会变化。

[原文 §3.1–3.2](https://openreview.net/pdf?id=UUAjF4xL0e)

**源码差异**　公开仓库提供了[散度与对比损失实现](https://github.com/ywzcode/CS-Aligner/blob/d7174e6aaf3a5d0f46bfb0a5835199441eecdd90/cs_aligner/losses.py#L14-L44)，[训练入口](https://github.com/ywzcode/CS-Aligner/blob/d7174e6aaf3a5d0f46bfb0a5835199441eecdd90/cs_aligner/lightning_module.py#L96-L112) 使用 $D_{CS}+aL_{InfoNCE}$。按构造函数默认值 $a=0.1$，相对权重等价于 $0.1(L_{InfoNCE}+10D_{CS})$。该仓库与论文作者的关系待核。

## CoNNS

*Concept-aware Negative Sampling for Multimodal Medical Representation Learning*，MICCAI 2026。下文公式取自 arXiv 预印本 2605.19374。

两位患者都没有气胸时，对应概念可形成跨患者正例。一人有、一人无时为负例。两人都有时，若位置或属性明确矛盾则作为困难负例，否则忽略。含未知状态的跨患者配对也忽略。

对一个锚点，令 $P$ 为正例集合，$V$ 为所有有效正负例，$u_k$ 为概念文本和对应视觉表示的余弦相似度。按 [arXiv 第 6 页式 (2)–(4)](https://arxiv.org/pdf/2605.19374#page=6)，两个方向均使用

$$
\ell=-\log\frac{\sum_{k\in P}\exp(u_k/\tau)}{\sum_{k\in V}\exp(u_k/\tau)+\epsilon}.
$$

多个正例在取对数前求和。文到图按行、图到文按列，分别对有正例的锚点取均值，最后将两个均值相加。可用三对样本检查实现：一正、一负、一忽略，三者分数均为零时忽略微小稳定项，单向损失为 $\log 2$。改变被忽略项的分数应保持结果相同。

**源码差异**　[作者实现](https://github.com/DopamineLcy/conns/blob/fd33a448029c24e0c59134462e8193a4829408fe/conns/loss.py#L390-L477) 对两个方向取平均，预印本式 (4) 将两项相加。两方向损失都等于 $\log 2$ 时，代码得到 $\log 2$，预印本得到 $2\log 2$。会议版公式待核。

[会议摘要](https://papers.miccai.org/miccai-2026/0189-Paper0377.html) · [会议列出的代码](https://github.com/DopamineLcy/conns)

## MCA-RG

*MCA-RG: Enhancing LLMs with Medical Concept Alignment for Radiology Report Generation*，MICCAI 2025。作者实现待核。

**解剖对比项（式 4）** 从另一张胸片取候选特征，相同解剖结构为正例，其他结构为负例。两侧都是概念引导的视觉特征。若只按论文的图文任务打标签，会把这一项误记成图文对比。

**病理与解剖匹配项（式 5）** 对实际存在的病变，计算病变和各解剖结构的余弦相似度，将负值截为零，再与关系标签逐项计算绝对误差并取平均。实现时需核实无阳性病变时如何处理分母。

**总目标（式 8，§3.1 默认权重）**

$$
L=0.5(L^a_{\rm BCE}+L^p_{\rm BCE})+0.3(L_m+L^a_{\rm cl})+L_{\rm RG}.
$$

报告生成交叉熵和两项分类监督共同参与训练。式 (6) 的熵用于特征门控，单独归入模型设计。

[原文第 4–6 页](https://papers.miccai.org/miccai-2025/paper/0297_paper.pdf)
