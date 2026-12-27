# Complementarity 方法记录

## SYNPRED

*SYNPRED: A Synergistic Approach to Multimodal Learning for Clinical Prediction*，MICCAI 2026，DOI 10.1007/978-3-032-38172-9_56。[会议页](https://papers.miccai.org/miccai-2026/1029-Paper2011.html) · [开放版第 4–7 页，§2.1、§3、表 2](https://papers.miccai.org/miccai-2026/paper/2011_paper.pdf)

**监督来源。** BreastDCEDL 中有 1,452 名患者带病理完全缓解（pCR）标签，其中 I-SPY2 队列的 982 名患者有配对的乳腺 DCE-MRI 和 RNA 表达。模型在预训练阶段就用 pCR 标签 $y$ 选择高斯先验。每个模态 $m$ 的编码器输出三个因子化的对角高斯后验，分别承载可融合的任务信息、该模态独有的任务信息和个体差异，记为 $q_m^f,q_m^u,q_m^s$。解码器从三部分采样值重建输入。式（3）对每个模态定义

$$
L_{\mathrm{rec}}^{(m)}=\mathbb E[\|\hat x_m-x_m\|_1],\qquad
L_{\mathrm{KL\text{-}inst}}^{(m)}
=D_{\mathrm{KL}}(q_m^s\|\mathcal N(0,I)).
$$

**任务条件先验。** 按式（4），在可用模态集合 $\mathcal M$ 上以可学习权重融合均值和标准差，得到 $q^f$ 的参数。用 $P_y^p=\mathcal N(\mu_y^p,\operatorname{diag}((\sigma_y^p)^2))$ 记按类别和潜变量类型学习的先验。式（4）–（6）简写为

$$
\begin{aligned}
\mu^f&=\sum_{m\in\mathcal M}w_m\mu_m^f,\qquad
\sigma^f=\sum_{m\in\mathcal M}w_m\sigma_m^f,\\
L_{\mathrm{KL\text{-}task}}&=D_{\mathrm{KL}}(q^f\|P_y^f)
+D_{\mathrm{KL}}(q_m^u\|P_y^u),\\
L_{\mathrm{total}}&=L_{\mathrm{rec}}+\beta
(L_{\mathrm{KL\text{-}inst}}+L_{\mathrm{KL\text{-}task}}).
\end{aligned}
$$

式（5）第二项保留原文的自由下标 $m$，跨模态归约见下方代码。实验取 $\beta=10^{-4}$。预测时，先拼接融合与独有任务分量的后验参数，再用专家乘积（PoE）按精度加权得到分类器输入，舍去个体差异分量。下游预测头的训练输入默认是配对样本的多模态嵌入；测试时再按评估模式提供影像、RNA 或多模态输入。默认线性探测器在配对多模态嵌入上拟合一次，各模式共用；MLP 预测头则按影像、RNA 和多模态评估模式分别训练，但训练输入仍为配对多模态嵌入，单模态结果表示测试时只提供对应模态。

**消融证据。** 表 2 明确采用线性探测（linear probing）。AUROC 均值中，完整模型为 0.725，去掉独有分量为 0.658，去掉融合分量为 0.719，去掉个体差异分量为 0.680。§3.1 用 0.658–0.680 概括移除两种任务分量的结果，与表中勾选组合有出入。表中比较的是分量对预测的贡献，损失本身没有直接估计协同信息量。

**作者代码静查。** 以会议页链接仓库的 BreastDCEDL 入口和默认 all 配置为准。

- 预训练脚本构建的 SynpredVAE 指向消融版类。两路都有数据时，softmax 权重分别加权均值和**方差**，与式（4）的标准差有别。缺 RNA 的患者只用影像后验。两个解码器共享同一次融合采样。论文 Implementation Details 给出的 RNA 隐藏维度为 256；公开配置 `synpred.yaml` 显式传入 512，构建函数据此改变 RNA 编码器线性层形状，作者实际实验采用哪一版仍待证。[构建参数](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/utils/pipeline.py#L202-L212) · [类别名](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/models/VAEMultiModal/synVAEMM.py#L2726) · [融合](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/models/VAEMultiModal/synVAEMM.py#L1535-L1573) · [采样和解码](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/models/VAEMultiModal/synVAEMM.py#L1909-L1967)
- 任务 KL 对影像独有、RNA 独有和融合后验分别使用标签先验，按潜维求和、按适用样本取均值后相加。默认还对两路各加 $D_{\mathrm{KL}}(q_m^f\|\operatorname{stopgrad}(q^f))$，仅这两项截断融合目标的梯度。RNA 项限有 RNA 的患者。重建和个体 KL 各自按两路均值的半和计算，全批缺 RNA 时对应项置零，仍乘 $1/2$。[开关](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/models/VAEMultiModal/synVAEMM.py#L1419) · [KL 定义](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/models/VAEMultiModal/RNAVAE.py#L46-L54) · [归约和总损失](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/models/VAEMultiModal/synVAEMM.py#L1605-L1683)
- 预训练逐批清零梯度、反传总损失并执行 Adam，影像分支学习率 $10^{-5}$，其余参数含可学习先验和融合权重用 $10^{-6}$。下游 MLP 默认冻结主干，支持显式解冻。[配置](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/configs/synpred.yaml#L15-L39) · [预训练](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/scripts/pretrain.py#L55-L75) · [预测特征](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/utils/pipeline.py#L221-L268) · [下游训练](https://github.com/cirmuw/SYNPRED/blob/d89fdc3695180ac5f66438a8ec0cde3378a3aeed/scripts/finetune.py#L35-L55)

## DRLSurv

*DRLSurv: Disentangled Representation Learning for Cancer Survival Prediction by Mining Multimodal Consistency and Complementarity*，IEEE JBHI 2025，作者接收稿第 3–6 页，§III、图 2–3、Algorithm 1。[DOI 10.1109/JBHI.2025.3578859](https://doi.org/10.1109/JBHI.2025.3578859)

**同一患者内的比较。** TCGA 的 LGG、BRCA 队列提供配对的 H&E 病理、基因表达和拷贝数改变，记为 $\mathcal M=\{P,G,C\}$。式（1）–（4）中，共享编码器和模态专属编码器将输入特征 $x_m$ 映射为 $c_m,s_m$。生存头接收 $H=x^{com}\oplus s_P\oplus s_G\oplus s_C$，其中 $x^{com}$ 是三个 $c_m$ 的均值，$\oplus$ 表示拼接。

锚点 $c_m$ 的正例为其余模态的共享表示，负例为本模态私有表示。式（6）–（8）统一模态下标后为

$$
p_w(c_m)=\left\|c_m-\frac{1}{|\mathcal M|-1}
\sum_{m'\in\mathcal M\setminus\{m\}} c_{m'}\right\|_2,\qquad
p_c(c_m,s_m)=\|c_m-s_m\|_2.
$$

$$
L_{pc}=\max\left(0,\mathrm{margin}-
\sum_{m\in\mathcal M}\frac{p_c(c_m,s_m)}{p_w(c_m)}\right).
\tag{8}
$$

先求其他共享向量的均值，再计算距离。所有分母非零且比值和达到间隔时，整项归零。例如间隔取 3、三个比值为 $3,0,0$，后两个模态也不会单独受罚。原式未规定 $p_w=0$ 时的处理。

**重建与再解耦。** 记 $y_m=(c_m,s_m)$。式（10）–（11）附近写作 $\hat x_m=D_m(G_m(x_m))$，即使用本模态的共享和私有表示。Algorithm 1 第 3 步则将 $x^{com}$ 与 $s_m$ 拼接后重建，跨模态均值会改变解码器的输入。式（12）采用编码器参数的指数滑动平均（EMA）重新编码 $\hat x_m$，得到 $\hat y_m$，再按式（4）构造 $\hat H$。以 $r=\hat{\mathcal P}_{\varphi}$ 简写风险预测网络，式（11）、（13）–（15）合写为

$$
\begin{aligned}
L_{mr}&=\frac{1}{|\mathcal M|}\sum_{m\in\mathcal M}
\mathrm{MSE}(\hat x_m,x_m),\\
L_{dc}&=\frac{1}{|\mathcal M|}\sum_{m\in\mathcal M}
\mathrm{MSE}(\hat y_m,y_m)+\mathrm{MSE}(r(\hat H),r(H)),\\
L_{rd}&=L_{mr}+L_{dc},\\
L_{total}&=L_{cox}+\alpha L_{pc}+\beta L_{rd}.
\end{aligned}
$$

风险一致性只加一次。式（15）第二行将式（11）、（14）的恢复项 $L_{mr}$ 写作 $L_{fr}$，这里沿用式（14）。$\alpha,\beta$ 经网格搜索确定。Algorithm 1 列出解耦网络、解码器及风险头的更新，EMA 分支具体在哪里截断梯度仍待作者实现确认。

**生存监督疑点。** 式（5）对事件 $E_n=1$ 的患者求负对数部分似然并加 $\lambda\|\varphi\|_1$。接收稿分母印作 $\sum_{l:T_l>T_n}e^{r(H_n)}$。按字面，非空风险集的对数和等于 $r(H_n)$ 加集合大小的对数，患者风险在该项中抵消，空集又会出现 $\log 0$。风险下标和入集条件均有待核实。

## EDRL

*Robust Multimodal Learning for Ophthalmic Disease Grading via Disentangled Representation*，MICCAI 2025，DOI 10.1007/978-3-032-04984-1_43。[会议页](https://papers.miccai.org/miccai-2025/0791-Paper0678.html) · [开放版第 4–6 页，§2.2–3.1](https://papers.miccai.org/miccai-2025/paper/0678_paper.pdf)

**跨样本的特征维度比较。** 在 Harvard-30k 的黄斑变性、糖尿病视网膜病变和青光眼分级任务中，EPRL 按模态和类别学习原型，训练用标签匹配，推理选相似度最高的原型。DiLR 将眼底彩照、OCT 表征分别划分为共享和独有维度，经注意力处理后，按批内样本 $b$ 聚合两模态 $F_1,F_2$ 的列向量。式（2）为

$$
c_{ij}=
\frac{\sum_b F_{1,b,i}F_{2,b,j}}
{\sqrt{\sum_b(F_{1,b,i})^2}\sqrt{\sum_b(F_{2,b,j})^2}}.
\tag{2}
$$

取共享对共享、独有对独有的两个子矩阵 $C_c,C_u$，分别记元素为 $c_{cij},c_{uij}$。式（3）–（4）只在各自块内求和。

$$
L_{com}=\sum_i(1-c_{cii})^2+
\lambda_c\sum_i\sum_{j\ne i}c_{cij}^2.
\tag{3}
$$

$$
L_{uni}=\sum_i c_{uii}^2+
\lambda_u\sum_i\sum_{j\ne i}c_{uij}^2.
\tag{4}
$$

共享块对角线目标为 1，独有块为 0。即使 $\lambda_u=0$，独有维度之间同下标的相关性仍受罚。跨块相关性和非线性依赖超出这两式的直接约束。式（5）–（8）另用 MMD 比较缺失与完整融合特征，用 JS 散度比较不同缺失情形的预测分布。

**作者代码静查。** 会议页和 PDF 首页均指向同一仓库。以下按其中的 code 子目录核查。

- 模块先做无仿射参数的 BatchNorm，再将矩阵乘积除以配置批量的 4 倍，和式（2）的逐列归一化有差异。两块的非对角系数均为 0.0051，取两块损失的均值。训练分支对该均值乘 0.001，与平滑交叉熵、KL 和原型相关项相加。[矩阵构造](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/fusion_net.py#L652-L677) · [分块与融合](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/fusion_net.py#L745-L768) · [加权及前向](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/fusion_net.py#L876-L952)
- 训练循环清零梯度后运行两次前向，第一路损失加两路特征的多核 MMD，两路传入 MMD 时都保留梯度。JS 调用被注释。随后反传并更新一次。[训练循环](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/fusion_train.py#L189-L224) · [核损失](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/MMD.py#L46-L74)
- 启动脚本传入 IMDR，模型选择处的 MedFusion 分支从 DR_2 或 glu2 包导入模型，提交中缺少对应包。上面记录的是可见模块和循环，默认脚本实际调用的模型仍待确认。[启动参数](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/Run_fusion.sh#L1-L10) · [模型选择与 Adam](https://github.com/xinkunwang111/Robust-Multimodal-Learning-for-Ophthalmic-Disease-Grading-via-Disentangled-Representation/blob/50dc7d54cc78813ee4716b037d71100b7bc7249d/code/fusion_train.py#L726-L748)

## CoMM

*What to Align in Multimodal Contrastive Learning?*，ICLR 2025。[会议论文第 5–7、23 页，§3.3、§4.1–4.2、附录 D–E](https://proceedings.iclr.cc/paper/2025/file/108030643e640ac050e0ed5e6aace48f-Paper-Conference.pdf)

**融合与单模态视图。** 对同一样本的 $n$ 个模态做两次保留标签语义的联合增强，分别得到融合表示 $Z',Z''$。Algorithm 1 另从原始输入只保留第 $i$ 个模态，经对应编码器和同一融合器得到 $Z_i$。式（7）为

$$
\mathcal L_{\mathrm{CoMM}}
=-\widehat I_{\mathrm{NCE}}(Z',Z'')
-\sum_{i=1}^{n}\frac{1}{2}
\left(\widehat I_{\mathrm{NCE}}(Z_i,Z')
+\widehat I_{\mathrm{NCE}}(Z_i,Z'')\right).
\tag{7}
$$

融合对可保留联合输入才呈现的关系，单模态对要求融合结果也保留各自可识别的信息。式（7）共比较 $2n+1$ 对视图，利用配对关系自监督更新模态编码器与融合器。下游可冻结表征做线性探测，或监督微调。Trifeature 用跨模态纹理与颜色的配对规则检验协同。MIMIC 实验用 5 维静态资料和 24 小时、每小时 12 项测量，预测患者是否有 ICD-9 第 7 组疾病（460–519），见附录 E。

**作者代码静查。** PDF 首页链接的 MultiBench 实现有三处影响结果的差异。

- 前向对两路增强输入分别产生 $n$ 个单模态表示和一个完整融合表示，共用投影头。每侧单模态与另一侧融合表示配对。MIMIC 配置对表格加噪，对时序做丢弃和加噪。[任务配置](https://github.com/Duplums/CoMM/blob/f1fc87f889892ac6d61ee31659e0f1c46c249d58/configs/train_multibench.yaml#L149-L159) · [前向与掩码](https://github.com/Duplums/CoMM/blob/f1fc87f889892ac6d61ee31659e0f1c46c249d58/pl_modules/comm.py#L57-L85)
- Algorithm 1 的分母仅列另一视图的 $l\ne k$ 项。代码对归一化表示做保留梯度的跨设备收集，以温度缩放点积，双向计算交叉熵。收集后每侧有 $N$ 个样本时，每个锚点保留 1 个正例、$N-1$ 个异视图负例和 $N-1$ 个同视图负例，仅屏蔽自身。[对比计算](https://github.com/Duplums/CoMM/blob/f1fc87f889892ac6d61ee31659e0f1c46c249d58/losses/comm_loss.py#L14-L64)
- 两种配对方向先取均值，再对 $n+1$ 个分支取均值。可选权重在求均值前相乘。仅固定各分支数值且等权时，双模态默认归约为论文求和的三分之一。训练入口将损失交给 Lightning 自动反传，AdamW 更新可训练参数。[归约](https://github.com/Duplums/CoMM/blob/f1fc87f889892ac6d61ee31659e0f1c46c249d58/losses/comm_loss.py#L60-L74) · [训练入口](https://github.com/Duplums/CoMM/blob/f1fc87f889892ac6d61ee31659e0f1c46c249d58/main_multibench.py#L49-L75) · [优化器与训练步](https://github.com/Duplums/CoMM/blob/f1fc87f889892ac6d61ee31659e0f1c46c249d58/pl_modules/base.py#L21-L46)
