# 多模态损失函数数学索引

[按数学机制查找](#按数学机制查找) · [按论文查找](#按论文查找)

本索引按数学形式归纳多模态学习中的训练目标。研究方向见[专题导航](../README.md)，各论文的监督对象、公式出处和版本差异见[论文索引](#按论文查找)中的方法链接。

## 分类依据与收录范围

分类以单个损失项为单位。同一篇论文可以同时使用多类约束，形式相同的损失也可以服务于不同任务。例如，[AGMD](miccai25.md#1836--agmd) 用平方误差比较对应脑区的节点特征，[CMD-AD](miccai26.md#1906--cmd-ad) 则在多个尺度上比较教师与学生的特征。

- **计算形式**　比较损失时，先确定作用对象和计算顺序。以多正例对齐为例，逐个正例取对数后求平均（`ce`），与先合并正例概率再取对数（`mass`），对正例之间的概率分配有不同要求。
- **监督条件**　目标分布、求和范围和梯度流向会影响优化。固定教师分布 $p$ 时，$D_{\mathrm{KL}}(p\Vert q)$ 与交叉熵 $H(p,q)$ 相差教师分布的熵，对学生分布 $q$ 的梯度相同。
- **损失项的角色**　采样、前向变换和梯度操作在方法记录中说明。用于加权或计算奖励的量按其实际用途标注。例如，[MIBF-Net](miccai25.md#1869--mibf-net) 用双向 KL 散度为融合误差加权。

## 符号约定

概率监督中，$V$ 为有效候选集合，$P\subseteq V$ 为非空正例集合，$s_j$ 为候选分数，$p_j=\exp(s_j)/\sum_{k\in V}\exp(s_k)$ 为归一化概率。$w_j$ 为目标权重，$q_j$ 为另一分布的概率。其余符号按所在损失项定义。

## 按数学机制查找

下表列出各项的代表形式，省略批次平均和论文中的外层损失系数。简写与[论文索引](#按论文查找)对应。

### 概率监督

| 简写 | 损失项 | 代表公式 | 定义与适用条件 |
|---|---|---|---|
| `ce` | 加权交叉熵 | $-\sum_{j\in V}w_j\log p_j$ | 均分正例时，正例权重为 $1/\lvert P\rvert$，其余为零 |
| `mass` | 正例集合负对数似然 | $-\log\left(\sum_{j\in P}p_j\right)$ | 只取决于正例总概率。单一正例时与上行的均分交叉熵相等 |
| `bce` | 二元交叉熵 | $-y\log p-(1-y)\log(1-p)$ | $y$ 为二元目标，$p$ 为预测的正类概率 |
| `kl` | KL 散度 | $\sum_j p_j\log(p_j/q_j)$ | $p$ 为目标分布，$q$ 为预测分布，交换两者通常会改变结果 |

### 距离与相似度

| 简写 | 损失项 | 代表公式 | 定义与适用条件 |
|---|---|---|---|
| `sq` | 平方误差 | $(x-y)^2$ | 平方范数求和，MSE 取均值 |
| `l2` | 未平方二范数 | $\lVert x-y\rVert_2$ | 衡量向量间的欧氏距离，误差增大时损失线性增长 |
| `abs` | 绝对误差 | $\lvert x-y\rvert$ | 逐元素计算，平均时需指定有效元素范围 |
| `smooth` | Smooth L1 | $\min(\lvert r\rvert,b)^2/(2b)+\max(\lvert r\rvert-b,0)$ | $r$ 为残差，$b>0$ 为二次段与线性段的分界阈值 |
| `cos` | 余弦距离 | $1-\cos(x,y)$ | 比较两个非零向量的方向 |
| `pcc` | Pearson 相关损失 | $1-\rho(x,y)$ | $\rho$ 为 Pearson 相关系数，要求两组观测的方差均非零 |

### 分布与依赖

| 简写 | 损失项 | 代表公式 | 定义与适用条件 |
|---|---|---|---|
| `cs` | Cauchy–Schwarz 散度 | $\log\bar K_{xx}+\log\bar K_{yy}-2\log\bar K_{xy}$ | $\bar K$ 表示对应两组样本的核值均值，组内均值含自配对 |
| `mmd` | 核均值差平方 | $\lVert\mu_X-\mu_Y\rVert_{\mathcal H}^2$ | $\mu_X,\mu_Y$ 为两分布在核空间 $\mathcal H$ 中的均值嵌入 |
| `ot` | 最优传输代价 | $\inf_{\gamma\in\Gamma(a,b)}\langle\gamma,C\rangle$ | $C$ 为代价矩阵，$\Gamma(a,b)$ 为边缘分布满足 $a,b$ 的运输方案集合 |
| `hsic` | HSIC 依赖惩罚 | $\mathrm{tr}(KHLH)/(B-1)^2$ | $K,L$ 为核矩阵，$H$ 为中心化矩阵，样本数 $B>1$ |

### 结构约束

| 简写 | 损失项 | 代表公式 | 定义与适用条件 |
|---|---|---|---|
| `orth` | 绝对余弦正交惩罚 | $\lvert\cos(x,y)\rvert$ | 反向平行也受惩罚 |
| `gram` | 投影行正交惩罚 | $\lVert WW^\top-I\rVert_F^2$ | $W$ 为投影矩阵，$I$ 为单位矩阵，目标是各行单位化且两两正交 |
| `offdiag` | 非对角类别混淆 | $\sum_{i\ne j}M_{ij}$ | $M$ 为类别混淆矩阵，对非对角元素求和 |

### 区域监督

| 简写 | 损失项 | 代表公式 | 定义与适用条件 |
|---|---|---|---|
| `dice` | 软 Dice 损失 | $1-\frac{2\sum py+\epsilon}{\sum p+\sum y+\epsilon}$ | $p,y$ 为预测概率图与标注，$\epsilon>0$ 为平滑项，求和范围由区域或类别决定 |

### 偏好与策略

| 简写 | 损失项 | 代表公式 | 定义与适用条件 |
|---|---|---|---|
| `pair` | 成对 Logistic 排序 | $w\,\mathrm{softplus}(-\Delta)$ | $w$ 为样本对权重，$\Delta$ 为偏好分差，DPO 中还需扣除参考策略的分差 |
| `pg` | 采样策略梯度代理 | $-R\sum_k\log\pi_\phi(a_k)$ | $\pi_\phi$ 为采样策略，$a_k$ 为第 $k$ 步动作，回报 $R$ 在求导时视为常量 |
| `clip_pg` | 裁剪策略代理 | $-\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A)$ | $r$ 为新旧策略的概率比，$A$ 为优势估计，$\epsilon$ 为裁剪幅度 |

## 按论文查找

计算形式对应上表的简写，星号（如 `ce*`）标记从实现中补充的计算。点击方法名可查看监督对象、公式出处和实现差异。

| 方法 | 目的 | 计算形式 | 监督条件与方法差异 |
|---|---|---|---|
| [CoMM](complementarity.md#comm) | 互补 | `ce` | 增强视图与融合器，单模态分支逐个对融合视图，核对求和或均值 |
| [AMVLM](alignment.md#amvlm) | 对齐 | `sq` · `ce` | 局部分布差异、双向局部匹配和半监督分割；源码以 sigmoid 缩放替代论文指数项 |
| [CS-Aligner](alignment.md#cs-aligner) | 对齐 | `ce` · `cs` | 配对样本用于对比，核矩阵另算，代码权重乘在对比项 |
| [MCA-RG](alignment.md#mca-rg) | 对齐 | `ce` · `abs` · `bce` | 视觉概念与报告标签，熵门控在前向完成 |
| [CoNNS](alignment.md#conns) | 对齐 | `mass` | 概念属性生成正例与忽略掩码，双向分别过滤空行 |
| [Align-KD](cvpr25.md#652--align-kd) | 蒸馏 | `sq` · `kl` · `ce*` | 教师投影、Top-K 选择、词表对齐，监督项形式待核 |
| [COSMOS](cvpr25.md#655--cosmos) | 蒸馏 | `ce` | 动量教师、交叉注意力和多裁剪，保留教师停梯度 |
| [SymDPO](cvpr25.md#684--symdpo) | 偏好 | `pair` · `ce*` | 符号替换、优劣回答和参考策略，额外监督项看训练入口 |
| [AesthetiQ / AAPA](cvpr25.md#651--aesthetiq--aapa) | 偏好 | `ce` · `pair` | 坐标离散化与布局偏好对，先监督再偏好 |
| [CAV-MAE Sync](cvpr25.md#654--cav-mae-sync) | 重建 | `ce` · `sq` | 音视频时间窗与双掩码，两个解码分支 |
| [MLRG](cvpr25.md#666--mlrg) | 对齐 | `ce` | 按检查聚合视角，排除自身，单视角跳过局部项 |
| [DART](cvpr25.md#660--dart) | 对齐 | `ce` · `cos` | 分类（式 1–2）、图文对比（式 9–10）、检索疾病标签 CE（式 4–5）、生成（式 11）和第二阶段余弦校正（式 7–8）分开记录；硬检索梯度待核 |
| [RGB-D 两阶段对比掩码预训练](cvpr25.md#676--rgb-d-两阶段对比掩码预训练) | 重建 | `ce` · `sq` · `smooth` | 阶段一配准，阶段二教师池化，阈值与去噪权重分开 |
| [FALCON](cvpr26.md#856--falcon) | 采样 | `ce` · `pg*` | 调度器读取掩码损失变化，匹配头具体类别编码待核 |
| [MUST](cvpr26.md#975--must) | 缺失 | `sq` · `orth` | 生存头、潜变量分解和条件扩散分阶段训练，生存似然细节待核 |
| [MedCLIPSeg](cvpr26.md#987--medclipseg) | 对齐 | `ce` · `dice` · `bce` | 相似提示生成软标签，反向转置与温度按版本核对 |
| [Ultrasound-CLIP](cvpr26.md#1202--ultrasound-clip) | 对齐 | `ce` · `sq` · `kl` | 结构先验、分数裁剪，代码KL方向相反 |
| [MedKCO](cvpr26.md#988--medkco) | 对齐 | `ce` | 同类均分目标，反向权重随训练进度增加 |
| [MedTVT-R1](cvpr26.md#990--medtvt-r1) | 偏好 | `ce` · `kl` | 组内采样、格式与集合交并比作为奖励，采样估计另核 |
| [MuCo](cvpr26.md#1010--muco) | 对齐 | `ce` | 多轮前缀，掩掉同图的其他轮次 |
| [Saliency-R1](cvpr26.md#1122--saliency-r1) | 偏好 | `clip_pg` · `kl` | 显著图框内占比、正确性与格式生成奖励，需旧策略 |
| [AGMD](miccai25.md#1836--agmd) | 蒸馏 | `ce` · `sq` · `cos` | 脑区图、教师熵与样本权重，先按样本归约再加权 |
| [CXR–CTPA 扩散先验](miccai25.md#1844--cxrctpa-扩散先验) | 缺失 | `sq` | 扩散时间步和噪声由外部生成，目标是干净的CTPA向量 |
| [ECG–EEG 双尺度对比](miccai25.md#1845--ecgeeg-双尺度对比) | 对齐 | `ce` | 局部屏蔽同受试者其他片段，全局另设温度 |
| [C²MAOT](miccai25.md#1846--c²maot) | 重建 | `sq` · `ot` | 互补遮挡，两侧边缘质量与运输代价需明确 |
| [SFDA-CCRC](miccai25.md#1889--sfda-ccrc) | 鲁棒 | `ce` · `offdiag` · `ce*` | EMA伪标签与类别关系矩阵，温度、符号和分母按版本核查 |
| [QGAF 与 GPFC 肺区监督](miccai25.md#1865--qgaf-与-gpfc-肺区监督) | 任务监督 | `dice` · `ce` · `bce` | 双分割头，四层图文位置头与六区标签 |
| [TIFCMamba](miccai25.md#1867--tifcmamba) | 对齐 | `ce` | 词掩码与区域匹配，图像TCL内部定义待核 |
| [MIBF-Net](miccai25.md#1869--mibf-net) | 平衡 | `kl` · `l2` | 双向 KL 只作为融合未平方二范数误差的权重；同名实现归约不同 |
| [CALM](miccai26.md#1904--calm) | 对齐 | `mmd` · `ce` · `gram` · `mass*` | 分组、核估计和正例归约随版本而异，代码另有附加项 |
| [CMD-AD](miccai26.md#1906--cmd-ad) | 蒸馏 | `ce` · `sq` · `kl` | 先训练融合教师，按尺度求和，温度平方校正 |
| [CAMMST](miccai26.md#1911--cammst) | 对齐 | `ce` · `sq` · `pcc` · `pair` | 可见点软标签、掩码点预测与采样器排序，检查转置行和 |
| [EyeDEM](miccai26.md#1912--eyedem) | 蒸馏 | `hsic` · `sq` · `bce` · `pcc` · `kl` | 脑侧停梯度，批内打乱，弱蒸馏与分类头细节待核 |
| [Multimodal contrastive regression](miccai26.md#1954--multimodal-contrastive-regression) | 对齐 | `ce` | 年龄高斯核权重，跨模态同人项按论文与实现分别检查，年龄头公式待核 |
| [NEARL](miccai26.md#1956--nearl) | 任务监督 | `ce` | 正交投影在前向完成，类别提示充当分类器 |
