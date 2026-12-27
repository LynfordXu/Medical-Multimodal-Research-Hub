# 多模态损失函数数学索引

[按数学机制查找](#按数学机制查找) · [按论文查找](#按论文查找) · [专题导航](../README.md)

## 两张正确的胸片

同一份报告对应正位片和侧位片，候选中还有一张无关胸片。令 $p_j$ 为模型对第 $j$ 张胸片的预测概率，$P$ 为两张正确胸片的集合。均分权重的交叉熵逐张计算损失，集合负对数似然只考察两张正确胸片的概率之和。

$$
L_{ce}=-\frac{1}{|P|}\sum_{j\in P}\log p_j,\qquad
L_{mass}=-\log\left(\sum_{j\in P}p_j\right).
$$

下表用自然对数计算。两次预测给正确集合的总概率均为 0.90。

| 正位片 | 侧位片 | 无关胸片 | 逐张计算 $L_{ce}$ | 合并正例 $L_{mass}$ |
|---:|---:|---:|---:|---:|
| 0.89 | 0.01 | 0.10 | 2.361 | 0.105 |
| 0.45 | 0.45 | 0.10 | 0.799 | 0.105 |

提高侧位片的概率并相应降低正位片的概率后，逐张计算的损失下降，集合损失保持相同。单正例时两式相等。[MLRG](cvpr25.md#666--mlrg) 展示多视角正例的权重分配，[CoNNS](alignment.md#conns) 按医学概念合并正例。[CALM 的论文与实现](miccai26.md#1904--calm)提供了一个对照案例。

## 怎样判断能否共用实现

1. **给定相同输入后检查计算。** 单向 InfoNCE、双向 CLIP、同类均分、连续年龄软标签可以共用按行交叉熵。保留候选掩码、目标矩阵、温度、方向和归约方式。若转置后的目标行和发生变化，自动归一化会改变权重。
2. **区分计算和产生输入的模型。** AGMD 图节点、CMD-AD 多尺度特征与 CXR–CTPA 干净向量都能调用平方误差。各自仍需脑区对应、教师分支或扩散噪声过程。NEARL 正交投影属于前向结构，MUST 绝对余弦与 CALM 投影矩阵惩罚属于训练目标。
3. **保留梯度和阶段。** 软目标是否停梯度、KL 的方向、教师参数是否冻结均会影响学习。MIBF-Net 的 KL 用于加权，且其预测误差是未平方二范数；MedTVT-R1 的集合交并比用于奖励。权重、奖励、采样器和门控本身不额外计为独立损失。
4. **比较函数的输入与归约。** 可互相代数转换的表达式只在输入与归约都能共用时合并。例如固定教师时 KL 和软交叉熵对学生的梯度可相同，KL 仍保留双分布接口。DPO 和带权排序共用成对 Logistic 计算，构造分差的方式各异。

## 按数学机制查找

下表用简写标识计算形式，便于在论文索引中查找。代表公式省略外层批次平均与论文权重。$V$ 表示有效候选集合，$P$ 表示其中的正例集合，$s_j$ 表示候选分数。

### 概率监督

| 简写 | 损失项 | 代表公式 | 实现要点 |
|---|---|---|---|
| `ce` | 加权交叉熵 | $-\sum_{j\in V}w_j\log\mathrm{softmax}_V(s)_j$ | 保留原始行和，单正例、词元和软标签共享计算 |
| `mass` | 正例集合负对数似然 | $-\log\frac{\sum_{j\in P}e^{s_j}}{\sum_{j\in V}e^{s_j}+\epsilon}$ | 跳过无正例行，方向单独归约 |
| `bce` | 二元交叉熵 | $-y\log p-(1-y)\log(1-p)$ | 实现用 logits，指定类别与样本维 |
| `kl` | KL 散度 | $\sum_j p_j\log(p_j/q_j)$ | 标明方向、温度和停梯度，策略采样估计另处理 |

### 距离与相似度

| 简写 | 损失项 | 代表公式 | 实现要点 |
|---|---|---|---|
| `sq` | 平方误差 | $(x-y)^2$ | 平方范数求和，MSE 取均值 |
| `l2` | 未平方二范数 | $\lVert x-y\rVert_2$ | 与 `sq` 不等价，保留梯度尺度 |
| `abs` | 绝对误差 | $\lvert x-y\rvert$ | 按有效病变数归约 |
| `smooth` | Smooth L1 | $\min(\lvert r\rvert,b)^2/(2b)+\max(\lvert r\rvert-b,0)$ | 保留阈值，核对框架尺度 |
| `cos` | 余弦距离 | $1-\cos(x,y)$ | 指定特征轴，处理零向量 |
| `pcc` | Pearson 相关损失 | $1-\rho(x,y)$ | 指定相关轴，负相关系数形式差常数 |

### 分布与依赖

| 简写 | 损失项 | 代表公式 | 实现要点 |
|---|---|---|---|
| `cs` | Cauchy–Schwarz 散度 | $\log\bar K_{xx}+\log\bar K_{yy}-2\log\bar K_{xy}$ | 核均值含对角线，允许样本数不同 |
| `mmd` | 核均值差平方 | $\lVert\mu_X-\mu_Y\rVert_{\mathcal H}^2$ | 分组在外层，明确是否包含自配对 |
| `ot` | 最优传输代价 | $\inf_{\gamma\in\Gamma(a,b)}\langle\gamma,C\rangle$ | 需要运输求解器，正则化版本另记 |
| `hsic` | HSIC 依赖惩罚 | $\mathrm{tr}(KHLH)/(B-1)^2$ | H 为中心化矩阵，批量大于一 |

### 结构约束

| 简写 | 损失项 | 代表公式 | 实现要点 |
|---|---|---|---|
| `orth` | 绝对余弦正交惩罚 | $\lvert\cos(x,y)\rvert$ | 反向平行也受惩罚 |
| `gram` | 投影行正交惩罚 | $\lVert WW^\top-I\rVert_F^2$ | 约束参数，保留归约尺度 |
| `offdiag` | 非对角类别混淆 | $\sum_{i\ne j}M_{ij}$ | 先确认类别轴再对样本平均 |

### 区域监督

| 简写 | 损失项 | 代表公式 | 实现要点 |
|---|---|---|---|
| `dice` | 软 Dice 损失 | $1-\frac{2\sum py+\epsilon}{\sum p+\sum y+\epsilon}$ | 代表形式，平滑、分母、空类处理待逐实现核查 |

### 偏好与策略

| 简写 | 损失项 | 代表公式 | 实现要点 |
|---|---|---|---|
| `pair` | 成对 Logistic 排序 | $w\,\mathrm{softplus}(-\Delta)$ | DPO 使用相对参考的分差，排序用有序对分差 |
| `pg` | 采样策略梯度代理 | $-R\sum_k\log\pi_\phi(a_k)$ | 固定采样回报，来自训练循环 |
| `clip_pg` | 裁剪策略代理 | $-\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A)$ | 按最小化写，要求旧策略与分组采样 |

## 按论文查找

计算形式对应上表的简写，星号（如 `ce*`）标记从实现中补充的计算。点击方法名可查看监督对象、公式出处和实现差异。

| 方法 | 目的 | 计算形式 | 需要单独处理的部分 |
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
