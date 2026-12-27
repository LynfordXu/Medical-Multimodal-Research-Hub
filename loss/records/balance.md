# Balance 方法记录

## DMMKD

论文：*Modality Imbalance? Dynamic Multi-Modal Knowledge Distillation in Automatic Alzheimer’s Disease Recognition*，IEEE JBHI 2025，DOI `10.1109/JBHI.2025.3546950`。

Algorithm 1 先用预训练单模态模型统计准确率，再进入多模态训练循环。显著性判断不是在每个 batch 内重新估计，而是在多模态训练前完成。式（3）为单模态准确率差异的 Z-test：

$$
z=\frac{\mathrm{acc}_a-\mathrm{acc}_t}
{\sqrt{s^2_{\mathrm{acc}_a}/n_1+s^2_{\mathrm{acc}_t}/n_2}}.
$$

阈值为 $0.05$。当检验表明两模态性能差异显著时，Algorithm 1 选择跨模态蒸馏；否则选择模态内蒸馏。蒸馏距离为 MSE。

论文将 $n_1,n_2$ 写为测试集样本数。仅凭这一样本量定义不能认定测试标签实际参与了路线选择，论文未给出足以确认数据划分和选路脚本的实现证据。

$$
L_{\mathrm{intra}}
=
\mathrm{MSE}(M^A_{A_T}(\tilde x_a),e_a)
+
\mathrm{MSE}(M^T_{A_T}(\tilde x_t),e_t)
\tag{6}
$$

$$
L_{\mathrm{cross}}
=
\mathrm{MSE}(M^T_{A_T}(\tilde x_t),e_a)
\tag{8}
$$

式（8）对应音频为弱模态、文本教师的分支；当 $z\ge0$ 判定文本较弱时，Algorithm 1 对称地以音频教师约束文本分支。论文正文没有把两个方向都展开成独立编号，不能把已印刷的式（8）误读为始终固定的文本到音频方向。

$$
L_{\mathrm{class}}
=
\mathrm{CrossEntropy}(M_{A_T}(\hat x_a,\hat x_t),y)
\tag{9}
$$

Algorithm 1 的方向由 z 的符号决定：

- 当 $\rho<0.05$ 且 $z<0$ 时，音频为较弱模态，对音频分支执行 CMKD，使用文本教师；
- 当 $\rho<0.05$ 且 $z\ge0$ 时，文本为较弱模态，对文本分支执行 CMKD，使用音频教师；
- 当 $\rho\ge0.05$ 时，两条分支都执行 IMKD。

最终目标为：

$$
L_{\mathrm{final}}=
\begin{cases}
L_{\mathrm{cross}}+L_{\mathrm{class}},&\rho<0.05,\\
L_{\mathrm{intra}}+L_{\mathrm{class}},&\rho\ge0.05.
\end{cases}
\tag{10}
$$

分类：Loss Function + Training Strategy + Dynamic Distillation。主医学问题是音频/文本 AD 识别中的动态模态失衡。

## IBML

论文：*Deep Information-Balanced Multimodal Learning*，IEEE TPAMI 2026，DOI `10.1109/TPAMI.2026.3681770`。

Algorithm 1 包含两个组件：

- **BIO（Balance Information Optimization）**：直接使用 MIB lower bound 构造损失；
- **TCM（Task Complexity Modulation）**：通过输入噪声改变模态任务复杂度，避免强模态持续主导。

BIO 的自适应系数来自式（13）：

$$
\rho^m=\sum_{k=1}^{K}\sigma(g^m(x_k^m))_{y_k},
\tag{13}
$$

$$
I_m=
\begin{cases}
1,&\rho^m<\frac1M\sum_{j=1}^{M}\rho^j,\\
0,&\text{otherwise}.
\end{cases}
$$

$$
\hat I=\max\left(1-\sum_{m=1}^{M}I_m,0\right).
$$

令 $L_{\mathrm{fusion}}=-\mathbb E_{(Z,Y)}[\log\sigma(z)_y]$，令 $L_m=-\mathbb E_{(X_m,Y)}[\log\sigma(g^m(x_m))_y]$。与论文式（12）等价的实现形式为：

$$
L_{\mathrm{mib}}
=
\hat I\,L_{\mathrm{fusion}}
+
\sum_{m=1}^{M}I_m
\left(L_{\mathrm{fusion}}+L_m\right)
+
\mathrm{Const}.
\tag{12}
$$

常数项与类别数有关，但不产生梯度，实际训练中删除。Algorithm 1 在启用 modulation 时先计算 $\tilde\rho^m$，执行 TCM，再计算 $L_{\mathrm{mib}}$ 并用 SGD 更新全部可学习参数；未启用 modulation 时使用融合 logits 的普通分类损失。

TCM 由式（14）–（16）定义：

$$
H(T|X_m)=H(Y|X_m)=H(Y)-I(X_m;Y).
\tag{14}
$$

对优化强度高于平均值的强模态注入高斯噪声：

$$
\hat x_k^m=x_k^m+\epsilon,\qquad
\epsilon\sim\mathcal N(0,\operatorname{var}(\{x_k^m\})).
\tag{15}
$$

式（16）只对上一 epoch 训练 logits 已经预测正确的样本执行随机注入。对样本 $x_k^m$，$y_k$ 是数据中的真实标签，
$\tilde g^m$ 是上一 epoch 记录的 logits；只有上一 epoch 的预测类别满足
$\arg\max_c\sigma(\tilde g^m(x_k^m))_c=y_k$ 时才进入该条件；$\tilde\rho^m$
由上一 epoch 记录的 logits 计算，而不是由当前扰动 batch 即时估计。随后以随机值 $p_k^m$ 和模态级概率阈值
$p^m$ 决定是否注入噪声：

$$
p^m=
\frac{\min\left(
\frac{M\tilde\rho^m}{\sum_j\tilde\rho^j},\lambda
\right)}{\lambda},
$$

$$
\hat x_k^m=
\begin{cases}
x_k^m+\epsilon,&
\arg\max_c\sigma(\tilde g^m(x_k^m))_c=y_k,\
\tilde\rho^m>\frac1M\sum_j\tilde\rho^j,\
p_k^m<p^m,\\
x_k^m,&\text{otherwise}.
\end{cases}
\tag{16}
$$

其中 $p_k^m\in[0,1]$ 是每个样本独立抽取的随机值，$p^m$ 是由模态优化强度计算出的概率阈值；
$p_k^m$ 不是阈值本身。$\epsilon\sim\mathcal N(0,\operatorname{var}(\{x_k^m\}))$。

作者提供了音视频训练入口 [`main_AV.py:33,39,55–56,114–180`](https://github.com/QinYang79/IBML/blob/5f0d9e2042a6acd874f778d1222524dc32fc520e/main_AV.py#L33-L180)。默认 `add_noise=0`，调制区间为 `modulation_starts < epoch < modulation_ends`，默认即 $0<\text{epoch}<50$；只有在区间内且显式设置 `add_noise=1` 时才进入噪声分支。历史得分决定强弱模态，强模态还需历史预测正确并命中逐例随机掩码；同一模态批次共享噪声张量。弱模态损失则独立于 `add_noise`：区间内若 `aa<1` 加入音频分支损失，若 `av<1` 加入视频分支损失，最后与融合损失相加。因而在 epoch=1、`aa=1.2`、`av=0.8` 且默认参数下，不注入输入噪声，但优化目标为融合损失加视频损失。该入口仅作为音视频范围内历史读写和开关分支的源码证据，不改变论文对图文和 2D-3D 适用范围的陈述。

分类：Loss Function + Data/Optimization Strategy。BIO 直接改变目标函数，TCM 改变输入分布和模态任务复杂度。

## MIBF-Net

论文：*MIBF-Net: Multi-modal Information Balanced Fusion Network for Clinical Diagnosis via Patient Narratives and Lesion Image*，MICCAI 2025。

$$
D=\frac12[\mathrm{KL}(p\|q)+\mathrm{KL}(q\|p)]
$$

$$
L_{\mathrm{MP}}
=
\mathbb E[
0.6\lVert y-p\rVert_2
+0.4\lVert y-q\rVert_2
+0.1D\lVert y-r\rVert_2].
\tag{4--5}
$$

其中 $p,q,r$ 依次为图像、文本和融合预测，$D$ 只乘融合预测误差；原式中的 $\lVert\cdot\rVert_2$ 是二范数，不是平方二范数。以 $p=q=(0.8,0.2)$、$y=(1,0)$ 且 $D=0$ 为例，原式单模态项为 $\sqrt{0.08}$，平方误录会变成 $0.08$。图 2 与实验设置显示文本为 RANGM 检索知识后由 GPT-4 生成的第一人称患者叙述，不能当作真实主诉。该方法属于 Loss Weighting，不是梯度调制。

匿名仓库与同名 GitHub 实现尚未确认同源；同名代码使用三路 CE、系数 0.3/0.6/1.1，并将融合均值乘以 $\exp(D)$ 后再归约，不能替换论文公式。

## G2D

论文：*G²D: Boosting Multimodal Learning with Gradient-Guided Distillation*，ICCV 2025，DOI `10.1109/ICCV51701.2025.00387`。

$$
L_{\mathrm{G^2D}}
=
L_S+\alpha\sum_mL_{\mathrm{feat}}^m+\beta\sum_mL_{\mathrm{logit}}^m.
\tag{4}
$$

$$
L_{\mathrm{feat}}^m
=
\mathbb E\|\phi_s^m-\phi_t^m\|^2,
\qquad
L_{\mathrm{logit}}^m
=
\mathbb E[
\mathrm{KL}(\sigma(l_t^m)\|\sigma(l_s))
].
$$

式（5）用单模态教师对真实标签的平均 softmax 置信度计算 $\rho_t^m$。式（6）按每批置信度排序，并在对应 epoch 区间只开放排序中的第 $j$ 个模态；区间长度记为 $\tau_j$，末段才联合开放全部模态。式（7）定义二值门控：

$$
\kappa_q^m=
\begin{cases}
1,&m\in\mathcal M_q,\\
0,&m\notin\mathcal M_q.
\end{cases}
\tag{7}
$$

式（8）为：

$$
\theta_{q+1}^m
=
\theta_q^m-\eta\kappa_q^m
\mathbb E\left[
\frac{\partial L_{\mathrm{G^2D}}}{\partial\theta_q^m}
\right].
\tag{8}
$$

因此 G²D 同时属于 Loss Function 与 Gradient Manipulation。SMP 在训练前段逐个优先优化弱模态，最后联合训练所有模态。

## FGDL

论文：*Addressing Gradient Conflicts in Multimodal Fundus Disease Recognition with Fusion-Guided Learning*，MICCAI 2026。

$$
L_{\mathrm{fusion}}
=
\mathrm{CE}(
\mathrm{Fusion}(
\mathrm{SG}(F_{\mathrm{oct}}),
\mathrm{SG}(F_{\mathrm{cfp}})
),y).
\tag{4}
$$

若 $g_{\mathrm{fusion}}\cdot g_{\mathrm{uni}}<0$，则：

$$
g_{\mathrm{uni}}^*
=
g_{\mathrm{uni}}
-
\frac{g_{\mathrm{fusion}}\cdot g_{\mathrm{uni}}}
{\|g_{\mathrm{fusion}}\|^2}
g_{\mathrm{fusion}}.
\tag{5}
$$

$$
L_{\mathrm{total}}
=
L_{\mathrm{fusion}}
+\alpha(L_{\mathrm{oct}}+L_{\mathrm{cfp}}).
\tag{6}
$$

官方仓库固定为 `0e426e9a15f36f0026da3efc13d4cb72f8d81345`：

- [`train.py:16–35`](https://github.com/lxz8763/FGDL-Fundus/blob/0e426e9a15f36f0026da3efc13d4cb72f8d81345/train.py#L16-L35)：
  `project_conflicting_gradients()` 对每个参数张量分别计算融合梯度和单模态梯度；融合梯度作为参考向量，只有负点积时才投影修正单模态梯度。`multi_task`、`use_dgl`、`use_cagp` 均为 `store_true`，裸命令不启动该路径；
- [`train.py:293–296`](https://github.com/lxz8763/FGDL-Fundus/blob/0e426e9a15f36f0026da3efc13d4cb72f8d81345/train.py#L293-L296)：
  计算并反传 `unimodal_total_loss`；
- [`train.py:315–321`](https://github.com/lxz8763/FGDL-Fundus/blob/0e426e9a15f36f0026da3efc13d4cb72f8d81345/train.py#L315-L321)：
  收集 `fusion_grads` 并调用投影函数；
- [`train.py:326–330`](https://github.com/lxz8763/FGDL-Fundus/blob/0e426e9a15f36f0026da3efc13d4cb72f8d81345/train.py#L326-L330)：
  将融合梯度与投影后的单模态梯度写回 `param.grad`，融合模块可按保护开关只保留融合梯度；
- [`train.py:346`](https://github.com/lxz8763/FGDL-Fundus/blob/0e426e9a15f36f0026da3efc13d4cb72f8d81345/train.py#L346)：
  执行 `optimizer.step()`。在三开关同时开启的拼接头路径，融合特征被 detach，单模态梯度先清零，共享 `fc_out` 的写回随后以纯融合梯度覆盖该头的投影结果；这是固定提交上的静态推断，不能外推为作者所有实验配置的实际更新。

这是固定提交中逐参数张量的非对称梯度投影，不是简单的总损失加权。论文式（5）只定义向量投影，逐参数张量的粒度来自上述实现，分块内积与整体内积可能给出不同的冲突判定。

## RGM

论文：*Reconcile Gradient Modulation for Harmony Multimodal Learning*，AAAI 2026，DOI
`10.1609/aaai.v40i25.39267`。正式论文版本见 [AAAI Digital Library](https://doi.org/10.1609/aaai.v40i25.39267)，
方法见第 3 节 “Reconcile Gradient Modulation”及式（3）–（15）。

RGM 先以 Cumulative Gradient Energy（CGE）量化每个模态的累计优化贡献：

$$
E_k^{(T)}=\sum_{t=1}^{T}\left\|\eta_t g_k^{(t)}\right\|^2
\;=\sum_{t=1}^{T}\eta_t^2\left\|g_k^{(t)}\right\|^2 .
\tag{3}
$$

对模态对 $(i,j)$，Balance-nonConflict Plane（BCP）使用：

$$
w_i=\frac{E_i}{E_i+E_j},
\qquad
\bar w_{ij}=8w_iw_j-1\in[-1,1],
\tag{5}
$$

$$
c_{ij}=\frac{g_i^\top g_j}{\lVert g_i\rVert\lVert g_j\rVert}\in[-1,1].
\tag{6}
$$

**Energy-Aware Rebalancing（EAR）** 的 CGE 重标定为：

$$
r_i=\frac{\sum_{j=1}^{M}E_j}{M E_i},
\tag{7}
$$

$$
\tilde r_i=r_i^{(1+c_{ij})/2}.
\tag{8}
$$

**Synergistic Enhanced Projection（Syn）** 将梯度分为 $l$ 个对应块
$g_i=\mathop{\Vert}_{k=1}^{l}g_i^{(k)}$，并求解：

$$
\min_{\alpha_i^{(k)}}D_{\mathrm{dir}}
=\sum_{k=1}^{l}\left\|P_i^{(k)}-g_i^{(k)}\right\|^2,
\qquad
P_i^{(k)}=\alpha_i^{(k)}g_i^{(k)},
\tag{9}
$$

$$
\frac{\|P_i^{(k)}\|}{\|P_j^{(k)}\|}=\rho,
\qquad
\sum_{i=1}^{M}\|P_i^{(k)}\|
=\sum_{i=1}^{M}\|g_i^{(k)}\|.
\tag{10}
$$

数学一致性待核：按论文原式（10）记录的是范数和守恒，但式（11）的闭式系数直接对应平方范数约束；保留作者原公式，不擅自改写。对等权 $g_i=(1,0)$、$g_j=(-1,1)$ 的交换式更新，按式（13）得到的修正向量内积仍可为 $-1/9$，因此这里应描述为目标正交化而非已证明的严格正交。

其闭式系数为：

$$
\alpha_i^{(k)}
=\frac{\sqrt{w_i\sum_{j=1}^{M}\|g_j^{(k)}\|^2}}
{\|g_i^{(k)}\|}.
\tag{11}
$$

**Conflict Orthogonalization Projection（Orth）** 对冲突模态求最小扰动正交化：

$$
\tilde g_i=g_i+O_i,\qquad
\min_{O_i,O_j}w_i\|O_i\|^2+w_j\|O_j\|^2
\quad\text{s.t.}\quad
\tilde g_i^\top\tilde g_j=0,
\tag{12}
$$

$$
O_i=-\frac{w_j(g_i^\top g_j)}
{w_i\|g_j\|^2+w_j\|g_i\|^2}\,g_j .
\tag{13}
$$

SynOrth Grad 使用 BCP 的软门控：

$$
\gamma_g=\sigma(qc_{ij}),
\qquad
\gamma_l^{(k)}=\sigma(qc_{ij}^{(k)}),
\qquad
q=4\bar w_{ij},
\tag{14}
$$

$$
g_i^{\mathrm{mod}}
=\tilde r_i\mathop{\Vert}_{k=1}^{l}
\left[\gamma_l^{(k)}P_i^{(k)}
+\left(1-\gamma_l^{(k)}\right)g_i^{(k)}\right]
+\left(1-\gamma_g\right)O_i .
\tag{15}
$$

因此 RGM 的主分类为 Gradient Manipulation；EAR 属于 Gradient Rescaling。
它不替换任务损失，而是在参数梯度层执行 EAR、Syn、Orth 及其软组合更新。

## On-the-Fly

论文：*On-the-Fly Modulation for Balanced Multimodal Learning*，IEEE TPAMI 2025。

### OPM

OPM 是前向调制。令 $s_{t,b}^m$ 为第 $b$ 个样本中模态 $m$ 的真类 softmax 得分，先取批内和
$S_t^m=\sum_b s_{t,b}^m$，再对逐对比值求平均：

$$
\rho_t^m=
\frac{1}{M-1}\sum_{j\ne m}\frac{S_t^m}{S_t^j}.
\tag{6--7}
$$

两模态时这与总和之比相同；三模态时不能改写成 $\displaystyle \frac{S_t^m}{\left(\frac1{M-1}\right)\sum_{j\ne m}S_t^j}$。例如 $(S^1,S^2,S^3)=(0.4,0.2,0.8)$ 时，模态 1 的逐对平均为 $1.25$，而 $\displaystyle \frac{S^1}{\left(\frac12\right)(S^2+S^3)}=0.8$，会翻转阈值 $1$ 两侧的分支。

式（8）对主导模态执行动态丢弃：

$$
q_{t+1}^m=
\begin{cases}
q_{\mathrm{base}}(1+\lambda z(\rho_t^m)),
&\rho_t^m>1,\\
0,&\text{otherwise}.
\end{cases}
\tag{8}
$$

OPM 的干预位置是 forward feature dropout，不改变损失函数和梯度公式。

### OGM

OGM 是反向梯度调制。式（11）：

$$
k_t^m=
\begin{cases}
1-\alpha z(\rho_t^m),&\rho_t^m>1,\\
1,&\text{otherwise}.
\end{cases}
\tag{11}
$$

式（12）：

$$
\theta_{t+1}^m
=
\theta_t^m-\eta k_t^m\nabla_{\theta^m}L(\theta_t^m)+\xi_t',
\qquad
\xi_t'\sim
\mathcal N\left(
0,\frac{(k_t^m)^2\eta^2\Sigma}{|B_t|}
\right).
\tag{12}
$$

加入额外噪声补偿后，Algorithm 2 使用：

$$
\theta_{t+1}^m
=
\theta_t^m-\eta\left(k_t^m\tilde g(\theta_t^m)+h(\theta_t^m)\right).
\tag{16}
$$

其中 $h(\theta_t^m)$ 为按论文规定协方差采样的额外高斯噪声。论文式（16）–（17）给出 $\operatorname{Cov}(h)=\Sigma/|B_t|$；若与缩放 SGD 噪声独立，总更新噪声协方差为 $((k_t^m)^2+1)\eta^2\Sigma/|B_t|$。

论文还将调制系数解释为改变 SGD 噪声协方差，式（14）–（15）给出普通与调制后的噪声形式；式（16）–（17）进一步加入额外高斯噪声。若 $h$ 与缩放 SGD 噪声独立，$\operatorname{Cov}(h)=\Sigma/|B_t|$ 时总更新噪声协方差为 $((k_t^m)^2+1)\eta^2\Sigma/|B_t|$。Algorithm 2 的顺序为：计算 $\rho_t^m$、计算 $k_t^m$、反传得到 $\tilde g$、采样 $h$、执行更新。

## M-SAM

论文：*Modality-Aware SAM: Sharpness-Aware-Minimization Driven Gradient Modulation for Harmonized Multimodal Learning*，NeurIPS 2025。

Algorithm 1 首先以 Shapley contribution 得到模态权重 $v_m$，选择：

$$
m_d=\arg\max_m v_m,
$$

并分解：

$$
L_d(\theta_t)=v_dL(\theta_t),
\qquad
L_s(\theta_t)=\sum_{m\ne d}v_mL(\theta_t).
$$

主导损失扰动（按 Algorithm 1 排除主导项后的普通梯度求和）：

$$
\epsilon_t^d
=
\rho
\frac{\nabla L_d(\theta_t)}
{\|\nabla L_d(\theta_t)\|_2}.
$$

最终组合更新：

$$
\theta_{t+1}
=
\theta_t-\eta_t
\left[
\nabla L_d(\theta_t+\epsilon_t^d)
+
\nabla L_s(\theta_t)
+
\lambda\theta_t
\right].
\tag{12}
$$

M-SAM 不是“套用经典 SAM”，而是只对 Shapley 选出的主导模态执行 sharpness-aware perturbation，再与非主导模态普通梯度组合。

## CMoB

论文：*CMoB: Modality Valuation via Causal Effect for Balanced Multimodal Learning*，NeurIPS 2025。

样本 benefit 式（1）要求融合预测正确且置信度不低于对应单模态；式（3）计算 ITE，式（4）得到模态贡献 $\Phi(x_i^j)$。Algorithm 1 的前 $e<F$ 个 epoch 使用原始训练数据，随后才依据贡献构造优化数据集，因此 $e=F$ 已进入优化数据集分支，不能把边界归入前半程。式（5）中的强模态前半程 $R_e=0$ 表示保留原输入。

作者固定提交的音视频实现 [`CMoB.py:98–153`](https://github.com/perpetual1859/CMoB/blob/517e1aa4e5bd97010f846649f89e3837fd8a41a9/CMoB.py#L98-L153) 按本路、融合和另一路的正确性计算 $(\text{本路}+\text{融合}-\text{另一路})/2$：融合预测正确记 2 分，音频和视频单路各记 1 分，再按式中符号组合。三者均正确且满足论文置信度条件时，论文贡献为 $2$，代码计分为 $1$。代码未见论文式（1）的同样置信度比较，因此实现贡献的尺度不能直接当作论文 $\Phi$：

$$
Re(x_i^j)=
\begin{cases}
f_{Re}(1-\Phi(x_i^j))\operatorname{Mask}(\Phi(x_i^j)),
&\Phi(x_i^j)\le1,\\
0,&\Phi(x_i^j)>1,\ e\le E/2,\\
\alpha\operatorname{Mask}(1-\Phi(x_i^j)),
&\Phi(x_i^j)>1,\ e>E/2.
\end{cases}
\tag{5}
$$

固定提交在 warmup-1 轮后构造增强数据加载器；`datasets/dataloader.py:206–258` 按贡献区间追加 1、2、3 份样本：$(0.4,1]$、$(-0.1,0.4)$、$(-\infty,-0.1)$。由于 2/1/1 计分并除以 2，代码贡献只能取半整数，$0.4$ 和 $-0.1$ 在该计分下不可达。视频增强副本带 `drop=1`，`mask` 取 1、2、3 时分别使用 0.1、0.4、0.7 的空间遮挡率，并在融合前将音频特征清零；音频增强副本带 `drop=2`，在融合前将视觉特征清零而保留音频特征。这里的源码重采样、特征清零和掩码分支不同于论文中概括的 time/spatial masking。主分类为 Data Augmentation / Training Strategy。
