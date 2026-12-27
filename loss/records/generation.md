# Generation 方法记录

[返回方法索引](../generation.md) · 四篇均核对论文原页与论文链接的作者仓库。代码结论来自固定提交的静态检查，实验结果未复现。

## ASLDM

*Anatomy-Aware Sketch-Guided Latent Diffusion Model for Orbital Tumor Multi-Parametric MRI Missing Modalities Synthesis*，[IEEE TMI 45(5)，2026 年 5 月](https://doi.org/10.1109/TMI.2025.3648852)，期刊版第 2144–2145 页，III.D、IV.A–B。

眼眶肿瘤 OTTS-MI 的五个序列为 T1WI、T2WI、T1CE、DWI、ADC，另在 BraTS2024 四序列子集验证。式（5）–（8）用 $m_i=1$ 表示序列可用，保留编码后的潜变量，用 $m_i=0$ 表示缺失，以高斯噪声初始化。肿瘤分割、解剖轮廓与模态可用性组成条件 $c$。条件 U-Net 预测噪声并恢复缺失潜变量，VAE 解码得到 $\hat X_i$。

先训练 VAE 100 轮。第二阶段的缺失模态课程从前 20 轮缺一路开始，此后每 20 轮增加一路，论文写明第 80 轮起保持四路缺失。该时间表只支持与当前缺失数量相符的配置。式（10）的重建、KL、感知和对抗项按实验权重写为

$$
L_{\mathrm{VAE}}=L_{\mathrm{recon}}+10^{-6}L_{\mathrm{KL}}+L_{\mathrm{perc}}+0.5L_{\mathrm{adv}}.
$$

重建采用 L1，感知项使用 RadImageNet 预训练的 ResNet 特征，预热后加入 PatchGAN 最小二乘对抗项。第二阶段冻结 VAE 编码器，联合训练 U-Net 与融合模块 200 轮。论文明确了编码器的冻结状态，解码器是否更新仍待核实。

下式合并转写式（11）–（14）。令 $S=\sum_i m_i$，$M_i$ 是逐像素空间掩码，$\epsilon_i$ 是噪声真值。按印刷式，$S$ 是可用模态指示量之和；若正文“缺失模态监督”的文字为准，分母应改用缺失模态数，两者在仅一路可用时分别为 $1$ 与 $4$。

$$
\begin{aligned}
L_{\mathrm{diff}}&=\frac1S\sum_{i=1}^{M}m_i
\left\|\epsilon_\theta(z_i^{(t)},t,c)-\epsilon_i\right\|_2^2,\\
L_{\mathrm{L1}}&=\frac1S\sum_{i=1}^{M}m_i
\left\|\hat X_i\odot M_i-X_i\odot M_i\right\|_1,\\
L_{\mathrm{SSIM}}&=\frac1S\sum_{i=1}^{M}m_i
\left(1-\mathrm{SSIM}(\hat X_i,X_i)\right),\\
L_{\mathrm{ASLDM}}&=L_{\mathrm{diff}}+L_{\mathrm{L1}}+L_{\mathrm{SSIM}}.
\end{aligned}
$$

**掩码方向存在冲突。** 正文称噪声和 SSIM 仅监督缺失模态。取 $m=(1,0)$，按印刷式三项都只取可用的第一路。若按文字解释噪声与 SSIM，需要同时核对分子掩码和归一化计数。空间掩码 $M_i$ 仅见于 L1，无法解释另两项的矛盾，训练端仍待核实。

[作者推理入口](https://github.com/zltshadow/ASLDM/blob/555279e607c7e8d51274c1d9ddb9e082326f0f8b/test.py#L183-L249)对可用序列保留编码，对缺失序列采样噪声，每一步重新拼入可用潜变量。`missing_code` 的 1 表示可用，另建的 `mask_target` 以 1 标缺失。该提交只提供推理流程，训练端究竟用了哪种掩码仍待核实。

## Q-MMTN

*Q-Space Guided Multi-Modal Translation Network for Diffusion-Weighted Image Synthesis*，[IEEE TMI 45(3)，2026 年 3 月](https://doi.org/10.1109/TMI.2025.3618683)，期刊版第 1171–1172 页，III.B–C。

模型以 b0、T1 和 T2 为输入，在给定 q 空间坐标 $\vec q$ 下合成指定 b 值与梯度方向的 $x_{bn}$。GUSTO、ABCD、HCP 和 BCAS 分别训练和测试。$x_{bn}^{*}$ 为匹配的真实 DWI，$x_{b0}$ 为基线图像。式（10）随采集条件切换参照图像。

$$
\mathcal L_{\mathrm{rec}}=
\begin{cases}
\mathbb E[\|x_{bn}-x_{bn}^{*}\|_1],& b>0,\\
\mathbb E[\|x_{bn}-x_{b0}\|_1],& b=0.
\end{cases}
$$

式（11）用预训练 VGG16 提取查询位置的 $C$ 维特征及其邻域 $N_p$ 个位置的特征。记二者为 $f_i$ 与 $F_i\in\mathbb R^{C\times N_p}$，则 $G_{\mathrm{ac}}(x_i)=f_i^\top F_i$ 是局部相似度向量。

$$
\mathcal L_{\mathrm{ac}}=
\|G_{\mathrm{ac}}(x_{bn})-G_{\mathrm{ac}}(x_{bn}^{*})\|_1.
$$

式（9）把真实样本记为 $y_{bn}$，判别器编码端评估整体，解码端评估像素。以下保留原文真实项与合成项的对数方向，并将式（12）代入实验权重。

$$
\begin{aligned}
\mathcal L_{\mathrm{adv}}^k
&=\mathbb E[\log(1-D_k(y_{bn},\vec q))]
+\mathbb E[\log D_k(x_{bn},\vec q)],\quad k\in\{\mathrm{enc},\mathrm{dec}\},\\
\mathcal L&=\mathcal L_{\mathrm{adv}}^{\mathrm{enc}}+\mathcal L_{\mathrm{adv}}^{\mathrm{dec}}
+100\mathcal L_{\mathrm{rec}}+100\mathcal L_{\mathrm{ac}}.
\end{aligned}
$$

**实现差异。** [训练数据加载](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/data/dwi_loader.py#L47-L54)调用[条件增强](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/data/augmentation.py#L21-L27)，以 0.1 概率将 b 值置零并用基线替换目标。[重建函数](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/mains/trainer.py#L77-L82)将全部绝对误差之和除以目标非零元素数加 $10^{-10}$。[感知项](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/models/networks.py#L511-L530)直接比较 VGG16 的 `relu3_3` 特征，使用平均 L1，省去了局部内积。VGG 的[冻结语句被注释](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/models/networks.py#L457-L472)，[生成器优化器](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/mains/trainer.py#L30-L36)只更新生成器参数。

[默认配置](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/configs/smri2dwi.yaml#L25-L54)设三项权重为 100、100、1，采用 [LSGAN 的 MSE](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/models/networks.py#L235-L236)。[判别器](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/models/networks.py#L371-L395)更新时将合成图脱离计算图，真实目标为 1、合成目标为 0，生成器则以 1 为目标。[训练模块](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/mains/trainer.py#L131-L178)以索引 0 作为合成样本，并从其余索引抽取另一张真实样本与条件，默认 `n_dwi=2`，因此至少需要两路 DWI。训练模块对全局和局部损失取平均，每次清零并尝试更新生成器，偶数迭代另更新判别器，符合论文设定的 2∶1 调度。实际梯度路径有疑点。判别器步关闭生成器梯度，下一次调用在生成器前向之后才重新开启。若外部驱动未提前恢复，下一步的生成器参数可能收不到梯度。仓库[要求自备训练驱动](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/README.md#L28)，实际更新比例待运行核实。

## MMDM

*Diffusion-based Multi-modal MR Fusion for TOF-MRA Image Synthesis*，[MICCAI 2025](https://doi.org/10.1007/978-3-032-05325-1_17)，[会议 PDF](https://papers.miccai.org/miccai-2025/paper/0751_paper.pdf) 第 5–6 页，2.2–2.3。

140 名患者每人具有 T1W、T2W、FLAIR 和 TOF-MRA。前三路各自预测目标血管图 $x_0$，再经跨模态融合给出第四个预测。四路均计算原图误差和正反两个方向的最大强度投影（MIP）误差，借助跨切片高信号约束血管连续性。

式（5）–（6）与图 2 采用累积投影。式（6）的求和项内写作切片区间 $0{:}j$，逐字相加会遇到区间长度变化。下式按[作者实现](https://github.com/taozh2017/MMDM-Syn/blob/74dcea2a89bb58c6a0ac502b9c5f45369fcf880c/utils/loss.py#L27-L62)写出固定像素处的计算。$u$ 是任一路预测，$R_j$ 是 Gumbel 噪声，$\tau$ 是温度。

$$
P_i(x_0)=\max_{0\le j\le i}x_{0,j},\qquad
\hat P_i(u)=\sum_{j=0}^{i}
\frac{\exp((u_j+R_j)/\tau)}{\sum_{k=0}^{i}\exp((u_k+R_k)/\tau)}u_j.
$$

反向投影从末张切片累积。记 $D$ 为 MSE，$d$ 表示累积方向。将式（7）的混合损失简记为 $H$，用 $u_0$ 表示融合预测，$u_m$ 表示序列 $m$ 的预测。式（11）展开为

$$
\begin{aligned}
H(u)&=D(u,x_0)+\sum_{d\in\{+,-\}}D(\hat P^d(u),P^d(x_0)),\\
L_{\mathrm{total}}&=\frac{H(u_0)}{2\sigma_0^2}
+\sum_{m\in\{\mathrm{T1},\mathrm{T2},\mathrm{FLAIR}\}}
\frac{H(u_m)}{2(\sigma_m^2+\delta_t)}+C,\\
C&=\log(1+\sigma_0^2)+\sum_m\log(1+\sigma_m^2+\delta_t).
\end{aligned}
$$

四个 $\sigma$ 均可学习。单模态分支额外计入扩散方差 $\delta_t$，在固定 $\sigma_m$ 时，方差越大，该分支误差系数越小。融合项的系数只取决于 $\sigma_0$。

**实现差异。** [训练入口](https://github.com/taozh2017/MMDM-Syn/blob/74dcea2a89bb58c6a0ac502b9c5f45369fcf880c/train.py#L8-L58)读取[配置](https://github.com/taozh2017/MMDM-Syn/blob/74dcea2a89bb58c6a0ac502b9c5f45369fcf880c/options.yaml#L1-L24)，每批 4 个样本，每组 5 张切片，温度 0.75。[前向](https://github.com/taozh2017/MMDM-Syn/blob/74dcea2a89bb58c6a0ac502b9c5f45369fcf880c/model/BrownianBridge/BrownianBridge.py#L91-L126)逐样本抽时间步，却用 `variance_t[t[0]]` 给整批的三个单模态损失加权。各路 MSE 已取均值，批内时间步不同时，首个样本决定整批的方差修正。[权重模块](https://github.com/taozh2017/MMDM-Syn/blob/74dcea2a89bb58c6a0ac502b9c5f45369fcf880c/utils/loss.py#L65-L81)把四个参数初始化为 1。[Lightning 训练步](https://github.com/taozh2017/MMDM-Syn/blob/74dcea2a89bb58c6a0ac502b9c5f45369fcf880c/model/plmodel.py#L24-L34)返回保留梯度的总损失，Adam 联合更新单模态网络、融合网络与权重参数，仅日志分量脱离计算图。

## UniSpine-GS

*UniSpine-GS: An Efficient Physics-Aware Gaussian Framework for Cross-Modality Multi-view Spine Image Synthesis*，[MICCAI 2026](https://doi.org/10.1007/978-3-032-38189-7_55)，[会议 PDF](https://papers.miccai.org/miccai-2026/paper/5041_paper.pdf) 第 4–6 页，2.3–3.1。

CTSpine3D 和 FeSpine3D 分别提供脊柱 CT 与胎儿三维超声体数据。每个体数据按已知几何生成 50 个训练投影和 50 个错开角度的测试投影。训练与损失加权均在单一成像域内逐体进行，两种成像域分别验证新视角合成；跨域配对翻译的有效性仍待验证，因此这里将其作为迁移参照，不作为直接的跨模态监督证据。

式（6）–（7）从训练参考投影 $I$ 提取 Sobel 梯度幅值 $E$ 与高斯模糊高频残差 $H$，以结构图 $A$ 的第 $q$ 分位数形成软门控 $G$。$r(t)$ 是线性预热比例。

$$
A=\operatorname{Normalize}(E+\lambda_{\mathrm{hf}}H),\qquad
w=1+\alpha r(t)G\odot A.
$$

令 $e(p)=\hat I(p)-I(p)$ 为渲染残差，$\rho$ 为 Charbonnier 惩罚。式（8）–（9）把结构权重限于像素残差项。

$$
\begin{aligned}
\mathcal L_{w\text{-charb}}&=\frac{\sum_p w(p)\rho(e(p))}{\sum_p w(p)+\delta},\\
\mathcal L&=(1-\lambda_{\mathrm{dssim}})\mathcal L_{w\text{-charb}}
+\lambda_{\mathrm{dssim}}(1-\mathrm{SSIM}(\hat I,I)).
\end{aligned}
$$

**实现核对。** [默认参数](https://github.com/orangeisland66/UniSpine-GS/blob/137f4405fb2cb651ad245be13de53d8ae0b032f7/arguments/__init__.py#L87-L98)开启结构加权与自适应门控，$\lambda_{\mathrm{hf}}=0.5$，$\alpha=0.8$，$q=0.85$，$\lambda_{\mathrm{dssim}}=0.2$。[训练入口](https://github.com/orangeisland66/UniSpine-GS/blob/137f4405fb2cb651ad245be13de53d8ae0b032f7/train.py#L82-L128)将参考图算出的结构图脱离计算图，将分位数阈值限制在 $[0,0.98]$，再将超阈部分线性映射并截断到 $[0,1]$。前 2000 步 $w=1$，随后 5000 步线性升至全强度。[像素归约](https://github.com/orangeisland66/UniSpine-GS/blob/137f4405fb2cb651ad245be13de53d8ae0b032f7/utils/loss_utils.py#L13-L23)使用 $\rho(e)=\sqrt{e^2+10^{-6}}$ 和 $\delta=10^{-6}$，关闭结构加权时直接取均值。总损失通过渲染器反传，[优化器在末次迭代之前执行更新并清零](https://github.com/orangeisland66/UniSpine-GS/blob/137f4405fb2cb651ad245be13de53d8ae0b032f7/train.py#L158-L171)，更新对象是高斯表示参数。
