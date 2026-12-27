# CVPR 2025 多模态训练目标

页码和式号按链接中的 arXiv 全文，维度用等价的批量记号表示。代码核对基于所链接提交的静态阅读。

## 652 · Align-KD

Align-KD: Distilling Cross-Modal Alignment Knowledge for Mobile Vision-Language Large Model Enhancement · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Feng_Align-KD_Distilling_Cross-Modal_Alignment_Knowledge_for_Mobile_Vision-Language_Large_Model_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2412.01282#page=5)

把教师首层文本对视觉的注意力传给小模型。每个头的注意力块为 $M\times N$（文本、视觉序列长度），视觉表示为 $N\times d_T$ 和 $N\times d_S$。按文本维求和取前 $K$ 个位置 $J$，投影后同位置回归，无负采样。第 5–6 页式（1）–（7）可合写为

$$
L=L_{\rm Sup}+\mathrm{MSE}(P_a A_T,A_S)+\mathrm{MSE}(P_v V_T,V_S)
+\lambda\,\mathrm{MSE}(P_v V_T[J],V_S[J])+D_{\rm KL}(p_S\Vert p_T).
$$

论文设 $\lambda=0.1$。复用时需对齐图像 token 位置和词表，并明确蒸馏方向。[get_v_loss、get_distil_loss、compute_loss](https://github.com/fqhank/CVPR2025_Align-KD/blob/7dc7f69d6624c09f2b2326babe2606283aad4a12/mobilevlm/train/trainer.py#L305-L390) 默认 $K=16$，重点与全量视觉误差直接相加，输出项实际计算 $-\sum p_T\log p_S$，与式（6）的梯度方向有差异。

## 655 · COSMOS

COSMOS: Cross-Modality Self-Distillation for Vision Language Pre-training · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Kim_COSMOS_Cross-Modality_Self-Distillation_for_Vision_Language_Pre-training_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2412.01814#page=4)

用动量教师的全局图文表示监督学生的跨模态表示。每个视图含 $B\times d$ 特征，配对图文或同样本不同视图为正，批中其余样本为负。设 $S(X,Y)$ 为相似度矩阵 $XY^\top/\tau$ 按行、列分别对对角标签算交叉熵再平均，$\tau$ 可学习。第 4 页式（3）–（7）给出

$$
L=S(\mathrm{CLS}_s,\mathrm{EOT}_s)+\tfrac14\sum_{h\in\{h_I,h_T\}}\sum_{t\in\{\mathrm{CLS}_t,\mathrm{EOT}_t\}}S(h,t).
$$

$h_I,h_T$ 由学生用另一模态的 token 做交叉注意力得到。复用时应保留教师停梯度和裁剪范围。[COSMOSLoss.forward](https://github.com/ExplainableML/cosmos/blob/c80348f08e9b02c5a81adadd7dce486b3c284b78/src/open_clip/loss.py#L176-L207) 四项等权，可另设蒸馏尺度。学生 CLIP 项只取前两个全局图像视图，局部图像裁剪仅参与蒸馏。

## 684 · SymDPO

SymDPO: Boosting In-Context Learning of Large Multimodal Models with Symbol Demonstration Direct Preference Optimization · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Jia_SymDPO_Boosting_In-Context_Learning_of_Large_Multimodal_Models_with_Symbol_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2411.11909#page=4)

把 $N$ 个图文问答示例的答案换成无语义符号，迫使模型读图并推断上下文映射。每批 $B$ 个上下文各配两条可变长回答，序列对数概率组成 $B\times2$ 矩阵。正确映射符号为 $y_w$，同类错误答案或其他符号为 $y_l$。第 4 页式（1）–（4）的最终偏好目标为

$$
r(y)=\log\frac{\pi_\theta(y\mid x)}{\pi_{\rm ref}(y\mid x)},\qquad
L_S=-\mathbb E\log\sigma\big[\beta(r(y_w)-r(y_l))\big].
$$

复用时须保证示例能唯一确定符号映射。[DPOTrainer.dpo_loss](https://github.com/hongruijia/SymDPO/blob/31b672a74be6272c65e14ae7542b8dc1687a5087/trl/trainer/dpo_trainer.py#L735-L773) 实现偏好项，[训练汇总](https://github.com/hongruijia/SymDPO/blob/31b672a74be6272c65e14ae7542b8dc1687a5087/trl/trainer/dpo_trainer.py#L952-L964) 还将优选回答的监督项加入 $\alpha L_S+\gamma L_{\rm SFT}$。[入口默认值](https://github.com/hongruijia/SymDPO/blob/31b672a74be6272c65e14ae7542b8dc1687a5087/open_flamingo/train/train_dpo.py#L358-L375) 为 $\beta=0.1,\alpha=\gamma=1$，具体运行可覆盖。

## 651 · AesthetiQ / AAPA

AesthetiQ: Enhancing Graphic Layout Design via Aesthetic-Aware Preference Alignment of Multi-modal Large Language Models · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Patnaik_AesthetiQ_Enhancing_Graphic_Layout_Design_via_Aesthetic-Aware_Preference_Alignment_of_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2503.00591#page=4)

从画布大小、文本和图像元素预测离散坐标。每个布局输出 $M$ 个位置 token，按式（4）的索引 $0,\ldots,K$，概率表为 $M\times(K+1)$（原文附近另写 $K$ 维）。先对 $S$ 个样本做教师强制训练，再让评审模型比较两张渲染图，把优选与落选的坐标序列分别记为 $w,r$。第 4–5 页式（4）–（7）为

$$
L_{\rm CE}=-\frac1S\sum_{i=1}^{S}\sum_{j=1}^{M}\log \hat p_{ij}(y_{ij}),\qquad
L_{\rm AAPA}=-\log\sigma\!\left(0.1\left[\log\frac{\pi_M(w)}{\pi_{\hat M}(w)}-\log\frac{\pi_M(r)}{\pi_{\hat M}(r)}\right]\right).
$$

两阶段顺序优化，$\hat M$ 为参考策略。复用时需保存渲染图与坐标序列的对应关系，并核对坐标词表端点。全文和 [GitHub 标题检索](https://github.com/search?q=AesthetiQ+layout&type=repositories) 未定位可核对的作者训练代码。

## 654 · CAV-MAE Sync

CAV-MAE Sync: Improving Contrastive Audio-Visual Mask Autoencoders via Fine-Grained Alignment · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Araujo_CAV-MAE_Sync_Improving_Contrastive_Audio-Visual_Mask_Autoencoders_via_Fine-Grained_Alignment_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2505.01237#page=3)

以视频帧为中心截取音频窗，同步的帧与音频窗作正对，批内其他音频窗作负例。对两组 $N\times d$ 全局表示计算余弦相似度 $s_{ij}$。第 3–4 页式（1）–（4）及式（4）后总目标为

$$
L=-\frac{\lambda_c}{N}\sum_i\log\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}
+\frac{\lambda_r}{N}\sum_i\left(L_i^a+L_i^v\right).
$$

$L_i^a,L_i^v$ 各自对被遮挡的频谱块、图像块计算均方误差。式（1）介绍基线，§3.3–3.4 通过时间窗和独立全局 token 改进配对和表征。复用时需统一时间戳和窗边界。[forward_contrastive](https://github.com/edsonroteia/cav-mae-sync/blob/c53c2897790b919fc4c84e98ea5beeca913f56ad/src/models/cav_mae_sync.py#L438-L455) 按音频行、视频列归一化，默认单向，$\tau=0.05$。[forward](https://github.com/edsonroteia/cav-mae-sync/blob/c53c2897790b919fc4c84e98ea5beeca913f56ad/src/models/cav_mae_sync.py#L494-L540) 签名默认 $\lambda_c=0.01,\lambda_r=1$，论文与放大基线比较时取 $\lambda_c=0.1$。

## 666 · MLRG

Enhanced Contrastive Learning with Multi-view Longitudinal Data for Chest X-ray Report Generation · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Enhanced_Contrastive_Learning_with_Multi-view_Longitudinal_Data_for_Chest_X-ray_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2502.20056#page=4)

用多视图胸片和历次检查学习报告生成。$M$ 张图各有 $p\times d$ 视觉特征，同次检查的其他视角共享正例质量，排除自身，单视图检查跳过该项。融合后 $B$ 组图文形成 $B\times B$ 相似度矩阵，同次检查或报告完全相同为正，其余为负。第 4–5 页式（2）–（9）用 $H$ 表示行交叉熵，写作

$$
L_{\rm pre}=\frac1K\sum_{i:m_i\ne1}H(p_i,q_i)+
\frac1B\sum_i\left[H(p_i^g,q_i^{v\to r})+H(p_i^g,q_i^{r\to v})\right].
$$

$K$ 为有效锚点数，两种温度均为 0.5。第二阶段以报告 token 交叉熵训练生成器。复用时核对检查标识与报告相等判据。[multiple_positive_contrastive_learning 与 global_alignment_loss](https://github.com/mk-runner/MLRG/blob/05626ad3f14fdf608b4555f87a0d8f2387ec8f49/models/model_pretrain_finetune_v0905_ablation.py#L248-L313) 的图图正例取传入 ID 或报告相等，图文标签按传入 ID 构造，双向取均值，式（8）则相加。[forward](https://github.com/mk-runner/MLRG/blob/05626ad3f14fdf608b4555f87a0d8f2387ec8f49/models/model_pretrain_finetune_v0905_ablation.py#L408-L432) 另有可选局部损失。

## 660 · DART

DART: Disease-aware Image-Text Alignment and Self-correcting Re-alignment for Trustworthy Radiology Report Generation · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Park_DART_Disease-aware_Image-Text_Alignment_and_Self-correcting_Re-alignment_for_Trustworthy_Radiology_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2504.11786#page=4)

用疾病标签约束报告检索，再校正初稿与胸片之间的语义偏差。图像和报告编码为 $d\times e$，式（9）以配对报告为正、未配对样本为负，双向 CLIP 项 $L_{\rm con}$ 的分母来自长度 $q$ 的训练队列，温度可学习。第 4–5 页式（4）–（8）和第 11 页式（9）–（10）给出两阶段目标

$$
L_1=L_{\rm con}+L_{\rm cls}+L_{\rm gen}+\frac{10}{3}\sum_{i=1}^3\mathrm{CE}(y,y_{\bar T}^{i}),\qquad
L_2=L_{\rm gen}+5[1-\cos(f^*_{\hat T},f_I)].
$$

$y_{\bar T}^{i}$ 是检索前 3 条文本的疾病标注，$L_{\rm gen}$ 是生成交叉熵。由 $\Psi\in\mathbb R^{2\times e}$ 作键和值校正初稿特征。复用时须检查式（4）的梯度路径，硬检索后仅用两端固定标签算误差，无法直接对检索分数求导。全文和 [GitHub 标题检索](https://github.com/search?q=%22Disease-aware+Image-Text+Alignment%22&type=repositories) 未确认作者实现，具体梯度处理待核。

## 676 · RGB-D 两阶段对比掩码预训练

Multi-Modal Contrastive Masked Autoencoders: A Two-Stage Progressive Pre-training Approach for RGBD Datasets · [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Jamal_Multi-Modal_Contrastive_Masked_Autoencoders_A_Two-Stage_Progressive_Pre-training_Approach_for_CVPR_2025_paper.html) · [作者全文](https://arxiv.org/pdf/2408.02245#page=4)

作者预印本题为 *A Two-Stage Progressive Pre-training using Multi-Modal Contrastive Masked Autoencoders*。先在配准的 RGB 和深度图上对齐 $N\times d$ 的图块特征，同位置为正，其他位置为负。令 $S=Z_{\rm RGB}Z_D^\top/\tau$，特征按行归一化，温度固定。第 4–5 页式（1）–（6）按正文所述双向取均值

$$
L_1=\tfrac12[\mathrm{CE}(S,I_N)+\mathrm{CE}(S^\top,I_N)],\qquad
L_2=\alpha L_{\rm depth}+\beta L_{\rm denoise}+\gamma L_{\rm distill}.
$$

遮挡深度块计算重建 MSE，可见块计算噪声预测 MSE，最大池化特征用 Smooth L1 向第一阶段蒸馏。第 13 页表 13 取 $\alpha=\gamma=1$，ScanNet 和 SUN RGB-D 的 $\beta$ 分别为 0.01、0.1。复用时应区分此权重和式（4）同名的 Smooth L1 阈值 2.0。全文和 [GitHub 标题检索](https://github.com/search?q=%22Multi-Modal+Contrastive+Masked+Autoencoders%22&type=repositories) 未定位可核对的作者训练代码。
