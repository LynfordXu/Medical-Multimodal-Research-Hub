# CVPR 2026 多模态损失笔记

式号与页码对应各卡片链接的全文。代码按固定提交静态核对，复用建议属于迁移设想。

## 856 · FALCON

FALCON: False-Negative Aware Learning of Contrastive Negatives in Vision-Language Alignment · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_FALCON_False-Negative_Aware_Learning_of_Contrastive_Negatives_in_Vision-Language_Alignment_CVPR_2026_paper.html) · [全文](https://arxiv.org/pdf/2505.11192v1#page=6)

**难负例调度**　预印本题名末词为 Pretraining。表 5 的图文嵌入各为 $96\times256$。配对图文为正，调度器根据候选相似度分布抽取难度分位数来组批，批内再为匹配任务选最相似的错配项。第 6 页 §3.3 无编号式及算法 1 给出调度目标。

$$
L_{\rm VLP}=L_{\rm ITC}+L_{\rm ITM}+L_{\rm MLM},\qquad
\max_\phi\mathbb E_{\pi_\phi}\!\left[\Delta_k\right],\quad
\Delta_k=L_{\rm MLM}(\theta_k)-L_{\rm MLM}(\theta_{k+1}).
$$

**实现与复用**　同一种掩码下的损失下降量给采样动作加权。实现对入选索引的对数概率求和，乘以 $-\Delta_k$ 后最小化。迁移到相似影像报告时可记录同患者误负例率，检验调度器是否学会避开重复检查。[Pretrain.py · train_grouping](https://github.com/ku-dmlab/FALCON/blob/5fefc552e87ff6ed023bf170dc45d152b136f7d7/Pretrain.py#L273-L307)

## 975 · MUST

MUST: Modality-Specific Representation-Aware Transformer for Diffusion-Enhanced Survival Prediction with Missing Modality · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_MUST_Modality-Specific_Representation-Aware_Transformer_for_Diffusion-Enhanced_Survival_Prediction_with_Missing_CVPR_2026_paper.html) · [全文](https://arxiv.org/html/2603.26071v1)

**缺失模态生存预测**　同一患者的病理和组学各投影为 256 维，共享子空间秩 64。配对监督约束两个共享向量，无跨患者负采样。式 (12) 先给单模态拼接高斯噪声预热，式 (13)–(16) 约束全局向量的分解残差、共享一致性与三个绝对余弦项。

$$
L_{\rm sh}=\|\hat c_{P\leftarrow G}-\hat c_{G\leftarrow P}\|_2^2,\qquad
L_{\rm main}=L_{\rm surv}+L_{\rm decomp}+L_{\rm sh}+0.5L_{\rm orth}.
$$

**实现与复用**　主网冻结后按式 (19) 单独最小化 $\mathbb E\|\epsilon-\epsilon_\theta(z_t,t,[\hat c;\mathrm{CLS}_u])\|_2^2$，生成缺失的私有分量。迁移时可对比零填充与采样补全，分别评估两种缺失方向。仓库把代码发布列为待办，无法核对投影基的正交化方式。[MUST 发布清单](https://github.com/KyleKWKim/MUST/blob/c5a8cdb7ab89a2f7b6a3ccc722817519f0f9de73/README.md#L36-L40)

## 987 · MedCLIPSeg

MedCLIPSeg: Probabilistic Vision-Language Adaptation for Data-Efficient and Generalizable Medical Image Segmentation · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Koleilat_MedCLIPSeg_Probabilistic_Vision-Language_Adaptation_for_Data-Efficient_and_Generalizable_Medical_Image_CVPR_2026_paper.html) · [全文](https://arxiv.org/html/2602.20423v1)

**分割与软匹配**　平均池化图像块和文本 EOS 各为 $B\times D$，掩码为 $B\times H\times W$。相似提示词为非对角图文对分配软权重，减轻同类提示间的排斥。式 (19)–(23) 中 $C(P,G)=-B^{-1}\sum_{ij}G_{ij}\log\mathrm{softmax}(P_i)_j$，分割用等权 Dice 和 BCE。

$$
G=\mathrm{softmax}(TT^\top/0.2),\quad
L=0.5L_{\rm Seg}+0.1\,[C(P^{t\to v},G)+C(P^{v\to t},G^\top)]/2.
$$

**实现与复用**　BiomedCLIP 分支对文本相似度停止梯度，再按行做 L2 归一化，正温度缩放随之抵消。代码给图到文方向用 $G$，给反向用 $G^\top$。复用时可直接比较两种温度处理对重复提示的影响。[medclipseg_biomedclip.py · forward](https://github.com/HealthX-Lab/MedCLIPSeg/blob/31d222078d799e5de190def61819d3466118d554/trainers/medclipseg_biomedclip.py#L148-L191) · [train.py · 总损失](https://github.com/HealthX-Lab/MedCLIPSeg/blob/31d222078d799e5de190def61819d3466118d554/train.py#L264-L270)

## 1202 · Ultrasound-CLIP

Ultrasound-CLIP: Semantic-Aware Contrastive Pre-training for Ultrasound Image-Text Understanding · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Jin_Ultrasound-CLIP_Semantic-Aware_Contrastive_Pre-training_for_Ultrasound_Image-Text_Understanding_CVPR_2026_paper.html) · [全文](https://arxiv.org/html/2604.01749v1)

**结构化先验**　超声图像和图增强文本各为 $B\times D$。式 (7)–(10) 以 $P=X\tilde T^\top/\tau$ 形成 $B\times B$ 分数，双向 CLIP 以对角为正，其余为负。诊断与属性标签产生的先验 $S$ 使相似病例获得额外监督。按 §5.2 取 $\lambda=0.2$，$P',S'$ 为温度缩放后的 softmax 分布。

$$
L=L_{\rm CLIP}+0.2\left[0.6\|\mathrm{clip}(P)-\mathrm{norm}(S)\|_F^2+0.4D_{\rm KL}(P'\|S')\right].
$$

**实现与复用**　仓库根目录的 SemanticLoss 用未缩放余弦与先验算逐元素均方误差。KL 采用 batchmean，方向为 $D_{\rm KL}(S'\|P')$，与论文式 (9) 的参数顺序相反。函数直接返回两项的加权和，外层权重需在调用处核对。复用时可按器官、诊断及形态属性构造先验，分别评估两种 KL 方向。[semantic_loss.py · semantic_matching_loss](https://github.com/ZJUDataIntelligence/Ultrasound-CLIP/blob/3e43ee6e0e8d1a982fffb0f90ed3a97e8128a677/semantic_loss.py#L17-L69)

## 988 · MedKCO

MedKCO: Medical Vision-Language Pretraining via Knowledge-Driven Cognitive Orchestration · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_MedKCO_Medical_Vision-Language_Pretraining_via_Knowledge-Driven_Cognitive_Orchestration_CVPR_2026_paper.html) · [全文](https://arxiv.org/html/2603.09101v1)

**非对称课程学习**　先学标签，再按样本距类别中心的距离逐步引入描述。图文嵌入各为 $B\times D$，分数 $S=VT^\top/\tau$。式 (1)–(3)、(7) 和算法 1 由配对图文起步，随训练逐步增加文本检索图像的权重，缓解一条描述对应多种视觉表现时的早期学习压力。

$$
L=\tfrac12[\mathrm{CE}(S,Y)+\alpha(t,T)\mathrm{CE}(S^\top,Y)],\qquad \alpha(t,T)=t/T.
$$

**实现与复用**　论文式中的 $Y$ 是自身配对的单热目标；固定提交的训练代码按 `sel_category` 相等构造 $B\times B$ 多正例矩阵，同类均分概率、异类为负，两项始终除以 2。批内同类两例时，论文目标为单热而实现目标各为 $1/2$，不能混写。可在同病种多图的报告检索中分别消融同类软标签和方向权重。[model.py · self_paced_asymmetry_clip_loss](https://github.com/Mr-Talon/MedKCO/blob/61a1aff818198d5155b926a364001ab5e03d92d4/medkco/modeling/model.py#L69-L78) · [标签与调度](https://github.com/Mr-Talon/MedKCO/blob/61a1aff818198d5155b926a364001ab5e03d92d4/medkco/modeling/model.py#L159-L172)

## 990 · MedTVT-R1

MedTVT-R1: A Multimodal LLM Empowering Medical Reasoning and Diagnosis · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_MedTVT-R1_A_Multimodal_LLM_Empowering_Medical_Reasoning_and_Diagnosis_CVPR_2026_paper.html) · [全文](https://arxiv.org/html/2506.18512v1)

**多标签集合奖励**　心电、胸片、化验投影到 2048 维。式 (4)–(5) 先在单模态问答、再在联合问答上最小化答案负对数似然。式 (6)–(7) 对每题 8 个回答做组内相对比较，高低奖励产生正负优势，无跨患者负例。预测集合 $C$ 与真值 $Y$ 的并集为空时，重叠奖励置零。

$$
\max_\theta\mathbb E\left[R_{\rm format}+\frac{|C\cap Y|}{|C\cup Y|}-\beta D_{\rm KL}(\pi_\theta\|\pi_{\rm ref})\right].
$$

**实现与复用**　代码从答案标签中截取字符串，按分号切分、去空格和去重，训练入口注册格式与集合两个奖励。迁移时可先统一疾病同义词，避免字面差异造成扣分。[grpo_train.py · Jaccard_reward](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/grpo_train.py#L100-L146) · [main](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/grpo_train.py#L283-L287)

## 1010 · MuCo

MuCo: Multi-turn Contrastive Learning for Multimodal Embedding Model · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Gu_MuCo_Multi-turn_Contrastive_Learning_for_Multimodal_Embedding_Model_CVPR_2026_paper.html) · [全文](https://arxiv.org/pdf/2602.06393#page=4)

**多轮负例掩码**　第 4 页式 (3)–(5) 将 $N$ 张图各自的 $K$ 轮问答累积编码，查询和目标各为 $NK\times D$。令 $s_{ij,kl}$ 为两端第 $j,l$ 轮前缀嵌入的温度缩放相似度。每行只有同图同轮为正，异图的 $(N-1)K$ 个目标为负，屏蔽同图其他轮。

$$
L=-\frac1{NK}\sum_{i,j}\log\frac{e^{s_{ij,ij}}}{e^{s_{ij,ij}}+\sum_{k\ne i}\sum_l e^{s_{ij,kl}}}.
$$

**实现与复用**　预训练分支按连续 7 条一组推断图像身份，计算双向分数，实际只累加查询到目标的交叉熵。迁移到报告分句时可传入检查 ID 生成掩码以支持变长分组。[src/model/model.py · calculate_loss](https://github.com/naver-ai/muco/blob/604da5385212f08356ad7350e273ebfe175d325f/src/model/model.py#L226-L279)

## 1122 · Saliency-R1

Saliency-R1: Enforcing Interpretable and Faithful Vision-language Reasoning via Saliency-map Alignment Reward · [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Gong_Saliency-R1_Enforcing_Interpretable_and_Faithful_Vision-language_Reasoning_via_Saliency-map_Alignment_CVPR_2026_paper.html) · [全文](https://arxiv.org/pdf/2604.04500#page=4)

**视觉证据奖励**　第 4 页 §3.3 无编号式将经推理词传递的显著图 $S\in\mathbb R^{H\times W}$ 与标注框 $B$ 对齐。框内质量占比与正确性、格式等权。每题 8 个回答按组标准化为正负优势 $A_i$，$\rho_i$ 是新旧策略概率比，$\bar\rho_i$ 截断到 $[1-\epsilon,1+\epsilon]$。KL 项对旧策略采样到的输出使用 $r-\log r-1$，其中 $r$ 是参考概率与当前概率之比；这是采样代理估计，不能与裁剪项中的当前/旧策略比混用。

$$
R=R_{\rm acc}+R_{\rm fmt}+\frac{\sum_{p\in B}S_p}{\sum_p S_p},\qquad
\max_\theta\mathbb E_i\left[\min(\rho_i A_i,\bar\rho_i A_i)-0.001D_{\rm KL}(\pi_\theta\|\pi_{\rm ref})\right].
$$

**实现与复用**　实现将归一化框坐标转成含右下端点的切片，显著性奖励再乘有效标志，分母直接使用全图总和。可用病灶框奖励报告定位，按框面积分层检查大框偏好。[saliency_rewards.py · think_saliency_reward](https://github.com/peterant330/Saliency_R1/blob/640e3ba33fb1069f42f4724e3ec38bd6489b926b/trl/rewards/saliency_rewards.py#L17-L24) · [奖励注册](https://github.com/peterant330/Saliency_R1/blob/640e3ba33fb1069f42f4724e3ec38bd6489b926b/trl/grpo_vlm.py#L202-L209)
