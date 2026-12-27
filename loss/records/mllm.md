# MLLM 方法记录

[返回方法索引](../mllm.md) · 公式按下列版本的 PDF 原页核对。实现部分为固定提交的静态核查，实验结果尚未复现。

## MB-DPO

*Multimodal Bidirectional Direct Preference Optimization and Instruction Fine-Tuning for Medical Image Understanding and Generation*，IEEE JBHI 2026，作者录用稿第 4–8 页，图 2–4。[DOI](https://doi.org/10.1109/JBHI.2026.3707092)

**指令微调。** $x$ 为指令，$r$ 为报告，$m$ 为图像。BPE 和 VQ-GAN 分别将文字和影像编码为离散序列。图 2 冻结两种编解码器，微调统一词表的语言模型。以 $m_{1:n_m}$ 等缩写完整序列，式（4）–（6）按原文条件写为

$$
\begin{aligned}
L &= L_{\mathrm{txt}\to\mathrm{img}}+L_{\mathrm{img}\to\mathrm{txt}},\\
L_{\mathrm{txt}\to\mathrm{img}}
&=-\sum_{i=1}^{n_m}\log P(m_i\mid x_{1:n_x},r_{1:n_r},m_{1:n_m}),\\
L_{\mathrm{img}\to\mathrm{txt}}
&=-\sum_{i=1}^{n_r}\log P(r_i\mid x_{1:n_x},m_{1:n_m},r_{1:n_r}).
\end{aligned}
$$

式（5）（6）的条件包含当前目标及其后续位置。按图 2 的下一词预测和正文的自回归描述推断，预测第 $i$ 项时只能看到目标前缀 $m_{<i}$ 或 $r_{<i}$。具体因果掩码和标签移位待源码确认。

**偏好构造。** 式（7）–（9）用仿射变换和高斯模糊 $g$ 扰动原片 $I^j$，令 $r_l=\pi_{\mathrm{sft}}(g(I^j),x)$。训练保留原片、指令、生成报告和真实报告 $r_w$，要求 $r_l\ne r_w$，并过滤空输出和非临床文本。反方向直接比较原图 $m_w$ 和失真图 $m_l$ 的离散序列。第 5 页写抽取 PA/AP 影像的 15%，第 7 页实验写从 70,403 张中抽取 10,000 张，约为 14.2%。

**双向偏好。** 令 $s(y;c)=\log[\pi_\theta(y\mid c)/\pi_{\mathrm{ref}}(y\mid c)]$。式（14）–（16）等价写为

$$
\begin{aligned}
l_{\mathrm{img}\to\mathrm{txt}}&=-\log\sigma\big(\beta[s(r_w;m,x)-s(r_l;m,x)]\big),\\
l_{\mathrm{txt}\to\mathrm{img}}&=-\log\sigma\big(\beta[s(m_w;r,x)-s(m_l;r,x)]\big),\\
L_{\mathrm{MB\text{-}DPO}}&=l_{\mathrm{txt}\to\mathrm{img}}+l_{\mathrm{img}\to\mathrm{txt}}.
\end{aligned}
$$

两个方向共用可训练策略，图 4 将第一阶段模型另存为冻结参考。两阶段均全参数微调语言模型，先用 AdamW 训练 80,000 步，再以 $\beta=0.1$ 训练 1,600 步。实验包括 MIMIC-CXR 和内部 MRI 图文数据。作者训练代码待核。

## RRG-DPO

*RRG-DPO: Direct Preference Optimization for Clinically Accurate Radiology Report Generation*，MICCAI 2025，DOI `10.1007/978-3-032-04971-1_52`。按会议开放版第 4–7 页核对。[会议页](https://papers.miccai.org/miccai-2025/0795-Paper1273.html) · [PDF](https://papers.miccai.org/miccai-2025/paper/1273_paper.pdf#page=4)

**偏好数据。** 给定影像 $x$ 和真实报告 $y_w$，按 BiomedVLP 文本向量的余弦相似度从训练集取 20 份近邻报告。用 CheXbert 输出 14 维多标签向量，选与 $y_w$ 的 Jaccard 距离最大者为 $y_l$。按句点拆分 $y_l$，将各句标签向量与整篇 $y_w$ 的标签向量比较，删除不同的句子，得到次优报告 $y_l^+$。检索、打标签和删句均离线完成。

**单侧惩罚。** 令 $s(y)=\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]$，$[u]_+=\max(0,u)$。式（1）对三元组使用 $z_0=\beta[s(y_w)-s(y_l)]$ 作为偏好分数。式（2）对四元组等价写为

$$
\mathcal L_{\mathrm{RRG\text{-}DPO}}
=-\mathbb E_{(x,y_w,y_l,y_l^+)\sim\mathcal D}
\left[\log\sigma\left(
z_0-\lambda[-s(y_w)]_+-\gamma[-s(y_l^+)]_+
\right)\right].
$$

两项惩罚都在 sigmoid 内，$\beta$ 只乘偏好差。当前策略给某份报告的概率低于参考值时，对应项才生效。$\gamma=0$ 去掉次优惩罚，进一步令 $\lambda=0$ 即得到相同样本上的式（1）。论文在 MIMIC-CXR 和 CT-RATE 上先监督训练参考模型，偏好阶段只调文本解码器，训练 3 轮，$(\beta,\lambda,\gamma)=(0.3,1,0.1)$。

**作者实现。** 会议页所链仓库的 R2Gen 路径冻结 `visual_extractor` 参数，载入监督检查点。每轮开始将当前权重复制到参考模型，参考前向使用 `no_grad`。同一影像分别配真实、拒绝报告前向，次优分数复用拒绝报告的输出，将拒绝掩码中大于 1 的值置零后再求加权平均。它与删除句子后重新计算上下文有差异。[入口](https://github.com/ccarliu/RRG-DPO/blob/bc7138a73f70aaff627542aa8e91d0933f0a722e/main_dpo.py#L112-L140) · [前向](https://github.com/ccarliu/RRG-DPO/blob/bc7138a73f70aaff627542aa8e91d0933f0a722e/models/r2gen.py#L39-L46) · [训练循环](https://github.com/ccarliu/RRG-DPO/blob/bc7138a73f70aaff627542aa8e91d0933f0a722e/modules/trainer.py#L300-L367)

该提交将掩码加权的 token 平均对数概率用于 $s$。调用传入 $\beta=0.1$，先减去 $0.1[-s(y_w)]_++0[-s(y_l^+)]_+$，再整体乘 $\beta$。分数有限时，折算到式（2）的系数为 $(0.1,0.01,0)$。次优项在此路径没有有限值时的梯度贡献，但拒绝掩码若全为零，掩码和会先产生 $0/0$，随后乘零仍可能得到 NaN。批内取均值，每批清梯度、反传、按元素将梯度裁至 $[-0.1,0.1]$ 后更新。该结论限于公开 R2Gen 路径，其他解码器的训练配置待核。[归约与损失](https://github.com/ccarliu/RRG-DPO/blob/bc7138a73f70aaff627542aa8e91d0933f0a722e/modules/dpo_loss.py#L55-L139) · [参数与更新](https://github.com/ccarliu/RRG-DPO/blob/bc7138a73f70aaff627542aa8e91d0933f0a722e/modules/trainer.py#L345-L367)

## MedTVT-R1

*MedTVT-R1: A Multimodal LLM Empowering Medical Reasoning and Diagnosis*，CVPR 2026。公式按 arXiv:2506.18512v1 第 6–8 页 第 3.2.2–4.1 节核对。[会议页](https://cvpr.thecvf.com/virtual/2026/poster/39591) · [PDF](https://arxiv.org/pdf/2506.18512v1#page=6) · [已有记录](cvpr26.md#990--medtvt-r1)

**从生理问答到疾病问答。** $T_Q$ 表示问题，$T_E,T_C,T_L$ 分别来自心电图、胸片和实验室检验，$T_A=(y_1,\dots,y_T)$ 为答案。将式（4）（5）的输入条件合写为 $c$，对应数据分布记为 $\mathcal D_s$。

$$
\mathcal L_s=-\mathbb E_{(c,T_A)\sim\mathcal D_s}
\sum_{t=1}^{T}\log\pi_\theta(y_t\mid c,y_{<t}),
\quad
c=\begin{cases}
(T_Q,T_k),\ k\in\{E,C,L\} & s=\mathrm{PT},\\
(T_Q,T_E,T_C,T_L)&s=\mathrm{SFT}.
\end{cases}
$$

预训练阶段每次取一种生理信号及其问答，训练投影器和语言模型 LoRA。监督微调阶段输入三种模态，用疾病级问答训练模态感知层 MPL 和 LoRA。两阶段各训练 20 轮。

**强化微调。** 论文沿用监督微调数据和可训练模块。式（6）左边最大化期望奖励，右边单列 $R(Q,A)-\beta\,\mathrm{KL}[\pi_\theta(A\mid Q)\Vert\pi_{\mathrm{ref}}(A\mid Q)]$，右侧未重复写期望。每个问题采样 8 个回答，按组内均值和标准差归一化奖励，训练 500 次迭代。格式奖励 $R_F$ 检查思考和答案标签，疾病奖励比较预测集合 $L_C$ 与真值集合 $L_G$。式（7）及相邻定义为

$$
R=R_F+R_J,\qquad
R_J=\begin{cases}
\dfrac{|L_C\cap L_G|}{|L_C\cup L_G|},&|L_C\cup L_G|>0,\\
0,&|L_C\cup L_G|=0.
\end{cases}
$$

**作者实现。** 预印本所链仓库按名称开放参数。`stage=1` 与 `stage=3` 除相应模态模块外，还匹配词嵌入和语言模型中的 norm、bias、LoRA。`stage=3` 执行循环注意力与动态加权，强化训练入口也传入 3。监督分支移位后以 `ignore_index=0` 的平均交叉熵训练，全零标签返回零损失。损失除以累积步数，累积边界发出更新请求并清梯度。[监督入口](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/main_train.py#L128-L176) · [参数选择](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/llama/Cardio_llama.py#L245-L294) · [前向与损失](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/llama/Cardio_llama.py#L421-L522) · [训练循环](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/engine_train.py#L27-L68)

格式奖励对去掉前导空白后的完整回答做正则匹配。集合奖励独立提取首个 `<answer>` 内容，按分号拆分、去空白、去空项并去重，缺标签得 0。因此仅有正确答案标签也可能取得集合分。[奖励](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/grpo_train.py#L100-L148) · [强化训练入口](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/grpo_train.py#L284-L334)

训练器在推理模式计算参考分数，奖励求和后用组内标准差加 $10^{-4}$ 作分母。记当前 token 对数概率为 $u$，参考与当前之差为 $d=u_{\mathrm{ref}}-u$，组内优势为 $A_i$。源码逐 token 损失为 $-e^{u-\mathrm{stopgrad}(u)}A_i+\beta(e^d-d-1)$。前一指数前向为 1，反传保留当前策略梯度。源码在追加 EOS 后用零补齐回答序列，补位也满足 `completion_ids.ge(0)`，所以按回答掩码求均值在该提交中是按补齐后的宽度归约，补位的策略项与 KL 项会被计入。组内奖励通过本进程的连续块 `view(-1,G)` 重排，除全局批量可整除外，还要求每个进程本地批量能按 $G=8$ 对齐且连续样本属于同一问题。外部 Trainer 的版本及运行配置待核。[参考与优势](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/vllm_grpo_trainer.py#L266-L450) · [损失](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/vllm_grpo_trainer.py#L493-L523)

## DiagR1

*DiagR1: A Vision-Language Model Trained via Reinforcement Learning for Digestive Pathology Diagnosis*，IEEE JBHI 2026。公式按 arXiv:2507.18433v1 第 5–6 页图 3 和方法、实验段核对。[DOI](https://doi.org/10.1109/JBHI.2026.3669866) · [PDF](https://arxiv.org/pdf/2507.18433v1#page=5)

**分段奖励。** 以消化道病理图像和指令为输入，先用含镜下所见的 3,000 份报告监督微调，再用独立的 12,627 份报告做 GRPO。两个阶段都全参数微调 Qwen2.5-VL-7B-Instruct。输出 $o_i$ 中思考、镜下所见、诊断三个标签段必须各出现一次、正确闭合且无额外文本，满足时 $R_{\mathrm{format}}=1$，否则为 0。

令 $c_i,c$ 为生成与参考所见，$\mathbf e$ 为领域 BERT 嵌入，$r,d_i$ 为参考与生成诊断，$p_n$ 为 n-gram 精度。式（5）–（7）将生成诊断统一记为 $d_i$，原式（7）写 $h_i$。

$$
\begin{aligned}
R_{\mathrm{cap}}(c_i,c)&=\frac{\mathbf e_{c_i}\cdot\mathbf e_c}
{\|\mathbf e_{c_i}\|\|\mathbf e_c\|},\\
R_{\mathrm{ans}}(r,d_i)&=\exp\left(\sum_{n=1}^{4}w_n\log p_n(r,d_i)\right),\\
r_i&=\lambda_{\mathrm{format}}R_{\mathrm{format}}(o_i)
+\lambda_{\mathrm{cap}}R_{\mathrm{cap}}(c_i,c)
+\lambda_{\mathrm{ans}}R_{\mathrm{ans}}(r,d_i).
\end{aligned}
$$

实验三个 $\lambda$ 均为 $1/3$，各 $w_n=1/4$。式（6）称为 BLEU，仅列几何平均，长度惩罚和零匹配平滑待核。强化训练包含缺少镜下所见的报告，文中未交代缺参考时的所见奖励或权重重分配。

**策略更新。** 式（1）–（3）中旧策略对问题 $q$ 采样 $G=8$ 个回答。记 $\rho_i=\pi_\theta(o_i\mid q)/\pi_{\theta_{\mathrm{old}}}(o_i\mid q)$，$a_i=\pi_{\mathrm{ref}}(o_i\mid q)/\pi_\theta(o_i\mid q)$。按原式拆开写为

$$
\begin{aligned}
A_i &= \frac{r_i-\mathrm{mean}(r_1,\ldots,r_G)}
{\mathrm{std}(r_1,\ldots,r_G)},\qquad D_i=a_i-\log a_i-1,\\
J_{\mathrm{GRPO}}(\theta)
&=\mathbb E_{q\sim P(Q),\,\{o_i\}_{i=1}^G\sim\pi_{\theta_{\mathrm{old}}}(O\mid q)}
\left[\frac1G\sum_{i=1}^G
\min\left(\rho_i A_i,\mathrm{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i\right)
-\beta D_i\right].
\end{aligned}
$$

最大化该目标时，旧策略提供采样分母，参考策略提供偏离惩罚。实验取 $\epsilon=0.2$、$\beta=0.001$。原式（1）把 KL 项放在求和外，式（2）的估计量仍依赖 $i$。组内 KL 如何归约、同分组标准差为零时如何处理均待作者代码确认。
