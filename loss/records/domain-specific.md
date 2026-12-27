# Domain-specific 方法记录

## E2AD

*E2AD: Enhanced and explainable Alzheimer’s disease detection framework via anatomy- and relation-aware cross-modal knowledge distillation*，[Medical Image Analysis 112 (2026), 104099](https://doi.org/10.1016/j.media.2026.104099)，出版社版第 3–5 页，§2.2–2.4、Algorithm 1。论文在 ADNI 上训练和评估，另在 AIBL、NACC 上做外部验证。

**脑区监督。** 默认 Harvard–Oxford 图谱划分 56 个 ROI。MRI–PET 教师与 MRI 学生使用相同的区域索引。式（10）的路由器给每名受试者输出脑区概率向量 $w_{\rm ana}$，用于加权汇总区域特异特征。教师给出的权重分布同时监督学生。将式（13）按脑区展开为

$$
L_{\rm anaKD}=-\sum_{j=1}^{J}w_{\rm ana,j}^{T}\log w_{\rm ana,j}^{S}.
$$

**受试者关系。** 式（14）–（19）用同一批 $B$ 人的归一化 Gram 矩阵描述两两关系。$R^{TT}$ 和 $R^{SS}$ 分别来自教师和学生。构造 $R^{ST}$ 时，每次把教师批次的第 $i$ 人换成映射到教师空间的对应学生特征，对 $B$ 次替换得到的矩阵取平均。$R^{TS}$ 反向操作。共享与特异特征分别映射，反向使用转置权重。式（20）合写为

$$
L_{\rm relKD}=\sum_{q\in\{SS,ST,TS\}}\left[1-\operatorname{CKA}(R^q,R^{TT})\right].
$$

**训练资格。** 式（21）先在配对数据上以分类交叉熵和映射器正则训练教师。正则 $L_{\rm Reg}$ 包括共享特征一致性、解耦与重建。学生在全部有 MRI 的样本上使用这两项，仅在配对样本上增加三项蒸馏。按式（22）–（23）与 Algorithm 1 分别标记数据范围，实验配置为

$$
L_{\rm Single}=
\left[L_{\rm CE}+L_{\rm Reg}\right]_{\rm all\ MRI}
+\left[L_{\rm logitKD}+10L_{\rm anaKD}+L_{\rm relKD}\right]_{\rm paired}.
$$

**作者实现静态核查。** [启动脚本](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/distill_train.sh#L17-L24) 将 [默认值](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/options/train_options.py#L43-L50) 中的解剖权重从 1 改为 10。[训练入口](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/distill_train.py#L65-L107) 将可训练参数交给 Adam。[蒸馏器](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/models/knowledge_distiller.py#L31-L170) 冻结教师，更新学生及两个投影矩阵。[训练循环](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/utils/distill_train_cnad.py#L29-L120) 每步等概率选择 MRI 或配对分支，按累积步数缩放损失，更新后清梯度。脚本设累积步数为 1。

- 解剖项采用教师到学生的 batchmean KL，学生概率取对数前加 $10^{-8}$。忽略稳定项时，固定教师下与交叉熵相差教师熵。[输出蒸馏](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/utils/tools.py#L17-L22) 用温度 2 的 KL 乘 $2^2$。
- [关系项](https://github.com/thibault-wch/E2AD-for-Alzheimer-disease/blob/e3de6cdfdbf5acdd5b1c5a964a98950da12692b5/models/knowledge_distiller.py#L65-L137) 逐行归一化特征后计算 Gram 矩阵，以矩阵元素内积除以 Frobenius 范数积计算相似度，未显式中心化。论文式（20）对 Gram 输入写成 $\lVert X^\top Y\rVert_F^2/(\lVert X^\top X\rVert_F\lVert Y^\top Y\rVert_F)$，按该范数解释与实现的 Gram 元素余弦并不自动相同。跨角色分支还在实现中先逐次算相似度再平均，而论文式（18）–（20）先平均矩阵再计算相似度。归一化含非线性，两种次序均一般不等价。

## EndoVLM

*EndoVLM: An Endoscopy Vision-Language Pre-training Model via Anatomy-Guided Sparsity and Progressive Alignment*，[MICCAI 2026](https://papers.miccai.org/miccai-2026/0348-Paper0285.html)，DOI `10.1007/978-3-032-38233-7_15`，[会议开放版第 4–5 页](https://papers.miccai.org/miccai-2026/paper/0285_paper.pdf#page=4)。预训练数据含约 34.8 万次内镜检查，下游包括息肉诊断和分割。

报告拆成局部描述、17 个消化道部位之一 $a_u$ 及状态 $h_u$（0 正常、1 异常）。论文每条描述检索最相关的 3 帧并加权汇总为 $z_u$，对应文本嵌入为 $t_u$。批内共有 $M$ 对。式（3）的 $p_u^{v2t}$ 与 $p_u^{t2v}$ 分别将图到文和文到图的余弦相似度除以可学习温度后逐行 softmax。式（4）为两个方向构造同一个监督分布。

$$
\hat y_{u,k}=
\begin{cases}
1,&a_u=a_k,\ h_u=h_k=0,\\
\langle t_u,t_k\rangle,&a_u=a_k,\ (h_u=1\ \text{or}\ h_k=1),\\
0,&\text{其他},
\end{cases}
\qquad
y_{u,k}=\frac{\hat y_{u,k}}{\sum_{m=1}^{M}\hat y_{u,m}}.
$$

式（5）–（6）联合优化检查级双向对比、局部对齐及入选帧的掩码重建。实验中 $\lambda_1=\lambda_2=1$，重建遮挡 75% 的图像块，以均方误差监督像素。

$$
L_{\rm fg}=\frac{1}{2M}\sum_{u=1}^{M}
\left[\operatorname{CE}(y_u,p_u^{v2t})+\operatorname{CE}(y_u,p_u^{t2v})\right],
\qquad L=L_{\rm global}+\lambda_1 L_{\rm fg}+\lambda_2 L_{\rm MAE}.
$$

**作者实现静态核查。** [数据读取](https://github.com/Scatteredrain/EndoVLM/blob/788ec521dade7aaebd69a71d7d73623496ef8adb/dataset/dataset_endoscopy_bs_mul.py#L104-L105) 将异常标志反转成正常标志。[局部损失](https://github.com/Scatteredrain/EndoVLM/blob/788ec521dade7aaebd69a71d7d73623496ef8adb/endovlm.py#L383-L456) 在分布式进程组已初始化时，将本地可求导的查询与跨进程收集的已分离特征比较。源码先把归一化文本到图像相似度乘 $t_{\rm fg}=\exp(\texttt{logit\_scale\_fg})$，在每个样本自己的图像池内做 top-$K$，再对入选值执行 $\operatorname{softmax}(t_{\rm fg}s/0.07)$ 并加权汇总。因此局部池中用于加权的有效温度是 $\tau_{\rm eff}=0.07/t_{\rm fg}$，只有当 $t_{\rm fg}=1$ 时才等于 $0.07$；尺度为正时不改变 top-k 排序，却会改变汇总权重及 $\texttt{logit\_scale\_fg}$ 的梯度。帧数不足时实际使用 $K=\min(3,\text{帧数})$，而训练入口默认值为 3；作者命令行参数实际拼作 `--pooing_topk`（少一个 `l`），调用方传入的 K 再与可用帧数取较小值。[构造目标](https://github.com/Scatteredrain/EndoVLM/blob/788ec521dade7aaebd69a71d7d73623496ef8adb/endovlm.py#L553-L623) 在 `no_grad` 中完成，文本相似度先裁到 $[0,1]$，自身权重置 1 后按行归一化，避免式（4）直接使用负余弦产生负权。不同部位通过形状 $[N_{\rm local},1]$ 与 $[1,N_{\rm global}]$ 的标志广播形成匹配矩阵，正常标志用外积形成同样大小的掩码。标签矩阵本身不接收梯度，跨卡收集的视觉、文本特征也均为 detached，但远端候选并非全部负例：只要部位匹配且正常状态或文本相似度规则赋予正权，远端样本就能参与当前查询的正例监督，只是其特征不接收本进程梯度。例如本地自身和一个同部位正常远端样本的权重可归一化为 $(0.5,0.5)$。只有 `offset + num_local > num_global` 的偏移校验失败，且该行其他候选权重也全为 0 时，才会留下零行；在偏移有效且数值有限时，对角项强制为 1，正常或异常状态本身不构成零行条件。未初始化进程组时 logits 使用 `logit_scale` 且采用对角标签；分布式路径使用 `logit_scale_fg`，该参数同时参与帧选择和最终局部对比。

例如两个候选帧的原始相似度为 $0.50,0.49$。若只使用固定温度 $0.07$，softmax 权重比为 $\exp(0.01/0.07)\approx1.15$；初始化时 $t_{\rm fg}=1/0.07$，源码再次除以 $0.07$ 后权重比为 $\exp(0.01/0.07^2)\approx7.70$，对应 $\tau_{\rm eff}=0.0049$。后一个数只描述该初始化点，随可学习的 `logit_scale_fg` 更新而变化，不能写成训练过程中的恒定温度。

[训练入口](https://github.com/Scatteredrain/EndoVLM/blob/788ec521dade7aaebd69a71d7d73623496ef8adb/main_pretrain.py#L169-L209) 使用 AdamW。一次前向先对全部图像运行未掩码视觉编码器，再做每个检查的图像均值池化、全局图文对比和局部 top-k 汇总及对比；随后用局部 top-k 选中过的图像去重，重新运行掩码编码器和解码器计算 MAE。默认总损失为全局对比、局部对比和 MAE 的直接和，`--ablation` 会跳过 MAE。[联合前向](https://github.com/Scatteredrain/EndoVLM/blob/788ec521dade7aaebd69a71d7d73623496ef8adb/endovlm.py#L495-L550) 直接相加三项，[训练循环](https://github.com/Scatteredrain/EndoVLM/blob/788ec521dade7aaebd69a71d7d73623496ef8adb/engine_pretrain.py#L58-L83) 先按累积步数缩放总损失，再反传，达到累积边界时更新并清梯度。局部标签与 top-k 索引停止梯度，视觉和文本查询仍接收对齐梯度；分布式远端特征不接收本地损失梯度。分布式路径按进程收集后在本地逐行求均值，若各卡有效行数不同，等卡平均与全体样本平均可能不等。MAE 的实现以 `mask.sum()` 作分母且没有 `clamp`，在零掩码或空有效批次时会出现除零；局部有效特征为空时，后续交叉熵也没有单独的空批处理。

## DART

*DART: Disease-aware Image-Text Alignment and Self-correcting Re-alignment for Trustworthy Radiology Report Generation*，[CVPR 2025](https://doi.org/10.1109/CVPR52734.2025.01452)。式号按 [arXiv:2504.11786v1 第 4–5 页](https://arxiv.org/pdf/2504.11786v1#page=4)，实验为 MIMIC-CXR 和 IU X-ray。

第一阶段用图文对比项 $L_{\rm con}$ 训练表示，以二类 softmax 交叉熵 $L_{\rm cls}$ 预测疾病标注，将预测结果融入图像特征。按相似度从队列检索 $k=3$ 条报告，比较胸片疾病标注 $y$ 与检索报告标注 $y_{\bar T}^{i}$。$L_{\rm gen}$ 为报告生成交叉熵。式（4）–（5）代入实验权重为

$$
\gamma=\frac{1}{k}\sum_{i=1}^{k}\operatorname{CE}(y,y_{\bar T}^{i}),
\qquad L_{\rm stage1}=L_{\rm con}+L_{\rm cls}+L_{\rm gen}+10\gamma.
$$

**梯度待核。** 按原文，两端均为真实标注。只要硬检索的候选集合不变，$\gamma$ 就是常数。在没有额外可微路径的条件下，该项对检索分数的梯度几乎处处为零。作者实现仍待核，式（4）本身不足以确认编码器从该项获得更新。式（1）–（2）的分类项可确定为二类交叉熵，检索标签如何转成有限张量及其梯度路径仍未核实。

第二阶段冻结其余模块，仅优化自校正模块。式（6）用初稿特征作查询，以可学习的 $\Psi\in\mathbb R^{2\times e}$ 作键和值，得到校正特征 $f_{\hat T}^{*}$。式（7）–（8）以胸片特征 $f_I$ 为参照，目标写为

$$
L_{\rm stage2}=L_{\rm gen}+5\left[1-\cos(f_{\hat T}^{*},f_I)\right].
$$

## PRC-AdaLN

*Precision Recall Controllable Radiology Report Generation via Hybrid Natural Language and Clinical Reward Learning*，[MICCAI 2026](https://papers.miccai.org/miccai-2026/0804-Paper4076.html)，DOI `10.1007/978-3-032-38059-3_41`，[会议开放版第 4–6 页](https://papers.miccai.org/miccai-2026/paper/4076_paper.pdf#page=4)。

**临床奖励。** 在 MIMIC-CXR 的 Findings 段上微调。CheXbert 提取生成和参考报告中的 14 项标签，不确定按阳性处理，阴性和空白按阴性处理。每个训练样本抽取 $\lambda\sim U[0,1]$，同时控制解码器归一化层和临床奖励。$\lambda=1$ 时临床部分只计精确率，$\lambda=0$ 时只计召回率。推理时可指定该参数。式（2）–（6）合写为

$$
\begin{aligned}
R_{\rm CE}&=\lambda R_{\rm prec}+(1-\lambda)R_{\rm rec},\\
R(Y)&=\rho\sum_i\omega_i r_i(Y)+(1-\rho)R_{\rm CE}(Y),\\
L_{\rm total}&=\alpha\left(-\mathbb E_{Y\sim p_\theta}[R(Y)]\right)+(1-\alpha)L_{\rm ce}.
\end{aligned}
$$

$R_{\rm CE}$ 表示临床表现，$L_{\rm ce}$ 表示词元交叉熵。每张胸片采样 $K=5$ 份报告，用式（7）的组内标准化优势替代原始奖励，通过 REINFORCE 更新生成策略。若五份报告得分相同，该组策略项的优势全为零。

$$
\hat A^{(k)}=\frac{R^{(k)}-\operatorname{mean}(\{R^{(i)}\}_{i=1}^K)}
{\operatorname{std}(\{R^{(i)}\}_{i=1}^K)+\epsilon}.
$$

**论文与作者实现的权重。** 语言指标依次为 BLEU-4、METEOR、ROUGE-L。两者均取 $\alpha=0.99$。

| 来源 | 语言奖励占比 $\rho$ | 临床奖励占比 | 语言指标内部权重 |
|---|---|---|---|
| 论文第 5–6 页 | 0.1 | 0.9 | $(5,5,1)/11$ |
| [作者训练循环](https://github.com/98lingchen/MICCAI2026/blob/02ccd94f7723a0fbb7e63e8cabef113b34b84e48/modules/trainer.py#L274-L305) | 0.9 | 0.1 | $(5,1,5)/11$ |

**源码静态核查。** [入口](https://github.com/98lingchen/MICCAI2026/blob/02ccd94f7723a0fbb7e63e8cabef113b34b84e48/train.py#L180-L192) 建立视觉与编解码器优化器。[数据集](https://github.com/98lingchen/MICCAI2026/blob/02ccd94f7723a0fbb7e63e8cabef113b34b84e48/modules/datasets.py#L42-L59) 给每例抽取控制值。[训练器](https://github.com/98lingchen/MICCAI2026/blob/02ccd94f7723a0fbb7e63e8cabef113b34b84e48/modules/trainer.py#L210-L305) 先清梯度，在无梯度上下文计算奖励，按同一图像分组标准化并将优势广播到词元。[策略损失](https://github.com/98lingchen/MICCAI2026/blob/02ccd94f7723a0fbb7e63e8cabef113b34b84e48/modules/loss.py#L40-L50) 用选中词元的对数概率乘优势取负，按有效掩码总数归约。若 METEOR 计算异常，固定提交将该批 METEOR 分量置零且不重新归一化，实际奖励比例会改变。策略项与交叉熵分别乘 0.99 和 0.01，先后反传并累积，再调用两个优化器更新。
