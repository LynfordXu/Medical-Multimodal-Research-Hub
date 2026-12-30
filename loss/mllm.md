# Multimodal Large Language Models

医学多模态大模型的训练监督从逐词预测扩展到整段回答的偏好和奖励。下表按方法主要改变的训练目标分组，各阶段的可训练参数见[详细记录](records/mllm.md)。

## 方法索引

### Loss · 双向生成与偏好优化

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | IEEE JBHI | MB-DPO | 胸片或 MRI + 报告 | 双向指令微调后，以原图为条件比较真实报告与失真图诱发的报告，以真实报告为条件比较原图与失真图 | [Paper](https://doi.org/10.1109/JBHI.2026.3707092) · [Cite](references.md#lyu2026mbdpo) | [Eq. (4)–(9), (14)–(16)](records/mllm.md#mb-dpo) | 待核 |
| 2025 | MICCAI | RRG-DPO | 胸片或胸部 CT + 报告 | 从近邻报告选异常标签冲突最大者，删除冲突句构造次优报告。真实或次优报告的概率低于参考策略时分别施加惩罚，公开 R2Gen 路径的全零拒绝掩码可能产生 NaN | [Paper](https://papers.miccai.org/miccai-2025/0795-Paper1273.html) · [Cite](references.md#liu2025rrgdpo) | [Eq. (1)–(2)](records/mllm.md#rrg-dpo) | [R2Gen，次优项权重为 0](https://github.com/ccarliu/RRG-DPO/blob/bc7138a73f70aaff627542aa8e91d0933f0a722e/modules/dpo_loss.py#L115-L139) |

### Optimization · 组内相对策略优化

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | CVPR | MedTVT-R1 | 心电图 + 胸片 + 检验 | 单模态生理问答预训练后联合三模态微调，按格式和疾病集合交并比给分。固定提交在 EOS 后零补齐并把补位计入掩码均值，组内奖励还要求本地连续 $G=8$ 样本对齐 | [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_MedTVT-R1_A_Multimodal_LLM_Empowering_Medical_Reasoning_and_Diagnosis_CVPR_2026_paper.html) · [Cite](references.md#zhang2026medtvtr1) | [Eq. (4)–(7)](records/mllm.md#medtvt-r1) | [奖励](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/grpo_train.py#L100-L148) · [策略损失](https://github.com/keke-nice/MedTVT-R1/blob/b9fe57e0e22d307a87b05309ff43003ea998f962/vllm_grpo_trainer.py#L493-L523) |
| 2026 | IEEE JBHI | DiagR1 | 消化道病理图像 + 报告 | 指令微调后，对同一输入的多份报告按格式、镜下所见语义相似度和诊断用词重合度等权评分，组内标准化后更新策略 | [Paper](https://doi.org/10.1109/JBHI.2026.3669866) · [Cite](references.md#ouyang2026diagr1) | [Eq. (1)–(3), (5)–(7)](records/mllm.md#diagr1) | 待核 |

## 监督信号比较

MB-DPO 让同一模型学习两种输出的偏好。RRG-DPO 只生成文本，进一步区分负例中应压低的整篇报告和应保留的句子。两者都依赖预先构造的偏好样本。

MedTVT-R1 和 DiagR1 对同一问题采样多份回答。前者按疾病集合判分，重复列举同一疾病不会增加交集。后者分别评价镜下所见与诊断，诊断措辞变化会影响 n-gram 匹配。两种奖励都缺少逐病灶的位置标注，单凭得分难以判断模型引用了哪处视觉证据。
