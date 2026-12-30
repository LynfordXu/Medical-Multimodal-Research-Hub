# Medical Multimodal Research Hub

**[多模态损失函数](loss/README.md)** · [按公式查找](loss/records/loss_taxonomy.md#按数学机制查找) · [参考文献](loss/references.md) · [BibTeX](loss/references.bib) · [按论文查找](loss/records/loss_taxonomy.md#按论文查找)

## MICCAI & ISBI 2025–2026 医学多模态研究专题索引 · Tutorial

本文件包括 Tutorial 专题与研究方向分级。五个 Tutorial 的讲者主页、Slides、视频和材料仓库已按来源级别与核验状态整理至[资源附录](archive/tutorial-resources.md)。

**范围：** MICCAI / ISBI 2025–2026；当前收录 **5** 条 Tutorial 专题（A **2**、B **2**、C **1**）。这是筛选后的研究资源清单，不是会议的全部活动。

**32** 条 Workshop 和 **32** 条 Challenge 已归档：[Workshop](archive/workshops.md) · [Challenge](archive/challenges.md)。

## 分级标准

|  等级   | 含义                                                                   |
| :---: | :------------------------------------------------------------------- |
| **A** | 核心跨模态：异质模态的融合、对齐、联合推理或生成，如影像–文本、影像–临床数据、病理–组学，以及 MRI/PET/CT 跨成像模态生成。 |
| **B** | 明确相关：专题实质涉及多模态但不全部围绕它；或研究 PET/CT、MRI 多序列、不同成像方案的联合/统一建模。             |
| **C** | 方法关联：主要是单模态跨域、同模态图像合成、通用模型或工具，对多模态研究存在方法迁移价值。                        |

**边界：** MRI→CT 等跨成像模态生成属于跨模态建模，但不等同于多源信息融合；MRI 多序列、多期相 CT、不同采集域的联合建模，也不自动等同于异质信息融合。等级仅表示专题与医学多模态研究方向的相关程度，不代表专题质量、论文质量或资源完整度。

## 研究方向

| 主线              | 关注内容                                        |
| --------------- | ------------------------------------------- |
| 医学视觉语言 / 报告生成   | 影像—文本对齐、医学 VLM/MLLM、报告生成与定位                 |
| 影像 + 临床数据       | 影像与 EHR、表格、纵向随访信息的融合                        |
| 病理 + 组学 / 放射影像  | WSI、分子数据、空间组学与放射影像整合                        |
| 多影像 / 多序列建模     | PET/CT、MRI 多序列、多期相及不同采集域的联合/统一建模；需与异质信息融合区分 |
| 生成、合成与跨模态转换     | 扩散/生成建模、影像合成、跨模态生成                          |
| 基础模型、Agent 与可信性 | 医学基础模型、智能体、适配、评估与推理可靠性                      |
| 临床专科应用          | 牙科、手术、眼科等具体场景中的多源数据理解                       |

## 专题目录

表内 Tutorial 名称优先链接至独立主页；无独立主页时，链接会议官方目录或其他可核验的官方/原始资料。“研究线索 / 判定依据”沿用已有清单的说明。

### MICCAI 2025（2 条）

| 等级 | 类型 | 专题（入口） | 研究线索 / 判定依据 |
|:--:|:--|:--|:--|
| **A** | Tutorial  | [From Foundational to Multimodal Models for Medical Imaging (FMLLM)](https://sites.google.com/view/miccai-2025-tutorial)                                                                | 教程明确系统讲授医学 VLM、MLLM、影像与文本/知识图谱融合           |
| **B** | Tutorial  | [Generative Models for Synthesizing Medical Images (GenAI-Medical)](https://sites.google.com/stanford.edu/genai-medical/home)                                                           | MRI/CT 等医学图像生成；含多模态/跨模态合成与临床评估             |

### MICCAI 2026（2 条）

| 等级 | 类型 | 专题（入口） | 研究线索 / 判定依据 |
|:--:|:--|:--|:--|
| **A** | Tutorial  | [Multimodal Foundational Models for BioMedical Imaging](https://sites.google.com/view/miccai-2026-tutorial)                                                                                                  | 课程涵盖 VLM、医学 MLLM、图像与文本生成及相应评测                       |
| **B** | Tutorial  | [Clinical Pathology for AI Researchers: Diagnostic Reasoning, Regulatory Realities, & Multimodal Decision-Making](https://www.compayl.com/tutorial)                                                          | 含病理、放射影像、组学临床联合推理，但教程主要覆盖临床流程与监管                    |

### ISBI 2025（1 条）

| 等级 | 类型 | 专题（入口） | 研究线索 / 判定依据 |
|:--:|:--|:--|:--|
| **C** | Tutorial | [MHub.ai – Making AI in Medical Imaging simple and Reproducible](https://biomedicalimaging.org/2025/tutorials/) | MHub 主体是多格式医学模型容器、复现和部署；非融合学习专题 |

### ISBI 2026（0 条）

清单未收录该届会议的 Tutorial 专题。

## 官方 Tutorial 目录

| 会议 | Tutorial |
|:--|:--|
| MICCAI 2025 | [官方目录](https://conferences.miccai.org/2025/en/tutorials.asp) |
| MICCAI 2026 | [官方目录](https://conferences.miccai.org/2026/en/tutorials.asp) |
| ISBI 2025 | [官方目录](https://biomedicalimaging.org/2025/tutorials/) |
| ISBI 2026 | [官方目录](https://biomedicalimaging.org/2026/tutorials-2/) |

## 使用与核验说明

- Tutorial 按独立活动收录，相关 Workshop 与 Challenge 见归档。
- 个别条目目前仅有会议官方目录、专题简介或标题级证据，尚未完整核查全部议程；相关性分级可随新增一手资料进一步调整。
- 完整日程、讲者主页、Slides、视频及其他状态信息见[资源附录](archive/tutorial-resources.md)，本表保留专题入口、分级及核心判定依据。
