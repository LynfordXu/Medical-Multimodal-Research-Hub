# Reconstruction and Generation

同一幅合成图可以在多个层面接受监督。ASLDM 将潜空间去噪与解码图像关联，Q-MMTN 比较局部解剖关系，MMDM 约束跨切片血管连续性，UniSpine-GS 让结构清晰的像素获得更大权重。

## 方法索引

### Loss

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2026 | IEEE TMI | ASLDM | 眼眶、脑肿瘤多序列 MRI | 轮廓与分割引导去噪，解码后加空间掩码 L1 和 SSIM，原式模态掩码方向存疑 | [Paper](https://doi.org/10.1109/TMI.2025.3648852) · [Cite](references.md#zhou2026asldm) | [Eq. (5)–(8), (10)–(14)](records/generation.md#asldm) | [作者推理代码](https://github.com/zltshadow/ASLDM/blob/555279e607c7e8d51274c1d9ddb9e082326f0f8b/test.py#L183-L249) |
| 2026 | IEEE TMI | Q-MMTN | T1、T2、b0 → DWI | 按 b 值选择重建目标，结合 q 空间条件对抗与局部自相似性，公开实现改用特征 L1 | [Paper](https://doi.org/10.1109/TMI.2025.3618683) · [Cite](references.md#zhu2026qmmtn) | [Eq. (9)–(12)](records/generation.md#q-mmtn) | [作者训练模块](https://github.com/Idea89560041/Q-MMTN/blob/01292899d137b4c885ef8eff8045239681ced53e/mains/trainer.py#L131-L178) |

### Loss Weighting

| Year | Venue | Method | Modality | Key Idea | Paper | Formula | Code |
|---|---|---|---|---|---|---|---|
| 2025 | MICCAI | MMDM | T1W、T2W、FLAIR → TOF-MRA | 原图与双向最大强度投影共同监督四路输出，仅单模态分支权重引入扩散方差 | [Paper](https://doi.org/10.1007/978-3-032-05325-1_17) · [Cite](references.md#yu2025mmdm) | [Eq. (5)–(7), (11)](records/generation.md#mmdm) | [作者实现](https://github.com/taozh2017/MMDM-Syn/blob/74dcea2a89bb58c6a0ac502b9c5f45369fcf880c/utils/loss.py#L27-L81) |
| 2026 | MICCAI | UniSpine-GS | 脊柱 CT 或三维超声 → 新视角投影 | 单域逐体优化时，真实投影的边缘与高频残差经分位数门控，逐步增大 Charbonnier 项中结构像素的权重；跨成像域仅作迁移参照 | [Paper](https://doi.org/10.1007/978-3-032-38189-7_55) · [Cite](references.md#chen2026unispinegs) | [Eq. (6)–(9)](records/generation.md#unispine-gs) | [作者实现](https://github.com/orangeisland66/UniSpine-GS/blob/137f4405fb2cb651ad245be13de53d8ae0b032f7/train.py#L93-L128) |

## 详细记录

- [Generation 方法记录](records/generation.md)
