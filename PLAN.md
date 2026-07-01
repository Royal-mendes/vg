# Visual Grounding × Agent 技术方案（单卡 4090，1–2 周极速）

> 目标期刊：MDPI *Technologies* (ISSN 2227-7080)
> 推荐专刊：**Advanced Technologies in Computer Vision and Applications**（截止 2026-10-30）
> 算力：单张 RTX 4090 (24 GB) ｜ 时间窗：1–2 周

---

## 1. 选题定位与新颖性

### 1.1 问题
视觉指代定位（visual / referring expression grounding）在复杂指代句上仍易失败，典型失败模式：
- **多属性叠加**：*"the person in red holding a cup on the left of the car"*
- **空间关系**：left/right/above/below/between，需多个物体联合推理
- **歧义/干扰物**：同类多个候选，单次预测易选错

单次前馈的 VLM/Grounding DINO 直接出框，缺乏"分解—验证—纠错"的能力。

### 1.2 核心想法（贡献点）
提出一个 **训练即可选、默认 training-free** 的 agentic grounding 框架（暂名 **DeRecG** — *Decompose–Verify–Rectify Grounding*），将复杂指代句拆成约束图，agent 调用开放词表检测器作为"工具"，对候选框做几何+VLM 混合验证，并在置信度不足时自我纠错重规划。

**三条新颖性 hook（供写论文打点）**：
1. **分解—验证—纠错闭环**：对比单次 grounding 的 ablation 增益（证明 agent 多步 > 单步）。
2. **几何 + VLM 混合验证**：空间关系用便宜且确定的几何推理（候选框相对位置），属性用 VLM 视觉判定 —— 降低纯 LLM 幻觉、提速。
3. **置信度驱动的自纠错**：对硬样本重规划（放宽最弱约束 / 局部放大 / 扩词表重检），显著拉高 hard-case 准确率。

### 1.3 与最新工作差异化（基于本会话检索）
- ≤6mo 最新：3D grounding（Hassan 2026）、机器人工具 grounding（GROW², Deng 2026）、世界模型 agent（Zhang 2026）—— 均非 2D 指代。
- Grounded SAM (Ren 2024)：检测+分割组装，**无多步推理/纠错**。
- NavGPT (Zhou 2024)：LLM 显式推理用于导航，非 grounding。
- 我们定位：**2D 复杂指代的多步 agent grounding，training-free、单卡可复现** —— MDPI Technologies 强调"完整实验细节、可复现"，正好契合。
- 写作前会对 RefCOCO agent/VLM grounding 做 2–3 轮定向文献检索补全 related work。

---

## 2. 方法架构

```
指代句 s ──▶ [1. Decompose] ──▶ 约束图 G = {head_obj, attrs[], rels[]}
                                      │
                                      ▼
                         [2. Candidate Gen]  调用 Grounding DINO（+SAM可选）
                                      │  每个提及物体 → 候选框集
                                      ▼
                         [3. Verify]  ── 属性: VLM 判定 (Qwen2-VL-2B)
                                      ── 关系: 几何推理 (box 相对位置)
                                      │  每个候选打分 → 排序
                                      ▼
                       ┌─ top-1 置信度 ≥ τ ? ──Yes──▶ 输出框
                       │
                       No
                       ▼
                 [4. Rectify]  重规划: 放宽最弱约束 / ROI 放大 / 扩词表重检
                       │            (最多 K 步，K=2 默认)
                       └────────▶ 回到 [3]
```

### 2.1 各模块
- **Decompose**：用 VLM（或小 LLM）把 s 解析为 JSON 约束图。few-shot prompt，无需训练。
- **Candidate Gen**：Grounding DINO Swin-T（开放词表检测，~1.5 GB，4090 飞快）。对每个名词取 top-m 框。可选 SAM 出 mask 用于细粒度属性判定。
- **Verify**（复用同一个 Qwen2-VL-2B，不再单设验证器）：
  - 属性约束 → VLM 对每个候选裁剪区做 yes/no 判定（"Is the person wearing red?"）→ 置信度。
  - 关系约束 → 候选框几何（中心相对位置 + IoU），确定性地满足 left/right/above/below/between。
  - 综合分数 = w_a·属性分 + w_r·关系分。
- **Rectify**：若 top-1 分数 < τ 或关系冲突，agent 选择动作：放宽最不确定的约束、对 ROI 放大重检、或用同义词扩词表重检。最多 K 步。

### 2.2 为什么适合 4090 + 极速
- **默认全程推理，不训练** → 迭代以"分钟"计。
- Grounding DINO-SwinT ~1.5 GB；Qwen2-VL-2B fp16 ~5 GB（单一 VLM 同时承担 Decompose+Verify），均轻松放入 24 GB。
- 仅一个 VLM 常驻，无需多模型 load/unload，简化工程。
- 2B VLM+图，4090 上 ~5–10 sample/s；RefCOCO 系列 val/test ~10k 条 × 2–4 步 ≈ 1–3 小时/数据集 → 1–2 周内可跑完全集+消融+7B 对比档。

---

## 3. 数据与评测

| 数据集 | 用途 | 规模(val/test) | 指标 |
|---|---|---|---|
| RefCOCO | 主实验 | val/testA/testB | Accuracy@0.5 IoU |
| RefCOCO+ | 主实验（无位置词，更难） | val/testA/testB | Acc@0.5 |
| RefCOCOg | 主实验（长句、复杂关系） | val/test | Acc@0.5 |

- 数据可从官方/常用镜像下载（HuggingFace `yufeng/RefCOCO`、`nnplsek/RefCOCO` 等），含图片+COCO标注+split。
- 另按难度分层评测：短句 vs 长句；含关系 vs 不含关系；多同类 vs 单同类 —— 用于证明 agent 在**硬样本**上增益更大（论文卖点）。

---

## 4. 实验设计

### 4.1 主对比（Baselines）
1. Grounding DINO（zero-shot 检测出框，取 top-1）
2. Qwen2-VL-7B（zero-shot bbox 直接预测）
3. Grounded SAM（检测+分割，bbox 取分割外接框）
4. MM-Grounding-DINO（若时间够，作为强基线）
5. **Ours (DeRecG)** — full

### 4.2 消融（证明每个模块有效）
- w/o Decompose（整句直接喂验证）
- w/o Rectify（单次验证即输出）
- w/o 几何验证（关系全靠 VLM）
- 主模型规模：2B vs 7B（**卖点：证明 2B+agent 多步可追近甚至超过 7B 单次 grounding**）
- Rectify 步数 K = 0 / 1 / 2 / 3

### 4.3 分析实验
- 按句长/含关系/同类数分层增益曲线
- 纠错步数 vs 准确率（硬样本提升）
- 速度/调用量对比（agent 多步的代价-收益）
- 定性失败案例 & 成功纠错可视化

---

## 5. 技术栈

| 组件 | 选型 | 备注 |
|---|---|---|
| 主 VLM（Decompose+Verify） | Qwen2-VL-2B-Instruct | 轻量、快、单卡友好；7B 仅作对比档 |
| 开放词表检测 | Grounding DINO Swin-T | 4090 友好 |
| 分割(可选) | SAM ViT-H 或 FastSAM | 细粒度属性 |
| Agent 框架 | 自写轻量 ReAct loop（不依赖重型框架） | 控制调用步数 |
| 评测 | 官方 RefCOCO eval 协议 | IoU@0.5 |
| 推理加速 | bf16 + flash-attn2 + 4-bit(可选) | 降显存提速 |
| 框架 | transformers + transformers_grounding / 直接 HF | |

### 5.1 4090 显存预算（推理，bf16）
- Grounding DINO-SwinT ≈ 1.5 GB
- Qwen2-VL-7B ≈ 15 GB（或 AWQ/4-bit ≈ 6 GB）
- Qwen2-VL-2B(验证器，可按需加载) ≈ 5 GB
- 图像编码 + 激活 ≈ 2–3 GB
- **合计 < 24 GB，安全。**（如同时驻留，用 4-bit 主模型留余量。）

---

## 6. 时间线（14 天）

| 天 | 任务 |
|---|---|
| D1 | 环境：cuda/torch/transformers；下载 RefCOCO 三集；跑通 Grounding DINO + Qwen2-VL 推理 demo |
| D2 | 基线评测脚本：Grounding DINO、Qwen2-VL zero-shot，在 RefCOCO val 出首组数 |
| D3 | Decompose 模块（JSON 约束图解析）+ Candidate Gen 接口 |
| D4 | Verify 模块（VLM 属性 + 几何关系），端到端跑通单样本 |
| D5 | 全量 val 跑通 + 调 τ/w；修 bug |
| D6 | Rectify 模块（重规划：放宽/ROI放大/扩词表） |
| D7 | Rectify 调参 + 全量 val 重测 |
| D8 | 全量 testA/testB/test + RefCOCO+/g |
| D9 | 消融全部跑完；Grounded SAM 基线 |
| D10 | 难度分层分析 + 定性可视化 |
| D11 | 起草论文：intro/method/experiments |
| D12 | 补 related work（定向检索）、图表定稿 |
| D13 | 自审、补实验/查漏 |
| D14 | 提交前终检（按 MDPI 模板） |

**缓冲**：若 D8–9 超时，可只保留 RefCOCO + RefCOCOg 两集 + 关键消融，仍足够 MDPI Technologies 体量。

---

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| VLM bbox 输出不稳定/格式漂移 | 用 Grounding DINO 作为主候选源，VLM 只做判定（更稳） |
| Agent 多步拖慢评测 | 默认 K=2；用 2B 验证器；批量推理；必要时对低难样本早停跳过纠错 |
| 4090 同时驻留多模型显存紧 | 主模型 4-bit；验证器按需 load/unload |
| 复杂句分解出错 | few-shot + JSON schema 校验 + 失败回退整句 |
| 新颖性被审稿质疑 | 强调"混合几何+VLM验证"与"自纠错闭环"两条；充足消融+硬样本分析 |

---

## 8. MDPI Technologies 投稿契合度

- 专刊 **Advanced Technologies in Computer Vision and Applications**（截 2026-10-30）明确收录 object detection/segmentation/multimodal learning —— 完全命中。
- 期刊"无篇幅上限 + 完整实验细节可复现"→ 我们 training-free、单卡、全开源，复现性是亮点。
- 一审中位 ~19 天，适合极速节奏。
- 结构建议（无严格模板，常规 IMRAD）：Abstract → Intro → Related Work → Method → Experiments → Ablation → Analysis → Conclusion。
- 引用风格：MDPI 标准（数字，方括号），文中 `[1]`，参考文献按 MDPI 格式。

---

## 9. 待你确认后的下一步
1. 搭项目骨架（`src/{decompose, detect, verify, rectify, agent, eval}` + `scripts/`）。
2. 写 `requirements.txt` + 环境检查脚本。
3. 实现 Decompose + Candidate Gen，端到端单样本跑通。
4. 并行准备 RefCOCO 数据下载脚本。

（确认方向后我会直接开始落地代码与实验。）