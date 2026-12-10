# Harness4D（中文概览）

**一套精简、通用的 4D Real2Sim Harness，以及用于从 `Mini-BVB` 逐步迭代出它的 Meta-Harness 提示词、验证工具与 `MVOIK-4D` 演化样例。**

> 完整英文文档见 [README.md](./README.md)。

## 仓库组成

1. **[`harness/`](./harness)（`harness4d`）**：通用、精简的单目 4D Real2Sim Harness，提供 4 条核心命令：
   - `harness4d observe`：提取相机位姿、近似 3D 点云、背景无关自适应前景路由、显式 `NaN` 遮挡账本，以及**可自定义参数的事件窗采样**（`strategy`、`base_frames`、`extra_frames`、`min_frame_gap`，默认 `12 + 4`）。
   - `harness4d track`：按需对指定 2D 框或点做局部区域 4D 追踪。
   - `harness4d check`：无头 Blender 全时间轴审计（`Collection` 分组 BVH 穿模、6 射线奇偶实心吞没、不透明 RGB 世界检查、相对实际背景的 CIE Lab 边界对比度、可选源视角实体防合并锁、Blender 5.x 安全 BMesh 构造与 SHA-256 回执）。
   - `harness4d run`：接入任意 OpenAI-compatible 视觉大模型的极简多轮闭环；也可直接通过 [`harness/skills/harness4d/SKILL.md`](./harness/skills/harness4d/SKILL.md) 挂载到外部 Coding Agent。
2. **[`meta-harness/`](./meta-harness)**：面向 Harness 迭代的 Markdown 提示词与规范、2 个独立 Python 验证脚本，以及 1 个 `MVOIK-4D` 参考样例：
   - **Prompt 与规则**：[`skills/evolve-harness/SKILL.md`](./meta-harness/skills/evolve-harness/SKILL.md)（单轮 proposer 提示词，含 `CAN/CANNOT` 与反过拟合准则）、[`ONBOARDING.md`](./meta-harness/ONBOARDING.md)、[`PROTOCOL.md`](./meta-harness/PROTOCOL.md)（5 条铁律）、[`ANTI_PATTERNS.md`](./meta-harness/ANTI_PATTERNS.md)（6 类验证器/指标捷径）。
   - **验证脚本**：[`tools/validate_candidate.py`](./meta-harness/tools/validate_candidate.py)（静态防泄露、反特化关键词与入口契约检查）和 [`tools/gate.py`](./meta-harness/tools/gate.py)（配对零退化硬门控 + bootstrap 95% CI）。
   - **具体样例**：[`examples/mvoik4d_from_minibvb/`](./meta-harness/examples/mvoik4d_from_minibvb/LINEAGE.md) 展示如何在 `MVOIK-4D` 上从 `Mini-BVB`（[`seed_config.yaml`](./meta-harness/examples/mvoik4d_from_minibvb/seed_config.yaml)）经 10 步人机协作迭代演化到 `Harness4D`（含 `domain_spec.md`、`evolution_summary.jsonl`、≤ 30 行短报 `reports/` 与 4 份脱敏真实诊断 `traces/*.json`）。

## 快速使用

```bash
pip install -e ./harness

# 自定义事件窗采样参数（例如 8 个基础窗 + 6 个事件帧）
harness4d observe video.mp4 --out ws/ref_4d --base-frames 8 --extra-frames 6

# 评测前做源码防泄露 / 反特化校验
python meta-harness/tools/validate_candidate.py \
  --target harness/src --target harness/prompts \
  --forbidden meta-harness/examples/mvoik4d_from_minibvb/forbidden_references.yaml
```

## 开源协议

采用 [Apache License 2.0](./LICENSE)；Blender 仅作为外部无头子进程调用，第三方权重与边界见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
