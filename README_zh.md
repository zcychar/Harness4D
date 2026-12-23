# Harness4D（中文概览）

**面向单目 4D Real2Sim 的闭环感知与物理验证 Harness，附 Meta-Harness 提示词、验证工具与 `MVOIK-4D` 上从 `Mini-BVB` 迭代到 `Harness4D` 的参考样例。**

[![arXiv](https://img.shields.io/badge/arXiv-2612.08678-b31b1b.svg)](https://arxiv.org/abs/2612.08678)

[arXiv 论文](https://arxiv.org/abs/2612.08678) · [修订稿 PDF](./paper/Harness4D.pdf) · [投稿源码 ZIP](./paper/Harness4D_arxiv.zip) · [投稿摘要与实验结果](./paper/README.md#submission-abstract) · [Quickstart](./QUICKSTART.md) · [English README](./README.md) · [`MVOIK-4D` 演化样例](./meta-harness/examples/mvoik4d_from_minibvb/LINEAGE.md)

## 概览

论文 [*Harness4D: Closed-Loop 4D Perception, Physical Verification, and Interaction-Specific Refinement for Agentic Monocular Real2Sim*](https://arxiv.org/abs/2612.08678) 配套精简代码，包含两部分：

- **[`harness/`](./harness)（`harness4d`）**：通用单目 4D Real2Sim Harness（`pip install -e ./harness`），提供 4 条命令（也可通过 [`SKILL.md`](./harness/skills/harness4d/SKILL.md) 接入外部 Coding Agent）：
  - `observe` / `track`：4D 几何与追踪（深度边缘腐蚀、显式 `NaN` 遮挡账本、自适应前景路由，以及可配置 `strategy` / `base_frames` / `extra_frames` / `min_frame_gap` 的事件窗采样，默认 `12 + 4`）。
  - `check`：无头 Blender 全时间轴审计（`Collection` 分组 BVH 穿模、6 射线奇偶实心吞没、不透明 RGB 世界检查、相对实际背景的 CIE Lab 边界对比度、可选源视角实体锁与 SHA-256 回执）。
  - `run`：接入任意 OpenAI-compatible 视觉模型的极简多轮闭环。
- **[`meta-harness/`](./meta-harness)**：外环迭代提示词与规范（[`SKILL.md`](./meta-harness/skills/evolve-harness/SKILL.md)、[`ONBOARDING.md`](./meta-harness/ONBOARDING.md)、[`PROTOCOL.md`](./meta-harness/PROTOCOL.md)、[`ANTI_PATTERNS.md`](./meta-harness/ANTI_PATTERNS.md)）、两个独立 Python 验证脚本（[`validate_candidate.py`](./meta-harness/tools/validate_candidate.py) 与 [`gate.py`](./meta-harness/tools/gate.py)），以及 [`MVOIK-4D` 参考样例](./meta-harness/examples/mvoik4d_from_minibvb/README.md)（含 `domain_spec.md`、`seed_config.yaml`、`evolution_summary.jsonl`、短报与诊断 JSON 片段）。

![单个场景中的重建与验证，以及跨场景的 harness 修改评估](./paper/architecture.png)

## 快速使用

**物理验证实验分支** · [如何用原始 Blender 场景复核夹持](./CONTACT_REPLAY.md)。检查两帧之间的相交，取消负载的动画驱动，再对照原轨迹核实实际搬运与位移误差。拓扑改变导致不可比的片段会保留在分母中。

**合作讨论** · [删掉物体的动画，夹爪还能把它带走吗？](./docs/grasp-research.zh.md) · [待办清单与实验设计](./docs/TODO.md)

安装、离线验证、视频运行与校验/门控命令见 [QUICKSTART.md](./QUICKSTART.md)（详细文档见 [`harness/README.md`](./harness/README.md) 与 [`meta-harness/README.md`](./meta-harness/README.md)）。

## 开源协议

Apache License 2.0，详见 [LICENSE](./LICENSE) 与 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
