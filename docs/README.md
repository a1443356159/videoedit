# 研究与使用指南

[仓库首页](../README.md) · [受控续写任务](../benchmarks/director/README.md) · [Motion20 和补充实验](../benchmarks/motion20/README.md)

## 研究问题

| 从哪个问题出发 | 阅读路径 |
| --- | --- |
| Agent 怎样选择显式控制的内容 | [导演与渲染器的分工](control-allocation.md) → [运动模型及反事实预测](executable-motion.md) |
| 写出程序后，继续观察和决策有多少额外价值 | [历史决策复核](agent-decisions.md) → [冻结程序与在线 Agent 对照](../benchmarks/director/README.md) |
| 提供工具和经验是否改善成片 | [方法接口和四组设计](intervention-library.md) → [逐样本结果](../benchmarks/motion20/method_results.md) |
| 谁判断成片是否合格 | [独立评审标准](../skills/video-verifier/SKILL.md) → [匿名评审与解盲](../benchmarks/motion20/method_judge.py) |

## 运行路径

| 目标 | 入口 | 用途与限制 |
| --- | --- | --- |
| 自主导演 | [可信工作区](free.md) · [会话](../videoedit/director/session.py) · [渲染器](adapters.md) | 当前研究入口。独立 Agent 获取任务与接口，自行编程并选择提交分支 |
| 结构化文生视频 | [调用与 Agent 配置](generator.md) · [生成说明](../skills/video-generate/SKILL.md) · [参数](ablations.md) | `videoedit generate`、`--mailbox`、`TextToVideo` 的约定流程。使用受限程序和预设消息协议 |
| 离线修复 | [候选搜索、回放与验收](offline.md) · [离线说明](../skills/videoedit/SKILL.md) · [本地 VLM](qwen.md) | 已有成片或可重放的运行目录。可看到未提交的未来，结论与在线实验分开 |
| 独立核验 | [受控任务准备和核验](../benchmarks/director/README.md) · [逐帧浏览与同噪声对照](ablations.md) | 任务计划、成片与评审分开。文件完整性检查不代表视觉通过 |

自由工作区的 `videoedit.free` 继续提供客户端、常驻工作进程与旧导入路径。新代码从 `videoedit.director` 读取会话和工具，从 `videoedit.adapters` 接入模型。历史实验的目录与原始分组保持不变。

## 按问题检索历史工作

| 问题 | 方法、配置与记录 |
| --- | --- |
| 提前观察、延迟提交和回退 | [时机试验](motion-trials.md) · [固定策略消融](../experiments/README.md) · [延迟验收](guarded.md) · [跨块跟踪](tracking.md) |
| 连续纠正和未来预演 | [在线方法](methods.md) · [隔离预演](continuity.md) · [未来反馈重写](../benchmarks/motion20/feedback_study.md) |
| 材质、纹理、历史干扰 | [颜色与细节](material.md) · [早期材质记忆](retention.md) · [选择性历史](router.md) |
| 自由编程与在线干预 | [自由生成](../benchmarks/motion20/free_study.md) · [独立生成实测](live-trials.md) · [原始设计](method.md) · [早期运行方法](active.md) · [开发集结果](active-results.md) |
| 重放仓库内的实验记录 | [离线记录](experiments.md) · [实验配置](../examples/generation/) · [主要对照数据](../benchmarks/motion20/results/methods/full/) |

新实验由独立视觉 Agent 评审。早期自动打分仅在相应历史报告中保留，便于核查原结论。
