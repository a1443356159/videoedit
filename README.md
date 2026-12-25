# Agent as Director, Diffusion as Renderer

### Autonomous Long-Horizon Video Generation through Executable World Models

**设计原则是让 Agent 尽可能精确地控制世界的运动与空间结构，同时给 Diffusion 留出充分的外观生成自由度。**

跟拍一匹奔马时，蹄子落地的时刻、支撑点相对地面的速度、相机和远近景的视差必须相容。下一丛草长什么样，却可以由渲染器决定。把同一块草地循环贴到片尾，即使步态正确，场景也会失去可信度。

我们研究 Agent 能否把世界知识写成**可执行的状态与运动模型**，根据实际画面修正预测。核心问题是，随着场景变化，Agent 怎样判断哪些信息需要显式控制，哪些可以交给 Diffusion 自主生成？

[控制分工与方法](docs/control-allocation.md) · [Agent 决策分析](docs/agent-decisions.md) · [受控续写任务](benchmarks/director/README.md) · [已有实验](benchmarks/motion20/README.md) · [文档索引](docs/README.md)

## 导演如何工作

```mermaid
flowchart LR
    P[原始提示词] --> A[Agent 观察并决策]
    A --> W[可执行世界模型]
    W --> C[预测运动与空间约束]
    C --> R[Diffusion 渲染]
    R --> V[解码后的连续帧]
    V -->|核对结果、修正或回退| A
    A -->|选定完整分支| F[成片]
    F --> J[独立 Agent 盲评]
```

- **导演**维护主体、相机、环境和仍然有效的历史事实。它可以自行写程序、试算未来、保留当前结果或从旧前缀重做。[会话与分支](videoedit/director/session.py)负责记录和预算，决策由外部 Agent 作出。
- **渲染器**接收运动、几何或局部外观引导，生成连续画面。[Self Forcing / Wan](videoedit/adapters/wan.py) 支持在干净预测上读写 RGB 或 latent，并把结果带入后续生成。
- **独立评审**依据原始指令和匿名成片判断物理、动作、连续性与外观，标记首次持续失效和严重瞬时错误。参见[评审标准](skills/video-verifier/SKILL.md)。

## 当前研究

| 问题 | 可用工具或证据 | 仍需验证 |
| --- | --- | --- |
| 运动和纹理如何分开控制 | [轨迹与形变](videoedit/director/motion.py)、[低频结构引导](videoedit/director/background.py) | 相同运动目标下，能否减少塑料感、重影和重复纹理 |
| 新进入视野的场景如何延续 | [历史视图重投影和背景单独检查](docs/control-allocation.md) | 新区域能否自然展开，镜头回到旧地点时能否保持一致 |
| 在线决策带来多少增益 | [截球、行船、分拣、织物四个任务](benchmarks/director/README.md) | 意外变化后，在线 Agent 能否超过同一起点、可读新画面的冻结程序 |

**已有证据。** [四组实验](benchmarks/motion20/method_results.md)共交付 96 条视频。原 20 例中，自由 Agent 通过 12 例，三种增加指导或示例的条件各通过 11 例，每种都引入了新的严重退化。自由 Agent 继续作为比较基准。

[奔马补充实验](docs/agent-decisions.md)中，开放运动工具和示例的 E 组在同一提示词的三个种子上，首评与复核均获第一且通过。M03 最后 19 个块一次调用完成。这支持 Agent 能构建有效的运动程序，长程在线决策增益与跨场景泛化仍待验证。

## 从哪里开始

在仓库根目录使用 Python 3.10+。先用标准库查看任务，并为分拣实验准备一个新的宿主目录。

```sh
python -m benchmarks.director list
python -m benchmarks.director prepare dispatch work/dispatch --seed 42
```

将 `prompt.txt` 和工具接口交给生成 Agent，`review.txt` 交给独立评审，`host.json` 由宿主私存。以上命令只准备任务。受控视觉事件还需接入环境提供者，[核验命令与输入格式](benchmarks/director/README.md)已提供。

安装本地工具并运行测试。

```sh
python -m pip install -e ".[media,pixels]"
python -m unittest discover -s tests
```

| 目标 | 入口 |
| --- | --- |
| 让独立 Agent 自由编程，控制生成和回退 | [准备可信工作区](docs/free.md) → [会话接口](videoedit/free/api.md) → [可选方法](docs/control-allocation.md) |
| 从一段提示词生成 MP4 | 配置[模型和权重](docs/adapters.md)与[视觉 Agent](docs/generator.md)，使用 `videoedit generate "提示词"` 或 `TextToVideo` |
| 接入其他模型 | [导演会话与渲染器边界](docs/adapters.md) |
| 复核旧结果或重放实验 | [实验导航](benchmarks/motion20/README.md) · [配对与消融](docs/ablations.md) · [离线候选搜索](docs/offline.md) |

包名 `videoedit-loop`，Python 模块和命令名 `videoedit`。仓库不包含模型权重或托管的 Agent 服务。自由工作区直接执行 Python，仅用于可信环境。
