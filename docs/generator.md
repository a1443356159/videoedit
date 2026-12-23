# 由独立 Agent 驱动的文生视频系统

设置实验参数、启动同种子对照、导出回退慢放、生成可逐帧播放的页面和恢复连接中断的任务，请参阅[配对与消融](ablations.md)。

调用者给一段文字，成功时取回一个静音 MP4。一次生成有自己的目录、计划、视觉证据、长期状态和提交记录。Agent 在看到当前预测后选择是否写程序，在看到真正生成的帧后决定是否提交。渲染器提供可暂停的扩散采样、受限像素操作、历史读取和写回。主 Agent 只负责启动、核验与研究评估。

```mermaid
flowchart TD
    A[用户文本] --> B[独立 Agent 制定镜头计划并调用渲染器]
    B --> C[读取已提交历史并生成 S2 干净预测]
    C --> D{Agent 检查证据}
    D -->|需看清| E[S3 干净预测]
    D -->|有可操作的错误| F[编写像素程序并写回预测]
    E -->|编辑| F
    D -->|保留或记录未解决| G[剩余去噪]
    E -->|保留或记录未解决| G
    F --> G
    G --> H{Agent 检查真实输出和接缝}
    H -->|当前块最多一次| I[退回草稿并说明修正目标]
    I -->|相同历史与噪声，须改写程序| C
    H -->|通过| J[提交并更新跨块状态]
    J -->|还有下一块| C
    J -->|末块通过| K[编码、核验、发布 MP4]
    H -->|无法验收| L[终止并保留诊断]
```

## 调用

使用 Python 3.10+，在仓库根目录安装 `python -m pip install -e ".[media,pixels]"`。内置 Self Forcing 后端还需要[上游环境和权重](adapters.md)，运行时进入包含 Self-Forcing、wan_models 和 checkpoints 的模型工作目录。若使用狗、马或汽车的主体工具，须准备 torchvision 和 Mask R-CNN ResNet50 FPN V2 默认权重。离线环境应提前放入 Torch 缓存。推理需要可用的 GPU。运行测试不需要这些模型资源。

### 接入一个视觉 Agent

| 接入方式 | 宿主职责 |
| --- | --- |
| 子 Agent | 给全新上下文一个文本任务，加载[生成说明](../skills/video-generate/SKILL.md)，由它启动 `videoedit generate --mailbox` 并在同一轮任务中处理每个观察包 |
| 兼容 Chat Completions 的服务 | 设置 `VIDEOEDIT_URL`、`VIDEOEDIT_MODEL` 和服务需要的 `VIDEOEDIT_API_KEY`。首轮纯文本，后续请求带 JPEG。每次请求独立，历史由数据包重建 |
| 外部 Agent 命令 | 将 `VIDEOEDIT_DIRECTOR` 设为可信程序的 JSON 参数数组，例如 `["python","/opt/my_agent.py"]`。每个包调用一次，末尾追加包的绝对路径，标准输出仅允许一份 JSON。适合封装其他模型的原生接口 |
| Python | `TextToVideo(agent=callback)`。回调接收包目录 Path，返回一个字典。若回调自己保存对话，需按运行目录隔离会话 |

显式的 Python 回调或 `--mailbox` 优先，其次使用命令，最后使用服务。缺少配置会直接报错。接入外部服务时提示词和图像会发往已配置的地址。仓库不自带账号、密钥或自动创建第三方会话的权限。目录隔离用于组织证据，限制独立进程的文件访问仍由宿主负责。

下面假设已经按[本地服务说明](qwen.md)启动服务并在当前环境设好密钥。

```bash
export VIDEOEDIT_URL=http://127.0.0.1:8765/v1
export VIDEOEDIT_MODEL=Qwen3-VL-30B-A3B-Instruct
export VIDEOEDIT_API_KEY="$VIDEOEDIT_KEY"
videoedit generate "沿弯曲山路行驶的蓝色汽车，跟拍镜头保持道路和车轮接地点可见。"
```

客户端在 URL 后附加 `/chat/completions`。成功时命令行标准输出给出最终文件路径，决策通知和进度走标准错误。也可以在宿主中先完成配置。

```python
from videoedit import TextToVideo, verify_generation

model = TextToVideo(blocks=40, seed=91403, root="runs")
video = model.generate("跟拍一只沿沙滩持续向左奔跑的金毛犬，保持湿毛细节和自然步态。")
report = verify_generation(video.parent)
```

默认首块 9 帧，后续每块 12 帧，16 fps。40 块共 477 帧，约 29.81 秒。种子和长度是部署参数。固定种子控制扩散噪声，外部 Agent 的回答仍可能变化。

### 独立子 Agent 的文件接口

`--mailbox` 模式下，子 Agent 启动生成后保持进程运行。收到 `DIRECTOR <绝对路径>`，确认该目录有 READY，依次读取 system.md、input.json 和 images 数组列出的每张图片。把本轮 JSON 决定通过标准输入发送给 `videoedit reply "$PACKET"`。命令验证协议并原子发布同目录旁的回复文件，已发布的回复不能覆盖。外部命令与文件模式每次默认等待 600 秒。服务模式设置 600 秒网络超时。协议拒绝的回复可在同一份证据上重答一次。工具异常、超时、重复无效回答和拒绝验收都不会退化为固定策略生成。

## Agent 看到什么，能做什么

协议以[导演提示词](../videoedit/prompts/director.md)、[像素语言](../videoedit/prompts/active.md)和[程序校验](../videoedit/generation_protocol.py)为准。图中 F 是已生成的 RGB 帧，S 是当前干净预测，D 是编辑目标。模型按以下三个阶段交互。

| 阶段 | 提供的证据 | 允许的决策 |
| --- | --- | --- |
| plan | 用户原文、时长、渲染能力 | `render`，给出扩散提示词、计划、可分割主体类别 |
| predict | 早期锚点、近期接缝、当前整块预测、同一步的历史预测、上次修改的实际结果、最近的测量 | `keep`、`edit`、`unresolved`。在 S2 还可 `inspect` 继续看 S3 |
| review | 当前块全部成帧、与前块接缝、编辑前后对照，末块额外提供全片抽样 | `continue`、`revise`、`abort`，仅末块可 `finish` |

每次验收重写六项长期状态。identity 记录身份和稳定外观，motion 记录主体相对地面的运动和接触，camera 记录机位与场景，material 记录材质和光照，risks 标注未解决问题，next 给出下一块要验证的现象。整段提示词保持稳定。只有验收通过的状态会成为后续块的历史。

- **像素修改**　Agent 为当前证据编写受限数值表达式。支持随时间变化的几何重采样、前景和背景的调色、主体 Lab 增量和多尺度细节。狗和马从 B4 起可以引用 B1–3 的早期躯干材质。执行器解析白名单语法，不运行模型输出的 Python。允许保留原预测，也要给出证据和预期。
- **去噪与写回**　内置后端在四步采样中的 S2 或 S3 对整块干净预测操作。原始与编辑图像使用相同历史窗口编码，将 latent 差量加到预测，剩余两步或一步负责润色。记录 RGB 平均绝对变化和按模型精度写回后的 latent 均方根变化。成片相对预测还会受到后续去噪影响。
- **历史选择**　full 默认读取首块及最近五块。具备主体工具时，从 B5 验收起可为下一块选 clean 或 refresh。前者只改写预填充时读取的色偏历史副本，后者可在 S2/S3 引入早期参考与最近一块的辅助预测。操作受主体置信度与风险区域约束，可能没有生效。观察器测量风险不等于主动执行修复。
- **延迟提交**　每块验收前都是草稿。revise 保留失败样本和诊断，恢复解码缓存，以相同提示词、已提交前缀和按块索引的噪声重做一次。重做必须提交不同的像素程序才能继续。无法给出可辩护的程序时选 unresolved 并终止。失败草稿不会成为后续 KV、锚点或材质参考。当前只支持退回尚未提交的这一块，无跨已提交块回退，也没有多候选择优。

## 核验与研究边界

```bash
videoedit verify-generation runs/<运行编号>
```

核验程序离线重读证据、回复、状态传递、应用事件和渲染回执，解码 MP4 检查帧数和帧率，复核文件摘要。首次发布前执行同样的检查。多次生成互不覆盖。运行目录默认被 Git 忽略。

| 路径 | 内容 |
| --- | --- |
| requests/ | 按次序编号的证据包、提示词和回复。重答保留独立记录 |
| timeline.json | 通过协议校验的所有调用，包括退回的草稿 |
| render/bNNNN/ | 当前块预测、可选编辑目标、写回事件、验收决定、成帧及原生后端的提交 latent |
| render/discarded/ | 被退回的草稿，用于研究回退原因 |
| manifest.json | 接入方式、后端、决策次数、提交的编辑块、退回块、历史调用和校验摘要 |
| video.mp4 或 failed.json | 验收成功的成片，或失败阶段与异常类型。失败时不得发布临时文件 |

核验可以发现缺少步骤、未写回和记录被意外改动。无法证明某一模型真的读懂了图、某个回调一定来自独立 LLM，或干预改善了物理一致性。研究时应报告具体 Agent 身份、运行模式、编辑次数和未解决缺陷。旧的离线选片、固定路由和批量消融保留各自入口。评估新系统需要另做配对实验。

## 扩展渲染器

在 Python 端注入 `TextToVideo(renderer=render, profile=RenderProfile(...))`。自定义后端可设置帧率、首块与后续块帧数、两处预览后各剩多少步、是否启用主体工具与回退。S2、S3 是协议中的早晚检查点。后端要提供以下行为。

1. 实现 `render(task, out, *, controller)`，在新建的 out 内保存 task.json。按块递增生成，帧名使用从 01 开始的零填充编号。
2. 每块在 step2 和 step3 目录保存实际预测预览，供后续同阶段比较。若 `controller.wants(b, s)` 返回真，须暂停并调用 `controller.decide(out, b, s)`。有程序时执行并写回，保存 draft2 或 draft3。禁止预生成剩余未来供 Agent 查看。
3. 在 bNNNN/frames 保存全部 RGB，写 events.json，至少含 block、seed、frames、history 和 edits。每个实际编辑记录 step、program、rgb_mae、latent_rms。调用 `controller.review(block_dir, b)`。返回 False 时控制器已移走旧草稿，后端恢复所有未提交状态并重做。返回 True 才允许提交并前进。
4. 完成后提供 receipt.json，包含 task、adapter、lengths 与 branch.edits。只记录最终提交的 block、step、program。参见[原生实现](../videoedit/adapters/self_forcing.py)和[小型测试替身](../tests/test_generation.py)。

当前仅有 Self Forcing 接入真实在线采样。只能输出成片的服务可走旧的 RGB 审片流程，无法直接满足在线回调协议。单元测试使用固定回复、小尺寸测试帧、回环 HTTP 服务和 CPU 采样器替身，覆盖工具调用和状态管理，未测量模型画质。
