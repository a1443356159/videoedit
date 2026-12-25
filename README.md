# videoedit

**Agent as Director, Diffusion as Renderer: Autonomous Long-Horizon Video Generation through Executable World Models**

[下一阶段的四个任务与反事实实验](benchmarks/director/README.md)在相同开场后引入两次不可预知的变化，比较固定计划、可读画面的冻结程序和在线 Agent。任务准备与核验可运行，视觉事件接入与真实对照待测。

**研究主线**　[Agent 如何自主使用视频生成工具](docs/agent-decisions.md)。在同等预算下，研究它如何发现风险、选择办法、根据真实后续调整决策，以及从自己的候选中选出成片。Diffusion 提供预测与渲染，[运动建模](docs/executable-motion.md)、像素编程和历史选择按需使用。

**独立评审**　[评审指南](skills/video-verifier/SKILL.md)要求先按原指令逐片检查，再做匿名比较，记录持续错误和严重瞬时问题的时段。新的四组实验只用独立 Agent 验收。[已有结果](benchmarks/motion20/method_results.md)保留历史评测供追溯。

**按问题查找干预方法**　[实验入口与四组对照](docs/intervention-library.md)允许生成 Agent 直接编程改像素，调整历史读取，或尝试局部 KV 替换。经验与代码示例按需查阅。[试验记录](benchmarks/motion20/method_study.md)区分接口验证、成片质量和实际用量。

**一句提示词生成一段视频。** 外部调用者只提供文本。独立的视觉 Agent 负责规划、调用扩散模型、逐块观察干净预测、按需编写像素程序、维护跨块状态和验收成片。扩散模型负责局部渲染。成功时只返回一条 MP4 路径。

[通用纠错与隔离预演](docs/continuity.md) · [在线验证、时机与跨场景结果](benchmarks/motion20/continuity.md) · [在线方法详解](docs/methods.md) · [Motion20 配对测试](benchmarks/motion20/README.md)

**自由编程实验**　[只给原提示和底层接口](docs/free.md)，允许独立 Agent 自定时机、回退、读写 RGB 或 latent。[六次生成和停手续写](benchmarks/motion20/free_study.md)显示，连续纠偏能保住构图，撤掉控制后还会出现转尾追、越线和脚踏错位。该模式单独供实验使用。

**未来反馈重写实验**　[方法和配对结果](benchmarks/motion20/feedback_study.md)区分看过续写后重写程序、独立重写和只筛选首版。Self Forcing 支持实验性 `writeback` 选项，默认仍用原有残差写回。

**长程视角观测**　在实验配置中设 `"view_anchor": 4`，可对照已提交的参考画面和当前预测，检查渐进偏航、尺度变化与地面运动。见[状态与回退](docs/tracking.md)及[侧跟实验](benchmarks/motion20/viewpoint.md)。

**跨块规划**　通过 `--guarded --track --replan --forecast 4 --rolling`，Agent 在下一次预测前设定场景、主体和镜头目标。见[跟踪协议](docs/tracking.md)和[蓝车实验](benchmarks/motion20/rolling.md)。

**主动重构场景**　[scenery 实验配置](examples/generation/scenery.json)允许 Agent 在 S2 用非线性位移场改变道路、护栏和远景，再继续去噪。见[蓝车对照和逐帧结果](benchmarks/motion20/scenery.md)。可改变局部车道走向，尚未通过长程物理验收。

**跨块纠错实验**　`--guarded --forecast 4 --track` 让 Agent 在 S2 看到实际历史处理量，跟踪已经修复但可能复发的问题。叠加 `--replan` 后，回退时新导演可在重启块 S1 前重选历史。详见[状态与会话协议](docs/tracking.md)和[同种子时机、材质及在线实验](benchmarks/motion20/tracking.md)。两种设置都保留为实验选项。

实验入口 `videoedit generate --guarded` 支持按原文逐项验收、延迟提交和同噪声回退。参见[回退协议与复现](docs/guarded.md)和[开发集逐样本反馈与消融](benchmarks/motion20/guarded.md)。候选策略尚未通过升级验收，默认入口保持原有行为。

加入 `--forecast 4` 可让视觉 Agent 每个块预判未来四个块的镜头漂移、物理冲突和主体出框，声明预计失守时间、干预窗口与可回退位置。[预警实验](benchmarks/motion20/foresight.md)分开报告同噪声时机对照、二次纠错与停止编辑后的长程轨迹。

在[准备生成模型](docs/adapters.md)并[接入视觉 Agent](docs/generator.md)后即可调用。

```python
from videoedit import TextToVideo

model = TextToVideo()
video = model.generate("镜头沿海岸平移，跟拍一只湿毛金毛犬向左奔跑，脚掌踏过浅水。")
```

也可以让有独立上下文的子 Agent 按[生成工作流](skills/video-generate/SKILL.md)直接接管任务。主 Agent 无需指定错误、干预时刻、程序或历史策略。详见[新入口、时序图、后端协议与验收](docs/generator.md)和[系统提示词](videoedit/prompts/director.md)。

| 入口 | 用途 |
| --- | --- |
| `videoedit generate "提示词"` | 实时规划、纠错、验收。缺少 Agent 会报错 |
| `videoedit generate --mailbox "提示词"` | 由独立子 Agent 用文件接入，配合 `videoedit reply` |
| `videoedit verify-generation <运行目录>` | 复查决策、实际写回、回退、帧数和文件完整性 |

当前内置在线后端为 Self Forcing。每块最多退回一次未提交的草稿，沿用原噪声，须写新纠错程序。[五组独立 Agent 在线实测](docs/live-trials.md)覆盖海滩奔犬、林道赛车与草地奔马，包含[实际程序、回退记录和逐块统计](examples/live/)。下面的历史实验使用不同入口。

[物理状态与干预时机试验](docs/motion-trials.md)记录了同种子的主动纠错、延迟至 B13 再允许干预、单次像素修正和历史引导对照。可用 [physics](examples/generation/physics.json) 启动新版流程。[时机试验](experiments/README.md)可以单独复现。

## 配对和消融

每次运行可用 `--config` 选择[实验设置](examples/generation/)，也可传 `TextToVideo(config={"recent_blocks": 2, "history_tools": []})`。所有设置都写入证据包并在验收时复核。参见[配对、超参数、网络恢复与逐帧审片](docs/ablations.md)。

```bash
python -m videoedit.compare_generation "$RUN" "$RUN/raw"
python -m videoedit.compare_generation "$RUN" "$RUN/raw" "$RUN/pair"
```

第一条生成同扩散文本、同种子的原始对照。第二条校验并导出左原始、右 Agent 的同步视频，发生回退时附上草稿和重做结果的慢放。请保留完整运行目录以便核验。

## 研究与消融

**选择性遗忘与运动保持**　[多场景配对实验](docs/router.md)比较固定短历史、完整历史、局部 V 过滤、双路预测及历史色偏修正。包含[独立 Agent 工作说明](videoedit/prompts/history_router.md)、[参数和结果](examples/router/)及自动检查。

**历史选择与早期材质记忆**　[规则、实验对照与复现方法](docs/retention.md)。支持仅改变可读历史、按主体区域过滤 KV、将早期毛束映射到当前预测，以及根据主体面积恢复近期历史。附[方案、逐块记录和统计](examples/fur/)。

**毛色和纹理实验**　[海滩奔跑的逐块测量、同频率对照和复现方法](docs/material.md)。新增主体分割、Lab 局部纠色、受限多尺度细节增强和上一块成片反馈。[可重放方案与测量结果](examples/material/)。

**在线主动纠错**　固定种子和提示词，在采样器中暂停。独立 Agent 只看已提交历史及当前干净预测，按证据编写时空形变或色调程序。余下去噪生成唯一结果，下一次决策可以检查前一轮目标与实际输出的差距。见[系统设计](docs/method.md)、[运行方式](docs/active.md)和[开发实验](docs/active-results.md)。

## 离线候选搜索

让独立的视觉 Agent 检查长视频，定位时间轴上的风险，提出可重放的修改，再由不知道分支身份的评审比较完整成片。

- **规划**　把首尾、跨块接缝、人物或物体身份、接触点、相机和场景运动一起交给规划器。证据不足时可申请连续帧、局部原尺寸裁图、去噪中间预测，再决定是否保留原片。
- **生成**　保留可信前缀。从指定块回退，测试分段文本条件、换种子、由 Agent 编写的时变像素程序或其组合。每个候选都要跑到相同结尾。
- **验收**　乱序匿名展示原片和候选。每位评审单独看目标、图片和帧位置。五维均达 4/5、无严重错误且所有评审同意，才将结果标为 accepted。否则继续尝试或保留 provisional，绝不覆盖输入。

这里的延迟提交是离线候选选择。规划器可以看见未提交的未来。它不具备投机解码的分布保持保证，实验也不能直接证明模型在错误可见前就能预警。

## 安装

Python 3.10+。装在虚拟环境里。纯打包、JSON 校验和 HTTP 客户端只需基础依赖。

```bash
python -m pip install -e ".[media,pixels]"
python -m unittest discover -s tests -v
```

| 可用入口 | 适用情况 |
| --- | --- |
| [独立 Agent 技能](skills/videoedit/SKILL.md) | 运行拖入式任务包，适用于具备看图和文件工具的智能体 |
| [系统提示词](videoedit/prompts/) | 规划与盲评分开，具体协议由程序按模型能力拼接 |
| [模型适配](docs/adapters.md) | Self Forcing、成片 RGB、自己的生成后端 |
| [本地 VLM 服务](docs/qwen.md) | Qwen3-VL-30B-A3B-Instruct 或兼容的 Chat Completions 服务 |
| [实验记录](docs/experiments.md) | 对照、可重放计划、盲审结果及局限 |

## 先用现有视频走一遍

```bash
python -m videoedit ingest input.mp4 work/base --span 12 --goal "One dog turns visibly and runs back without sliding."
python -m videoedit audit work/base
python -m videoedit pack work/plan work/base --per 4 --rows 8
```

`audit` 逐帧统计下采样灰度差、长时间近静止和变化最大的接缝附近帧，方便定位复查。它无法判断真实运动方向。输入应为恒定帧率，导出不含音频。导入成片的 RGB 后端只能改已有像素，无法改变未来生成状态。

把 **work/plan 目录本身** 交给一个全新上下文，并让它按技能写 `work/plan.json`。只给该目录的读权限，另给单个回复路径的写权限。也可以使用无会话 HTTP 请求。环境变量只传变量名。

```bash
python -m videoedit agent work/plan work/plan.json --url http://127.0.0.1:8765/v1 --model Qwen3-VL-30B-A3B-Instruct --env VIDEOEDIT_KEY
python -m videoedit validate work/plan work/plan.json
```

如果回复为 `inspect`，按它的 focus 和 crop 再打一次包，换新上下文。下面的块号和裁框仅用于演示。若为 `keep`，直接让独立评审检查原片。若为 `repair`，对每个候选执行一次 render，分支名取自回复中的 id。

```bash
python -m videoedit pack work/detail work/base --focus 3 4 5 --crop 0.02 0.07 0.39 0.65 --denoise
python -m videoedit.render work/base/task.json work/fork --adapter videoedit.adapters.rgb --parent work/base --plan work/plan.json --branch BRANCH_ID
python -m videoedit pack work/review work/base work/fork --role review --per 4 --rows 8
```

另开上下文只给 `work/review/`。映射文件 `work/review.private.json` 留在控制端。它绑定当前机器的绝对路径。验证和裁决应使用同一次打包的回复，保留任务包以供复查。

```bash
python -m videoedit validate work/review work/judge.json
python -m videoedit decide work/review work/judge.json
python -m videoedit export work/compare.mp4 work/base work/fork
```

## 专门做消融时

默认允许规划器保留原片。需要度量某一步的实际干预效果时，可以另外建立强制实验包。六字段模式要求规划器输出 diagnosis、state、start、last、prompt 和 program。控制器将其展开为一个保留原种子的连续区间，保存模型原始字段与标准化计划。这样的请求不能用于统计自主检出率。通过 agent 命令自动转换，手动接收六字段回复时可运行 `python -m videoedit validate work/trial work/raw.json --normalized work/expanded.json`，再将 expanded.json 交给渲染器。

```bash
python -m videoedit pack work/trial work/turn0 --focus 31 34 36 --require-step 3 --compact-trial
python -m videoedit pack work/ab work/turn0 work/turn12 --role review --per 2 --paired --focus 34 36
```

两路比较的 paired 模式将同一时刻的两张图并排放在同一图板。评审必须分别说明两版的证据。即使评分全满，若不同候选的依据只更换了候选字母、完全相同，或引用了不存在的帧号，decide 也会将结果退回 provisional。更多注意事项见 [Qwen 实验](docs/qwen.md)。

## 自动闭环

在能运行生成模型的机器上配置 [loop.json](examples/loop.json)。可分别指定规划器、多个评审和最大轮数。为不同模型选用不同服务，把 API 密钥放进环境变量。使用远程服务意味着任务文字和抽取的图板会发送给该服务。

```bash
python -m videoedit loop work/search work/base examples/loop.json
```

每轮输出计划、可选的证据请求、独立候选目录、随机打乱的评审包、逐人评分和 decision.json。只有上轮的候选状态和问题摘要进入新的规划请求。盲评不会获得历史结论。多次调用同一模型可以隔离上下文，不能当成多个独立模型的证据。达到轮数上限仍未通过时，path 只是暂时首选。正式发布前请检查原速成片。

非 OpenAI 协议可以指定可信本地包装器，传入 `--command python your_wrapper.py` 或在 JSON 配置中写 `{"command":["python","your_wrapper.py"]}`。包装器最后一个参数为任务包目录，标准输入是系统提示，标准输出必须只含 JSON。为每次调用创建新的对话，加载 packet.json 中的 input 和按顺序列出的图片。命令来自本地配置，模型不能给自己指定可执行文件。

可选的 `confirmation` 在初选通过后单独重审首选视频。建议选择动作发生的块和远期结果，覆盖最后一次干预之外的关键时间段。若复核失败，自动取消接受并带着新证据进入下一轮。下面这段设置适合 40 块的金毛折返任务，加入配置文件的顶层即可。

```json
{
  "confirmation": {
    "layout": {"focus": [23, 25, 27, 33, 37]},
    "reviewer": {"url": "http://127.0.0.1:8765/v1", "env": "VIDEOEDIT_KEY", "model": "Qwen3-VL-30B-A3B-Instruct"}
  }
}
```

生成和评审也能在两台机器上分别执行。计算节点只需要执行 render 与 pack，具备视觉理解的独立 Agent 只需要任务包。这样可以在不共享生成权重、缓存、历史对话或 API 密钥的情况下迭代。
