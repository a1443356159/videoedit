# 模型适配与运行约定

自由编程使用下方的导演会话。结构化文生视频见[在线 Agent 入口与渲染协议](generator.md)。离线回放使用 `videoedit.render`。

## 导演会话与渲染器边界

由宿主在推理环境中初始化一个会话。[工作进程](../videoedit/free/worker.py)将它作为 `video` 交给外部 Agent 编写的程序。Agent 自行决定是否建立世界模型、怎样测量实际运动、何时分支和提交。

```python
from videoedit.director import Session
from videoedit.adapters.wan import Wan

task = {"prompt": "A tracking shot of a boat approaching a bridge.",
        "seed": 42, "blocks": 32, "fps": 16, "limit": 96}
video = Session("work/boat", task, Wan(task["prompt"]))
video.render("opening", 2)
frames = video.rgb("opening", 2)
```

这是两块渲染示例。完整交互见[工作区](free.md)与[分支接口](../videoedit/free/api.md)。`Session` 管理剩余预算、父分支、提交与导出。新的渲染器按自身能力提供以下接口。

| 接口 | 约定 |
| --- | --- |
| `steps` | 可观测的去噪步序列。省略 `render(steps=...)` 时使用该序列，传空序列会关闭回调 |
| `restore(parents, seed)` | 按所选前缀恢复解码状态和历史。绝对块号与步号相同时使用相同噪声 |
| `block(path, b, hook, steps)` | 生成一块，按允许步骤调用回调，保存 `rgb.npy` 和可重载的模型状态。RGB 为 uint8 THWC，块号从 1 开始 |
| `load(path)` | 读取原生状态。当前 `Session.latent` 按单样本、带批次轴的张量转换，其他表示需在适配器中转换 |
| `history_ids(b)` 和 `plan(b, ids, request, parents)` | 按需提供历史控制。前者声明默认可读前缀，后者实施当块请求。缺省历史沿用首块和最近五块的约定 |

参考实现为 [Wan](../videoedit/adapters/wan.py) 与[历史读取和 KV 操作](../videoedit/adapters/wan_history.py)。仅此后端做过实机验证。迁移时还要调整帧率、块长、latent 布局、RGB 写回和展示给 Agent 的工具说明。不要把该后端的四次去噪或六块历史当作通用条件。

## Self Forcing

参考适配器基于 [Self-Forcing](https://github.com/guandeh17/Self-Forcing) 的 `33593df3`、Wan2.1 T2V 1.3B 和 DMD EMA 权重。遵循上游安装说明、下载方式和各自的使用许可。仓库不附带上游权重。实测环境为 Linux、Python 3.10、PyTorch 2.7.1、CUDA 12.6 和 A100。安装上游依赖后在同一环境安装本仓库。生成模型与 Qwen 服务可以分环境运行。

工作目录包含下列路径。

```text
Self-Forcing/
wan_models/Wan2.1-T2V-1.3B/
checkpoints/self_forcing_dmd.pt
videoedit/                 # 本仓库
```

```bash
python -m pip install -e "videoedit[media,pixels]"
python -m videoedit.render videoedit/examples/turn.json work/turn0
python -m videoedit pack work/turn-plan work/turn0 --per 4 --rows 8
python -m videoedit.render videoedit/examples/turn.json work/turn12 \
  --parent work/turn0 --plan videoedit/examples/rounds/turn1.json --branch bank_push
python -m videoedit.render videoedit/examples/turn.json work/turn31 \
  --parent work/turn12 --plan videoedit/examples/rounds/turn3.json --branch lead_room
python -m videoedit pack work/turn-review work/turn0 work/turn12 work/turn31 \
  --role review --focus 25 28 31 34 --per 3 --rows 8
python -m videoedit export work/turn.mp4 work/turn12
```

在 Linux 上前缀通过符号链接复用。请保留父目录且不要就地改帧。Windows 上复制前缀。只有写完 receipt.json 的目录才能进入下一轮。

### 生成语义

每个块内 3 个 latent 帧一起采样。首块解码出 9 帧，后续块每块 12 帧。40 块共 477 帧，16 fps。新块生成前，用首块和最近 5 块的干净 latent 重建历史 KV，短片使用全部已有块。这个上下文上限属于当前适配器。记录中的远程状态由 Agent 查看全片和已知约束来保持。VAE 先按时间顺序解码前缀，恢复缓存。历史预填充使用基础文本，局部文本条件用于当前块的采样。文本切换时清空 cross-attention 缓存。

四步采样的时间值约为 1000、937.5、833.3、625。可编辑第 1 至 3 步的干净预测，默认记录第 2、3 步。第 3 步改完还剩一次扩散。临时解码前保留解码器的因果状态，处理完恢复。用同一段历史对齐编辑前后的 RGB 窗口，将两次编码结果之差加回当前预测。第 4 步完成后才进入下一块的历史。events.json 记录实际像素改变量与 latent 差值。仅有非零差值不能证明物理逻辑改善。

每块按绝对时间生成噪声。嵌套分支默认继承父版本逐块的种子和提示词。新分支的 seed 覆盖整个后缀，directives 只覆盖指定范围，起点及之后的旧像素干预需要显式重提。相同种子无法保证不同硬件、算子或数值精度下逐像素一致。

## 编辑程序

Agent 编写的是带限制的数值程序，解释器只识别白名单中的表达式。没有导入、文件操作、动态函数调用或任意 Python 执行。计划示例见 [rounds](../examples/rounds)。以下编辑只在水平方向对当前块的预测做缓入位移。

```json
{"block":29,"step":3,"program":"x + 0.018*ramp(t/2)*ramp(x/0.18)*ramp((1-x)/0.055), y, 1, 0"}
```

四项分别是来源横坐标、来源纵坐标、混合权重和源帧选择器。x 与 y 为全画面归一化坐标。t 在每个块内部从 0 到 1。输出位置读取来源像素，所以 x 加偏移会把物体向左移动。源 0 是当前预测，1 和 2 取前一块或前两块的对应相位，-1 取上块末帧。边缘使用反射采样。用 through 指定最后一块，every 表示重复间隔。每次重复都重新计算局部时间，跨块累计不要误写成同一位移。语法检查不能判定取景是否正确，执行时还会检查非有限值、幅度和零改动。

## 为离线回放接入另一个视频模型

`python -m videoedit.render task.json work/run --adapter your_module` 导入受信任的 Python 模块，调用 `render(task, branch, out, parent)`。后端由运行者选择。模型返回内容不能指定模块或命令。参考 [RGB 后端](../videoedit/adapters/rgb.py) 和 [扩散后端](../videoedit/adapters/self_forcing.py)。

1. task 至少提供 prompt、goal、fps、blocks、seed 和 capabilities。例如只支持重新生成和局部提示词的模型可用 `{"reseed":true,"directives":true,"steps":[]}`。若能改干净预测，列出 steps 和 total_steps，必要时声明 penultimate。后端需要真正执行所声明的能力。
2. branch 的 start、first、last、block 和 step 均从 1 开始。前缀已经由控制器提供。适配器从 start 起完整写出每个块，必要时用 parent 中的 checkpoint 恢复模型状态。重复编辑已展开。无状态模型应从第一个块开始，或自行实现前缀条件生成。
3. 每块目录形如 `b0001/frames/00001.jpg`，文件名以字典序排列，尺寸和帧率一致。可选 `step2/` 等目录提供可视预测。跨候选的逐块帧数必须相同。控制器写入 task、分支记录与 receipt。阶段失败时保留现场，使用新的输出路径重试。
4. 只能获得成片的模型使用 ingest。此时 step 1 直接作用于最终 RGB，之后没有去噪或模型续写。导入和导出都会经过有损编码，不宜将成片差异用作 latent 因果证据。
