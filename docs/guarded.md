# 按原文验收与同噪声回退

开启 `--track` 后使用[分支会话与风险记录协议](tracking.md)。下文无会话参数的邮箱回复示例适用于未开启跟踪的旧流程。

这是一条可选的实验路径。[本轮实测](../benchmarks/motion20/guarded.md)未通过升级条件。原有默认生成入口和以往消融配置保持可用。

## 在失守前预测运动

在下方命令中加入 `--forecast 4`，也可使用支持场景引导和局部几何程序的 `examples/generation/cabin.json`。预测长度可取 1 到 8 个生成块，默认 0 关闭。该参数控制预报范围。`--hold` 限制未解决的异常可以延迟多少块，`--retries` 限制可重写几次。回退深度始终可覆盖已见的整个历史。

每次继续时，Agent 根据目前的成片和历史推测，假如从下一块开始保留完整模型上下文并停止修改，预测期内至少一次出现镜头偏离、运动冲突、主体裁切的概率各是多少。它同时记录当前已经出问题的项目、主要危险、预计发生块、计划首次操作块、预计最晚能预防的块、触发回退的可见条件及备选重启块。无依据的时机可以填空值。临近视频末尾自动缩短预测期。

宿主在下一次预测和复核时传入仍有效的预报。在支持诊断的适配器上，历史条目还保留前景与背景速度、近地运动、边缘余量、匹配对数、实际程序和历史选择。数据不全时保留缺失项。Agent 仍须看帧，结合原提示词判断弯道、视差、步态和真实接触。计划到期时可以根据新画面改判。继续或结束必须解释干预、等待或改判的理由，回退或拒交记录在原有的复核证据中。任何已确认的硬约束失败都不能用低预测风险放行。

前缀按原分支重放。重启块及后续的新预测标记为 `post_rollback`，废弃的未来不进入新分支的待核查表。验证程序会按时间顺序重建预报和已执行动作。修改后没有发生错误，并不能据此认定预警为误报。要测提前量和时机效应，需保留相同前缀的未干预对照，见[实验说明](../benchmarks/motion20/foresight.md)。

## 生成一条视频

先按[生成器说明](generator.md)准备渲染器和一种视觉 Agent。调用者只提供原始文本，宿主管理模型、预算和随机种子。下面的示例让独立 Agent 通过邮箱驱动生成，使用已有命令或 HTTP 服务时去掉 `--mailbox`。

```bash
videoedit generate --guarded --mailbox --config examples/generation/guarded.json \
  --hold 3 --retries 2 --blocks 32 --seed 20272 --root runs "$PROMPT"
videoedit verify-generation "$RUN" --lineage
```

也可调用 `python -m videoedit.guard`。每个请求只提交一次回答，使用 `videoedit reply "$PACKET" < answer.json`。宿主需要跟随最新的 `DIRECTOR` 请求，回退后运行目录会改变。收到异常时检查对应分支的 `failed.json`、最后一次回复和渲染日志。拒交没有成片。调用方不能把过程帧当作成片。

```python
from videoedit.guard import generate
from videoedit.generate import agent_from_env

def render_video(prompt):
    return generate(prompt, agent_from_env, root="runs", seed=20272,
                    blocks=32, config="examples/generation/guarded.json",
                    hold=3, retries=2)
```

模型无关的部分是请求、按项验收、历史回放和版本比较。自定义渲染器经 `renderer=` 注入，需要能按同一任务和随机流重建历史。使用外部视觉服务时让工厂返回独立会话。邮箱模式的生成 Agent 会记得同一任务的诊断过程，宿主不会自动清空它的聊天记录。严格隔离对话时，宿主应为新分支建立新会话，传入当前请求中的修复摘要。当前去噪写回、分割、材质及场景工具在 Self Forcing 上实测，其他渲染器需自行实现并通过配置声明可用能力。

## 决策与回退

- 系统将原文和计划同时交给生成 Agent。逐项检查镜头、身份、动作、物理、场景、材质与画面异常。按[额外系统提示](../videoedit/prompts/guard.md)在原有 review JSON 加入 `checks`。每个键都要出现，每项为 `pass`、`watch`、`unknown` 或 `fail`。核心违约和严重瑕疵必须纠正。程度词的短暂变化可观察，持续偏离必须处理。
- `hold` 控制未决问题的观察期限。若 B5 开始观察且 hold 为 3，B5–B7 可以暂时前进，最迟 B8 须明确处理。每项单独计时，换到新项不会重置旧项。使用 `resolved` 对每一个刚解除的项目给出覆盖整个未决区间的证据。最后一块不能仍有未决项。确认失败不能通过等待后续好帧来抵消。
- `revise` 在当前块用新程序返修。`rollback` 需要 `restart=k`、`history=full`、`assessment` 和 `state.next` 中的纠正方案。k 可以取 1 至当前块。修复包含目标帧的整个生成块。Self Forcing 在 16 fps 下第一块含 9 帧，之后每块 12 帧。帧号从 1 开始，映射为 `1 + (frame + 2) // 12`。
- `retries` 控制回退次数，与距离无关。回到 B1 仍保留原文、计划、种子和噪声流。重放前缀时检查输入、图像、决策以及原生后端的 latent 数值。改变历史选择或像素程序后重新生成后缀。对完全相同决策重试仍想继续的分支，宿主会在到达上次失败块时拒绝。不同程序也可能有相同效果，仍须看实际画面。
- `rollback.json` 标记已经废弃的分支，`restored.json` 记录新分支恢复了哪些块。保留所有同级运行目录，供 `--lineage` 追溯。前缀复算只向模型写入重放产生的历史。回退信息明确标成事后诊断，不能拿来统计第一次在线预警。完整无改动回放使用 `python -m videoedit.replay "$RUN" check/`，要求版本、提示词文件、依赖、权重及确定性环境与原运行一致。不支持完全重放的后端需提供其他恢复接口。

## 可消融的操作

| 设置 | 变化 | 主要风险 |
| --- | --- | --- |
| `hold=0` | 任何未决项都须立即处理 | 过早拒交 |
| `retries=0` | 禁止跨块回退，仍允许配置内返修 | 错过早期介入时点 |
| `pixel_tools`、`edit_steps`、`pixel_gain` | 指定可用程序、干净预测时刻及写回增益 | 大位移会影响接地和形状 |
| `history_tools`、`scene_gain` | 可关闭辅助历史或调节场景引导 | 宽视角和物体朝向可能相互干扰 |
| `recent_blocks` | 保留首块和最近若干块，原生默认 5 | 本轮保持长上下文 |
| `guarded.json` 中的 `pose` | 用较早车身作空间参考，当前预测保留最低接触区域 | 参考车轮和当前轮胎错位 |
| `cabin.json` 中的 `cabin` | 使用参考末帧，按轮廓匹配度衰减，只借上部结构，位移时带动当前影子 | 视角保护变弱 |

车身引导语法为 `pose:car:参考块,增益,dx,dy` 或 `cabin:car:参考块,增益,dx,dy`。参考块必须在当前块之前。增益在 (0,1] 内，偏移按 416 像素宽的预览计，各轴限于 ±24。对已转成另一机位、检测很差或没有可靠参考的画面应另选方案。两个工具都不能保证车辆沿正确车道移动。

## 评测独立于生成

生成 Agent 只看该任务的证据。盲审只看原文和匿名图像。同一份视频用 SHA-256 对齐两套测评，原始视频和候选版均要有完整成片才可加入成对分数。旧版、候选版与原始版分别保留。

```bash
cd benchmarks/motion20
python blind_review.py /path/to/videos packets --seed 7081
python feedback.py packets.private.json results/new judge-a.json judge-b.json \
  --scores results/new --actions results/new/actions.csv \
  --baseline results/blind_reviews.json
```

匿名任务的输入文件名为 `m01-original.mp4`、`m01-agent.mp4` 等。当前拒交输入约定为原有双栏带 38 像素标题的 `m02-declined.mp4`，只裁取右栏。缺少拒交视频时保留缺失状态，不能用空片或原版冒充候选。传给视觉复核者的文件不含 `private.json`。

每份复核 JSON 按 `v01` 等匿名编号索引，值包含 `events`、`uncertain`、`note` 和 `sheets`。确认事件用 `[axis,first,last,evidence]`，帧号从 1 开始，含两端。每张连续帧表最多 48 帧，`sheets` 记录审阅过的起始帧。可用 `--supplements` 补看未覆盖的帧表，不能重叠。分段审阅可能在边界将同一事件记录两次。按样本和首个事件汇总，不能把事件条数当成独立样本。

旧版对原始版及候选版对旧版分别报告每个维度、均值、中位数、胜平负、最差值和去掉三个最大增益后的均值。两套同名指标不相加。已确认核心违约、严重瑕疵或丢失原有交付会挡住升级。缺失任务、未决问题或评分不完整也不能自动通过。即使全部必要条件满足，仍需结合逐样本证据决定是否升级。
