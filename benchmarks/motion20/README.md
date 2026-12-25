# Motion20 与补充实验

[研究首页](../../README.md) · [受控续写新任务](../director/README.md) · [独立评审标准](../../skills/video-verifier/SKILL.md)

## 从结论追溯到单条样本

| 要核对的内容 | 报告与证据 |
| --- | --- |
| 96 条提交的通过、退化与用量 | [四组结果](method_results.md) · [逐样本配对](results/methods/full/paired.csv) · [分组统计](results/methods/full/outcomes.csv) · [首评及复核](results/methods/full/reviews.csv) |
| Agent 实际保留了哪些操作 | [决策分析](../../docs/agent-decisions.md) · [逐块时间线](results/methods/full/timeline.csv) · [生成开销](results/methods/full/generation.csv) · [评审开销](results/methods/full/verification.csv) |
| M03、M08、M13 是否由在线调整获益 | [可执行模型的证据](../../docs/agent-decisions.md) · [补充评审](results/methods/motion-transfer.json) · [运动程序调用](results/methods/motion-timeline.csv) |
| 更早的纠偏实验 | [自由编程](free_study.md) · [未来反馈](feedback_study.md) · [材质与步态](method_study.md) · [连续性](continuity.md) |
| 镜头与背景几何漂移 | [视角](viewpoint.md) · [背景重构](scenery.md) · [跨块规划](rolling.md) · [风险预警](foresight.md) · [回退](guarded.md) |

四组对照的 A 是可以写程序的自由 Agent。原始 Motion20 配对的对照是关闭 Agent 的原生渲染。两组结论的参照不同。奔马补充实验使用已有的三个种子，同一视频的两次评审只算一个样本。

## 原始 Motion20 协议与历史评分

以下命令和自动评分仅供复现早期结果。后续研究使用独立 Agent 盲评。

[跨块跟踪与回退实验](tracking.md)包含旧记录复核、同噪声短片时机对照、历史选择和局部毛色干预消融。诊断片和拒交片段不参加成片配对分数。

[实验结果](report.md) · [VBench 和 VBench-Long 复核](official.md) · [逐对数据](results/pairs.csv) · [官方六维评分](results/vbench_summary.csv)

用固定的 [20 个样本](cases.json) 测试自然语言驱动的完整生成流程。每条提示词有四个种子 20271–20274，五种镜头包括左行金毛、后方追拍赛车、右行马、右行蓝色轿车和右行边牧。部分场景沿用开发时的提示词，主要检验新种子。样本少，属于内部回归测试，不能引用为 VBench 分数。

## 测试前确定的约定

- 使用 [physics](../../examples/generation/physics.json) 和 Self Forcing。每条 32 块，首块 9 帧，其余各 12 帧，共 381 帧，16 fps，832 × 480。保持模型、采样参数、文本、种子及长度一致。Agent 可改 S2/S3 干净预测、选择历史读法、提交前返修一次。禁止从多条完成轨迹中挑选。不启用 layers。
- 每个样本创建独立的 Agent 上下文，只提供统一的[宿主工作流](../../skills/video-generate/SKILL.md)和该条自然语言输入。宿主锁定配置、长度与种子。Agent 看不到配对对照及其他样本。保存计划、每块预览与决定、验收、返修和视频凭据。原始对照通过相同后端从头生成，关闭控制器。核对任务、时间线、前缀 JPEG、长度与视频摘要。首块就干预时公共前缀为零帧。
- 保留全部样本和失败记录。基础设施中断优先按原始决定校验恢复，披露重启。分数用落盘的原始 JPEG 计算，发布视频供观看。不同 Agent 决策会带来额外方差。

## 读数

1. 主读数为 381 帧中 **检出且四边余量均至少 2%** 的比例。对每一帧使用同一类别实例掩码，阈值 0.5，至少 300 个像素。余量以对应画边长度归一化。缺检不给分，单列检出率与双方都检出时的贴边计数。按样本比较有效帧数的胜、平、负。报告前后 5 块和整段，按每对等权汇总。
2. 记录连续三帧均检出且贴边的首帧，以及连续三帧缺检的首帧。未观察到记为空。额外用“贴边或缺检连续三帧”计算保守的可用时长，从开头到首帧之前，最多 381 帧。未触发只表示截至片尾，三帧缺检也有可能是检测器失效。
3. 侧拍 16 对另测运动方向。在 416 像素宽画面内双向 LK 跟踪，每个有效帧对以主体位移减邻近背景位移，块内取中位数。沿提示词方向大于 0.5 像素/帧为同向，小于 −0.5 为反向，中间为弱运动。只比较双方均可跟踪的块并报告覆盖率。追拍赛车排除在这项之外。相对光流不能证明头向、脚底接触或轮胎无滑移。
4. 在第 4、8、12、16、20、24、28、32 块末帧抽查主体朝向。隐藏组别、样本、时序，打乱图像，完全重复的图像只读一次。标注左、右、后视、正面或无法判断。侧拍以提示词方向为准，赛车以清楚可辨的车尾或后斜视角为准。无法判断不给分。单个模型阅片，仅作诊断。另看同一采样点的朝向和相对运动是否同时通过。
5. 对双方均检出同一区域的帧，比较前 5 块和末 5 块的主体核心与下部。各窗口至少 20 个共同有效帧。分别取 Lab 各通道中位数，报告两窗口的欧氏距离，及细节强度的末段/早段比。比值接近 1 代表幅度接近，噪点或锐化也可能增加该值。块边界及块内灰度绝对帧差用于检查停滞与突跳。光照、尺度和姿态都可能改变这些量。没有将它们合成任意加权总分。

所有时间从 0 秒开始，帧编号从 1 开始。以配对结果和分场景结果为主。时间指标只覆盖 23.81 秒，不能据此推断更长视频的物理失效时间。本测试比较整个系统和未干预模型，无法识别单项工具的因果效应。

## 运行

在原生渲染环境设置项目的 Python 路径和检测权重目录。令 `$ROOT` 为输出目录、`$i` 为从 1 开始的样本序号、`$id` 为 m01 至 m20。每个样本的 Agent 用标准生成命令及 `--root "$ROOT/runs/$id" --blocks 32 --seed <对应种子> --config examples/generation/physics.json --mailbox` 完成。各自独立处理真实请求。随后使用

```sh
python benchmarks/motion20/run.py original "$ROOT" --index "$i"
python benchmarks/motion20/run.py agent "$ROOT" --index "$i"
python -m videoedit.compare_generation "$ROOT/runs/$id/"*/ "$ROOT/raw/$id" "$ROOT/pairs/$id"
```

`run.py` 也读取 Slurm 的 `SLURM_ARRAY_TASK_ID`。已存在的原始对照必须具有完整回执且任务严格一致，否则中止。

## 主动拒绝放行与复核

首次遇到 B6 拒绝放行后，补充了以下记账规则。记录每次主动拒绝，拒绝后不再尝试同一请求。拒绝时用以下命令代替 Agent 跑分与完整对照导出，生成截至被拒块末尾的对照草稿及完整原始片。草稿禁止计入完成数。

```sh
python benchmarks/motion20/declined.py "$ROOT/runs/$id/"*/ "$ROOT/raw/$id" "$ROOT/pairs/$id"
```

同时报告全请求的交付率、按完整交付计算的有效构图帧数（未交付为 0）及仅已交付对的质量。未生成的帧没有可测物理属性。仅成功样本上的比较存在选择偏差。区分系统主动终止和基础设施异常。

另补充主体面积诊断，以检查缩小主体可能对构图得分产生的影响。在整段和末 60 帧分别取双方都检出时的掩码面积占比中位数，至少需要 20 个共同帧。该项在跑分中途添加，不作为预设主指标。

## 汇总和离线浏览

按下述步骤导出盲审图、方向记录、逐样本成绩、干预记录，以及可在本地打开的 `index.html` 和逐帧查看的 `review.html`。同一随机排列用 JPEG 文件摘要去重。方向文件按图中编号依次填 L 左、R 右、B 后视、F 正面、U 不清楚，可用空格或换行隔开。标注前不读分组映射。诊断性标注来自单个模型，未做多人一致性验证。

```sh
cd benchmarks/motion20
python orientation.py "$ROOT" panels
mkdir -p output
python orientation.py "$ROOT" output/orientation.csv --codes labels.txt
python score.py "$ROOT" output --labels output/orientation.csv
python report.py "$ROOT" gallery --results output
```

运行前请把仓库根目录加入 Python 路径。可使用 `python -m unittest discover -s tests` 在仓库根目录执行测试。
