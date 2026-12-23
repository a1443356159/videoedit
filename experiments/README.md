# 干预时机对照

下列脚本仅用于分析干预的作用。它们执行预先指定的操作，不能作为独立 Agent 生成的证据。在线生成使用 [generate](../docs/generator.md) 入口。同一场景的模型、扩散文本、时长和种子固定，不从多条结果中选优。

使用[原生模型环境](../docs/adapters.md)，在包含权重与 Self-Forcing 的目录运行。将仓库所在目录加入 PYTHONPATH。设置 DOG 和 CAR 为原生渲染任务 JSON。可使用本仓库的 [dog.json](../examples/motion/dog.json) 和 [car.json](../examples/motion/car.json)，或者之前对应的 S4、S5 的 render/task.json。输出目录必须是新目录。脚本使用已安装的图像、媒体、torch 和检测依赖。

## 同一像素程序改变时机

```bash
export PYTHONPATH="$PWD/videoedit:$PYTHONPATH"
EXP=videoedit/experiments
DOG=videoedit/examples/motion/dog.json
CAR=videoedit/examples/motion/car.json

for seed in 91403 91404 91405
do
  python "$EXP/pulse.py" "$DOG" "$seed" "pulse/$seed"
done
python "$EXP/window_report.py" pulse pulse output 91403 91404 91405
python "$EXP/margin.py" pulse output/warning.csv

for seed in 91403 91404 91405
do
  python "$EXP/pulse.py" "$DOG" "$seed" "pulse/$seed" --follow-warning
done
```

采样 18 块共 213 帧。原始组无修改。另 5 组从原始前缀恢复 VAE 与注意力历史，每次仅在 B4、B6、B8、B10、B12 中的一个块执行旧版 [S4](../examples/live/s4.json) 在 B6 写出的程序，S2 向左平移取景，边界衰减。核验修改当块的所有 S2 预览 JPEG 均匹配。随后按原噪声流正常生成，保留程序引起的后续差异。每颗种子生成六路完整同步视频。

贴边指单一可检测主体掩码到任何画边的最小相对距离小于 2%。事件时间取首次连续 3 帧满足条件的首帧。掩码缺失会打断连续计数，不能解释为成功。没有观察到事件时以观察区间结束作右删失，不能把末尾当事件发生。first_three_near、initial_frame 均从 1 编号。既比较首次事件，也比较每对轨迹同时检出的帧内事件次数，后者包含恢复效果。

补充的 6% 规则使用**已经生成**的每块图像。单主体帧不少于 6 时，第三小的余量不超过 6% 就在下一块申请一次干预。4%、8% 只用于检查预警灵敏度。该规则是探索性分析，没有在新样本上校准。补跑的原始数据只取到触发时的已生成前缀，修改后仍运行至 B18。若触发块已有结果就直接使用原结果。观察到自然组事件后再提出的阈值不能解释为独立验证。

## 整体历史引导

```bash
for seed in 82117 82118 82119
do
  python "$EXP/scene_window.py" "$CAR" "$seed" "history/$seed"
done
python "$EXP/window_report.py" history history output 82117 82118 82119
```

生成 22 块共 261 帧。比较原始、B9–12 与 B13–16 调用 scene，强度 0.82。调用四次，分别占 3 秒，未使用像素程序和其他动态工具。每个组都使用相同的绝对块噪声编号。按照原始 latent 恢复前缀，并逐帧核验前缀图像。记录各步预测的差量。B17–22 两组均已停止引导，仍使用各自的提交历史。该对照可观察影响是否持续，不能把较早开始与较长的干预后观察时间完全分离。

## 同一程序的路肩试验

```bash
python "$EXP/layers.py" "$S6/render" layers
```

需要已保存的 S6 原生前缀 latent 和决策，代码仓库只保留运行记录。三路统一到 B8，包括该块之前 Agent 已做的动作。之后分别无修改、按 S6 在 B9 与 B10 的位移参数使用 field、相同位移参数使用 layers。都在 S2 写回，保留两步去噪，不调用特殊历史，B11–14 正常生成。B10 不使用原始 S6 在 B9 验收后选择的 scene，所以该分支不能代替在线 S6。核验三组 B9 修改前的全部预测预览，以及 field 组 B9 最终帧与 S6 完全相同。半速视频包含 B8 作为衔接。该试验在发现 S6 路肩失效后设计，不能用于估计新工具在其他情况下的收益。

## 观察镜头方位

```bash
python "$EXP/view_labels.py" shuffled --arm original history/82117/raw \
  --arm early history/82117/b9 --arm late history/82117/b13
# Fill shuffled/labels.txt after reviewing the numbered sheets.
python "$EXP/view_labels.py" shuffled
```

每块取最后一帧。原始 JPEG 相同只展示一次，打乱顺序并隐藏方法和块号。红色范围只用于裁出更大的展示图。R 表示明确看见车尾，含后侧，F 表示明确看见车头，含前侧，S 为侧身且前后端面均不明显，U 为不能判断。按图中编号在 labels.txt 写入标签，空白字符可分隔。完成后通过查表恢复时间线。对多种子对照，在同一命令中为各轨迹分别传 --arm。只评价取样时刻。真实逆行、短时滑步、错误的尘土轨迹或接触仍需单独逐帧检查。
