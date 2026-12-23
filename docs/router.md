# 选择性遗忘与运动保持

在相同噪声下，能否让模型少继承退化的材质，仍然看到原有的动作和构图？判断一个历史策略有无增益，要同时和固定短历史、未经干预的长历史对比。长历史本身就会影响物体大小和相机轨迹。

## 结果

**局部重读最受盲审偏好，历史去偏最能改善自动报警时间。还没有证据证明某一种方法在三个场景里都稳定占优。** 位置和时间索引可以保留，运动信息和材质信息仍有耦合。首轮只调整 V 的收益尤其有限。

| 方法 | B6–40 联合通过 | 构图通过 | 运动通过 | 末 96 帧联合通过 | 相对 short 更晚 / 持平 / 更早报警 |
|---|---:|---:|---:|---:|---:|
| 固定短历史 | 22.5% | 36.8% | 62.4% | 1.7% | — |
| 完整历史 | 37.7% | 75.6% | 72.5% | 21.1% | 3 / 2 / 4 |
| 局部 V 过滤 | 34.0% | 77.4% | 66.1% | 16.3% | 3 / 2 / 4 |
| 局部重读 | 41.6% | 70.1% | 70.7% | 25.2% | 3 / 2 / 4 |
| 历史去偏 | 43.8% | 67.8% | 70.2% | 35.3% | 6 / 2 / 1 |

[总体统计](../examples/router/summary.csv)与[逐对胜负](../examples/router/comparisons.csv)。9 组中，历史去偏相对 short 的首次报警块差中位数是 4 块，约 3 秒。未报警的样本按观察上限 B41 记，结果受截尾影响。相对 long 则为 4 组推迟、4 组持平、1 组提前，中位差为零。局部重读相对 short 的联合通过率有 7 组上升，1 组持平，1 组下降，相对 long 为 5 胜 4 负。局部重读在 7/9 组降低了相对 long 的末段外观漂移。历史去偏在 8 组可测的对照中有 7 组改善色度、4 组改善纹理。马 91403 的历史去偏末段没有可测主体，联合通过率计零。

| B6–40 联合通过 | 固定短 | 完整历史 | V 过滤 | 局部重读 | 历史去偏 |
|---|---:|---:|---:|---:|---:|
| 跑犬 | 25.0% | 59.8% | 56.4% | 70.3% | 77.7% |
| 奔马 | 23.7% | 34.5% | 31.6% | 38.1% | 33.2% |
| 赛车 | 18.7% | 18.7% | 14.0% | 16.4% | 20.5% |

**盲审与自动指标不同意的地方**　独立上下文按场景查看匿名列的 6 张时间采样和 B34–35 交界的 6 张动作抽帧。五路评审把局部重读排在第一的有 6/9 组，包含 3 条狗、2 条马和 1 条车。与 short 直接比较为 8/9 组排得更高。另一次四路狗评审也选中三条局部重读。两次评审看的是重复轨迹，不能合并计样本量。[评审记录与揭盲](../examples/router/blind.csv)中 dogmotion 是四路附加评审。盲审来自模型，缺少人类偏好和完整连续性标注。历史去偏的自动分数虽高，狗 91402 仍有过亮尾缘、四肢轮廓粘连。马 91402、91403 的五种方案都没有稳定保持全身，车 91401 最受偏好的反而是短历史。

**敏感性检查**　马头近景的检测框偶尔不触及边界，即使马身已经被裁切。保留原始判据，另要求主体框四边分别离开边缘至少对应画幅的 2%。[逐条复核](../examples/router/margin.csv)下，short、long、局部重读和历史去偏的联合通过率为 16.1%、32.8%、37.0%、38.4%。历史去偏相对 short 推迟报警的样本从 6 降至 5。用严格阈值也不能保证画面中四肢完整。

## 实验设计

[海滩跑犬](../examples/beach.json)、[草地奔马](../examples/prairie.json)、[林道赛车](../examples/rally.json)，各使用 91401、91402、91403 三个种子。Self Forcing DMD EMA，Wan 1.3B，832 × 480，16 fps。第一块 9 帧，随后每块 12 帧，共 40 块、477 帧，约 29.81 秒。所有分支共用对应短历史任务的前五块潜变量，按原顺序经过有状态 VAE 解码。B6 起每个方法每个种子只生成一个后续，不选种子、不重采样。噪声按原始块和步数编号。轨迹分开后，相同编号只保证同一随机噪声，不保证模型的输入状态相同。

主控负责定义可执行接口、比较方案与检验不变量。独立上下文的 Agent 设计并测试规则，主控检查实际效果，提出下一轮机制。Agent 编写或选定的程序在每个时间块在线运行，未逐块调用远端语言模型。首轮参数只看旧狗镜头。后两轮参考了部分新样本的失败，尤其是种子 91401 的狗和马。保留全部失败。这里的结果是开发实验，独立评审只降低视觉评估的标签偏差，不能把数据变成独立测试集。

## 五种读法

* **short**　从 B6 起只读首块和上一块。短历史的预填位置被压紧。
* **long**　首块加最近五块。未满时全读。五种方法都缓存首块，后续位置重新提交干净潜变量，重建自注意力缓存。以下三种方法的主路都保留 long 的块数和顺序。
* **value**　[策略和开发回放](../examples/router/value_notes.md)。只在 S2 完成后读写本次预填的历史 V，当前 S3、S4 使用修改结果。以掩码覆盖为依据，保留首块与上一块，在时间上三个位置都可靠的主体内部，按 2 × 2 空间格削弱异常历史的静态空间残差。设 v 是格内某一位置的值，m 是该位置三个时间片的时间均值，c 是全格有效位置的 m 均值。写入 v + g(c − m)。舍入前格内总和与同一位置的时间差不变。K、位置、轮廓外和不可靠格不改。高频 V 可能编码轮廓与动作，也可能不包含希望去掉的材质信息。
* **refresh**　全主体中位数会漏掉局部偏色，连续门槛也可能和步态周期冲突。第二个 Agent 写了[4 × 5 分区风险程序](../videoedit/zones.py)。按主体尺度归一化，比较 B1–3 的 Lab 色度分位数和亮度细带，扣除参考波动。前一块的风险映射到当前 S2 预览的三个分割掩码。辅路读取 B1、B2 和上一块。在 S2、S3 用同一个带噪输入对比两种条件预测，取差量的空间高频和 0.85 倍低频时间均值，按风险加权并在每个位置限制通道 RMS 至 0.60。最后 S4 由完整主路润色。保留主路低频的时间变化是投影目标。空间掩码、限幅及后续生成仍会影响运动。没有补涂成片或挑选候选。
* **clean**　[第三个 Agent 的参数与编码前实验](../examples/router/clean_notes.md)。对已提交块形成只用于未来读取的副本。局部风险使用相同的分区程序。参考早期主体的 YCrCb 分位数，估计平滑、限幅的色偏校正。原图与副本接在相同的前 9 帧之后，分别编码 21 帧，取末三个潜变量之差。用风险范围限制写入区域并截断每位置 RMS 至 0.35。未来预填时才把校正量加回对应块，原始输出与存档的潜变量保持原样。这是主动修复历史，不能单独用来证明删除材质已经足够。

对所有主体使用 Mask R-CNN ResNet50 FPN v2，置信度大于 0.65 的同类候选恰有一个才用。主体分区是近似对应，侧身四肢、转弯的车辆、局部遮挡和光照变化都会产生误判。当前实验没有独立标注哪个像素是错误材质。没有保住所有未来动作的数学保证。迁移到其他模型需要调整缓存布局、噪声调用、VAE 和时间对应。检测与统计模块独立于生成器。

## 如何解读结果

[逐条结果](../examples/router/pairs.csv)与[触发时间](../examples/router/traces.csv)保留每个配对。前三种干预的 action 单位分别为 V 的时空位置数、风险超过 0.05 的预测潜变量位置数、读取过修正副本的块数，不能横向相加。观察记录中的 risk 来自该块刚生成的帧，供未来决策。triggers 统计这条轨迹真正执行操作的块数。

* B2–5 定义评价基准。主观察区为 B6–40 共 420 帧，末段 B33–40 共 96 帧。先算单条轨迹，再让每个场景种子对等权。每帧、每块都有强相关性，不能把它们当成独立实验。
* 构图要求有效实例距离四边均超过 2 像素，面积比在 0.55–1.8 内，框中心的归一化偏移 ≤ 0.18。运动要求 416 × 240 相邻帧 DIS 光流的方向与基准一致，背景中位速度为片头的 0.33–3 倍。侧跟拍用主体相对背景的水平运动，后车追拍用车辆周围背景的径向分量。该规则只衡量是否延续片头，无法判断轮胎是否着地、车辆是否冲出路面或步态是否合理。两条奔马从共同前缀就朝左，已经违反文本要求。
* 独立外观评价将实例等比缩放至宽 192，剔除边缘后比较 Lab 亮度在两尺度的 Scharr 梯度强度第 55 百分位。取绝对对数比，以 0.65 和 0.35 加权得到 tex。color 是 Lab 的 a、b 四分位数相对片头的平均二维距离。material 等于 tex + color / 32。三者越小表示越接近开头，无法单独鉴别毛束、伪纹理或真实光照变化。末段外观中位数只使用可测帧，务必同时看 late_n。[局部检查](../examples/router/local.csv)另报主体高度 55%–93% 内的色度与亮度偏移、触边数和块间中心跳变量。
* 联合通过要求上述构图与运动通过、tex ≤ 0.45 且 color ≤ 15。缺测记未通过。首次报警为 B6 起连续两块通过帧不足一半的起始块，41 表示观察结束仍未报警。每块 0.75 秒，B6 在 3.5625 秒开始。该阈值是诊断设定，不能当作人工认定的物理崩坏时间。
* 相对于同种子 long，另对双方都能检测的后续帧报告中心位移、面积绝对对数差和方向不一致率。这是轨迹保持程度，保护错误轨迹不会令物理行为更正确。

## 运行

沿用[原适配器](material.md)环境，从含权重、Self-Forcing 目录和本仓库的目录运行。GPU 需要 torch、torchvision 与本地分割权重。另需 numpy、OpenCV 和 imageio-ffmpeg。输出每路同时保留 RGB、掩码、潜变量和决策，建议使用新目录。完整实验预留约 40 GB。

```bash
export PYTHONPATH="$PWD/videoedit:$PYTHONPATH"
E=videoedit/examples
for spec in beach:dog prairie:horse rally:car; do
  scene=${spec%:*}
  python -m videoedit.adapters.paired "$E/$scene.json" "${spec#*:}" runs \
    --policies "$E/router" --seeds 91401 91402 91403 --methods short long value refresh clean
  python -m videoedit.paired_audit runs/"$scene"/*/*
  for seed in 91401 91402 91403; do
    python -m videoedit.paired_media "runs/$scene/$seed" media --video
    python -m videoedit.paired_media "runs/$scene/$seed" paired --methods short clean --video
    python -m videoedit.paired_media "runs/$scene/$seed" review \
      --methods short long value refresh clean --sheets
  done
done
python -m videoedit.paired_report runs report --methods short long value refresh clean
python -m videoedit.paired_local runs report/local.csv
python -m videoedit.margin runs report/margin.csv
python -m videoedit.paired_summary report
```

先生成 short，再分开提交其余命令也可以。汇总会验证 477 帧、前缀 RGB 哈希和首次干预前的长历史对齐。盲审时只复制 review 下的 jpg 给独立 Agent。私有映射在评审回复冻结后揭示。每个种子的列序独立随机化。

## 补充实验

**延长到 60 块**　跑犬 91403 的 refresh 在 B33–40 有 92/96 帧通过，适合作为表现较好时继续生成的压力测试。三路都重放自己的前 40 块并逐像素比对旧输出，B41 开始继续采样。[逐块记录](../examples/router/stress.csv)显示，B41–60 的 240 帧中，short、long、refresh 联合通过率分别为 0%、12.5%、67.1%。对应构图通过率为 0%、96.7%、81.7%。在 B49 和 B60 的抽帧中，refresh 仍然朝右跑，颈部条纹化、后肢偏绿。这个结果不能代表随机抽取的长片。

**辅助历史消融**　另在全部三条跑犬上比较 refresh 与 early。只将辅助分支的上一块替换为 B3，辅助历史长度、风险计算和主路保持不变。该实验测试受损区域是否还需要最新动作的条件信息。以下命令在主实验结束后执行。将 report 复制到查看目录的 data 下，并将 media、paired 和可选的 extended、probe 放在该目录下，再运行 `python videoedit/examples/router/gallery.py 查看目录` 生成本地实验页面。

[三条结果](../examples/router/early.csv)及[触发记录](../examples/router/early_traces.csv)。把辅助历史完全冻结在早期，联合通过率由 70.3% 到 72.1%，其中第一条下降，另外两条提高。91402 的首次报警从 B12 推迟至 B24，另外两条在两个版本中均未触发。91403 的尾巴仍然发绿，末段联合通过率反而从 95.8% 降到 78.1%。样本量不足以偏向永久删除上一块。

```bash
python -m videoedit.adapters.paired "$E/beach.json" dog extra --replay runs --blocks 60 \
  --policies "$E/router" --methods short long refresh --seeds 91403
python -m videoedit.paired_audit extra/beach/91403/*
python -m videoedit.paired_media extra/beach/91403 extended --methods short long refresh --last 60 --video
python -m videoedit.adapters.paired "$E/beach.json" dog runs --policies "$E/router" --methods early
python -m videoedit.paired_audit runs/beach/*/early
for seed in 91401 91402 91403; do
  python -m videoedit.paired_media "runs/beach/$seed" probe --methods refresh early --video
done
python -m videoedit.paired_report runs probe_report --methods early --partial
```
