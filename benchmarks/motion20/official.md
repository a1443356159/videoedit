# VBench 与 VBench-Long

使用[上游版本 fd18b3d](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490) 的 [VBench 自定义输入](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/README.md#new-evaluate-your-own-videos) 与 [VBench-Long 自定义输入](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_long/README.md)。两套都只报告自定义视频支持的六项。采用项目的五条动态提示词及种子，未使用官方完整提示集，无可与公开榜单比较的综合分。

## 输入与设置

- 对每条已放行视频，从逐块比较回执核对原始单片和 Agent 单片的 SHA-256。只读这两条 832 × 480、16 fps、381 帧的 MP4。拼接片、半速回退片和未放行草稿不参加评分。计入所有完整配对。每个样本只评估一次，按视频等权。
- VBench 使用 `custom_input` 对全片评分。VBench-Long 使用 `long_custom_input` 和 `dev_flag=True`，使用上游默认的 2 秒切片，不做语义场景切分。每条片共 12 段，每段 32 帧，最后一段按上游规则与前段重叠 3 帧。
- 在长片主体和背景一致性上，使用上游的[慢快融合设置](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_long/configs/slow_fast_params.yaml)。先评估片内，再把各段第一帧合成序列，采用 DINOv2 ViT-B/14 和 DreamSim ensemble 评估跨段主体和背景一致性。跨段分经各自映射表校准，片内和校准后跨段各占一半。输出保留三项中间量。
- [官方分组代码](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench2_beta_long/utils.py)以 `filtered_clips` 分割路径，再按文件名中第一个下划线前的部分识别原片。长片输入目录使用这个名字，片名形如 `m01-0.mp4`、`m01-1.mp4`。0 为原始，1 为 Agent。不删静态片段。脚本核对每条原片只产生一个汇总结果。
- 两套使用同一版图像质量预处理 `longer`。MUSIQ 逐片原始结果除以 100 归一化，其余按上游返回值。汇总表显示百分制分和变化的百分点。动态程度为达到 RAFT 运动门槛的视频或片段比例，方向正确性不在其判定条件中。平滑度与外观相似性也不能判断轮胎是否打滑。

## 复现

将上游源码放在 `$VB`，配置好其依赖、DINO 与 DINOv2 代码和本地模型缓存。仓库脚本直接调用官方评测类，逐维度使用独立进程，设置本地加载，限制离线节点等待 Torch Hub 网络查询的时间。没有替换指标模型或计算公式。建议采用单卡、全片统一编码，避免混用其他预处理版本。每批使用新目录，输入清单不变时可以跳过已有完整结果。

```sh
cd benchmarks/motion20
python evaluate_official.py "$VB" "$ROOT" "$WORK/batch1" m01 m03
python summarize_official.py output "$WORK/batch1"
```

实际复核时将所有批次目录列在最后一条指令中，增加 `--pairs results/pairs.csv` 以核对完整配对的集合。上游两套评测逐维度核对官方汇总值与该批逐视频平均值。对长片额外检查片段数与融合结果。输出 `vbench_standard.csv` 和 `vbench_long.csv` 包含每个样本、两臂和输入摘要。`vbench_summary.csv` 含原始与 Agent 的均值、配对增量均值及中位数、胜平负，绝对分差不超过 1e-7 视为持平。

本次在 A100 上使用 Python 3.10、Torch 2.7.1、torchvision 0.22.1、NumPy 1.26.4、PyAV 12.3、Decord 0.6、PyIQA 0.1.10、DreamSim 0.2.1 和 timm 0.9.16。Torch Hub 使用 [DINO](https://github.com/facebookresearch/dino/tree/7c446df5b9f45747937fb0d72314eb9f7b66930a) 和 [DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) 本地缓存。首批两项长程一致性最初因在线读取仓库超时，在缓存就绪后只重跑失败的评测，输入文件未变。批次为 M01、M03–09、M10–16、M17–19、M20。

## 运动平滑度的补充分析

在看到首批分数后补充，未用于选择视频。将逐块 `events.json` 中的实际预测改动压缩为 [edits.json](results/edits.json)，仅对 geometry 和 field 的 RGB 平均绝对改动按与两秒片段重叠的帧数加权。片段内未做这两种几何编辑的部分记为 0。该幅度反映像素变化，受图像纹理和主体大小影响，不能直接解释为位移像素数。可用下列命令复算。

```sh
python smoothness.py output/edits.json --root "$ROOT"
python smoothness.py output/edits.json --work "$WORK/batch1" "$WORK/batch2" --out output/smoothness.csv
```

第二条命令需要列出覆盖全部放行样本的批次目录。若使用随视频提供的证据包，可以直接读取已有的 edits.json，将批次位置改成 evidence/suites 下的目录。
