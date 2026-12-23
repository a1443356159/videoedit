# 金毛奔跑到片尾，腿为什么发绿，背毛为什么变成刻痕？

[实验任务](../examples/beach.json)使用 Self Forcing DMD EMA / Wan 1.3B，种子 91327，832 × 480，16 fps，40 块共 477 帧，29.81 秒。这个镜头参与了开发，所有比较都来自该镜头。以下记录一条轨迹上可以复查的现象。跨种子效果、物理合理性、最佳触发时点仍需独立实验。

## 时间轴结果

取腿部代理区内明显偏绿的像素占比，先逐帧测，再在每块内取中位数。把连续两块超过指定阈值的第一块记为首次持续越界。以下阈值为看过结果后选取的诊断值，不能替代人判断整片何时崩坏。

| 轨迹 | 干预块 | 超过 5% | 超过 10% | 超过 20% |
|---|---|---:|---:|---:|
| 原始生成 beach0 | 无 | B19 | B22 | B32 |
| 上轮 color2 | 15、21、28、35 | B19 | B26 | B33 |
| 新程序 sparse | 15、21、28、35 | B24 | B32 | 未出现 |
| 新程序 balance | 12–36 | 未出现 | 未出现 | 未出现 |
| 新程序 maintain | 12–40 | 未出现 | 未出现 | 未出现 |

B26 从 18.56 秒开始，B32 从 23.06 秒开始。沿用原时点只更换程序，10% 阈值延后了 6 块，即 4.50 秒。持续版截至 B40 仍未发生该事件，只能报告观察截止。B39 单独的偏绿占比不确定，前后两块即使计入最差缺失值也低于阈值。持续版同时改变起点与频率，二者对结果的独立贡献未知。

## 色泽与毛纹的数值性质

在输出经 VAE 解码成的 RGB8 上测量，早于 JPEG、MP4 编码。按 sRGB、D65 白点处理显示码值，未测场景辐射度。使用 [CIE 1976 L*a*b*](https://cie.co.at/eilv/157) 把明度和两条色度轴分开。蓝通道接近零、a* 偏负、b* 偏高可能同时发生。全图均值还会受到海浪、沙滩面积和反射影响。

- torchvision Mask R-CNN ResNet50 FPN v2 在每帧选择唯一置信度高于 0.65 的 dog，概率图阈值 0.5。统计不再依赖先选出暖色像素。低置信度或歧义时跳过。腿部取主体框相对高度 v ≥ 0.65 与前景的交集，可能包含尾巴、腹毛和部分反光。躯干取 0.32 < u < 0.71、0.20 < v < 0.57 且距边界超过 12 像素的内部区域。均为代理区域。
- 绿色占比使用 a* < −5 且 b* > 12。另测高色度黄绿像素，定义为 C* > 45、色相角在 80° 与 150° 之间。C* 为 a* 与 b* 的欧氏长度。两项有重叠。这些阈值针对当前金毛镜头，换主体和光照需重新定标。
- 即使在同一明度段，两处毛色也不同。B2–5 的 L* 20–40 内，躯干 a*/b* 中位数为 17.3/31.0，腿部为 6.5/18.2。L* 80–100 的腿部亮毛由早期的 3.6/12.2 变为上一版 B26–29 的 −0.4/34.3。这里按亮度分桶后合并像素。B38–40 把腿部轮廓再向内收 6 像素，上一版绿色仍占 33.63%，表明内部也有色偏。
- 对显示亮度 Y′ = 0.2126 R′ + 0.7152 G′ + 0.0722 B′，用高斯差分分出 0.7–1.5、1.5–3、3–6 像素的三个尺度。测躯干绝对响应的中位数，另存细带 P95 及分布指标 (平均绝对值)² / 均方值。后者降低提示亮度变化集中在少数像素。尺度固定到当前分辨率。
- [Portilla 与 Simoncelli 的纹理研究](https://www.cns.nyu.edu/~lcv/pubs/makeAbs.php?loc=Portilla99)考察跨尺度与方向的联合统计。这里补测细带梯度结构张量的方向一致性 (λ₁−λ₂)/(λ₁+λ₂+ε)，以及平滑亮度估计的双向 DIS 光流对齐后细带的有符号相关系数。实现只用这些代理量，未复现完整纹理模型。方向一致性高也可能来自平行刻痕。
- [Bonneel 等人的视频时间一致性工作](https://perso.liris.cnrs.fr/nbonneel/consistency/)提示逐帧滤镜的结果需要跨帧检查。腿部以半分辨率前后向光流误差小于 1.5 像素为条件，测对齐后相邻帧 a*/b* 的欧氏距离中位数。这个距离未使用 ΔE00，受遮挡、动作和光照变化影响。

| 时间段与方法 | 有效帧 | 腿部偏绿 | 高色度黄绿 | 躯干细 / 中 / 粗 | 细带 P95 | 细带分布 | 方向一致性 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B2–5 共用早期 | 48/48 | 0.003% | 0.19% | 1.58 / 2.07 / 3.30 | 11.46 | 0.40 | 0.782 |
| B38–40 上版 | 36/36 | 29.93% | 19.70% | 0.47 / 0.68 / 1.25 | 5.00 | 0.25 | 0.643 |
| 同时点换程序 | 36/36 | 15.26% | 13.63% | 0.56 / 0.76 / 1.38 | 5.70 | 0.26 | 0.674 |
| 从 B37 停止 | 27/36 | 0.79% | 3.45% | 0.82 / 1.17 / 1.62 | 6.31 | 0.33 | 0.715 |
| 持续反馈至 B40 | 26/36 | 0.05% | 1.31% | 0.96 / 1.34 / 1.82 | 7.16 | 0.34 | 0.731 |

区间内每帧等权，取有效帧中位数。持续版全片 460/477 帧可测。最后 36 帧有 10 帧缺测，其中 B39 有 8 帧缺测。分别令缺测值取理论最低和最高，偏绿中位数在 0.013%–0.166% 之间，细带中位数在 0.863–1.009 之间。这是缺测界限，不覆盖掩码本身的偏差。停止版与持续版的细带界限有重叠，短期差异需谨慎解读。

上一版和持续版片尾的腿部跨帧色度距离分别为 10.23、6.61，匹配覆盖率约 52%、59%。两版躯干细带相关系数分别为 0.845、0.871，早期为 0.786。上一版已经很糊，相关系数仍然很高。稳定重复的刻痕也可以得到高分，因此需要并看能量、方向、时序和画面。

## 如何干预与检验

1. 主控选 B12 作为实验起点。独立上下文读取送审包，依据之前的未压缩图、区域统计和当前 S3 的干净预测编写受限像素表达式。第一轮得到 labA、labB，主控另外拆出 hue、fine、project 三个对照。第二轮根据第一轮失败和分亮度的毛色分布设计 adaptive、palette，主控综合调成 balance 并延伸出 maintain。开发时看过同一镜头的后段。执行表达式时只读取当前预测与上一已提交块，未在每一块重新调用语言模型。
2. [surface 程序](../videoedit/surface.py)在软掩码上输出 ΔL*、Δa*、Δb* 和细节增益。腿部更强地压低过高的 b*，补偿异常偏低的 a*。亮度改变限于 ±20，两个色度分量各限 ±35。超出 sRGB 时固定 Lab 明度和色相，二分压缩色度。思路参考 [W3C 色域映射](https://www.w3.org/TR/2024/CRD-css-color-4-20240213/#gamut-mapping)，与其 OKLCH 实现不同。
3. 参考 [Local Laplacian Filters](https://people.csail.mit.edu/sparis/publi/2011/siggraph/) 区分大边沿和小细节。这里用有界多尺度亮度残差，在高能边沿减弱增益。上一块躯干细节中位数、P95、分布和明度控制下一块的强度。表达式只能强化已有结构，不能找回已经消失的真实毛束。
4. 对 S3 原图与目标图拼入相同的因果 VAE 历史，取重新编码差量写回后三个 latent，执行 S4 后提交。模型上下文保持首块加最近五块，按相同提示、种子和块噪声续写。未使用候选重采样，也没有对成片二次调色。不同干预会改变后续步态、构图和海浪。
5. 两个独立视觉评审查看匿名的 B18–36 抽帧及 B35 连续 12 帧腿部裁图，都选 C、D、A、B，依次对应 balance、palette、project、color2。[第一份记录](../examples/material/furjudge.json)和[第二份记录](../examples/material/motionjudge.json)均指出纹理残留。评审未覆盖 B37–40，未验证全速动作。还需检查脸颈红紫斑、背毛平行弧纹和前腿交叠时的粘连。

### 组件拆分

B29–36 的同起点实验使用同一个基础程序，分别保留调色、纹理或两项。反馈版额外调整了表达式，无法单独归因于反馈。

| 方案 | 有效帧 | 腿部偏绿 | 躯干细带中位数 | 躯干 L* 中位数 |
|---|---:|---:|---:|---:|
| 无修正 | 96/96 | 24.26% | 0.76 | 19.39 |
| 只调色 hue | 96/96 | 0.45% | 0.54 | 37.10 |
| 只增强细节 fine | 61/96 | 26.48% | 2.83 | 16.97 |
| 固定增益联合 project | 82/96 | 0.82% | 3.38 | 32.44 |
| 反馈版 balance | 90/96 | 0.12% | 1.21 | 28.08 |

固定增益让纹理超过早期两倍，肉眼出现雕刻感。下一轮优先检验沿毛流的跨尺度结构、可见性与步态相位匹配，目标是恢复毛束方向和层次，控制过锐及跨帧漂移。需要独立种子、起点与频率的正交消融，以及不依赖同一分割模型的人工标注验证。

## 复现

使用仓库的 Self Forcing 环境和模型目录，保持仓库可导入。需要匹配的 torch、torchvision、OpenCV、NumPy、Pillow，以及 torchvision 的 Mask R-CNN ResNet50 FPN v2 默认权重。默认使用 CUDA。工作目录和输出目录需有空间保存各块潜变量、RGB8 和分割概率图。以下命令假定仓库在当前模型目录的 videoedit 子目录，输出目录为新路径。

```bash
export PYTHONPATH="$PWD/videoedit:$PYTHONPATH"
E=videoedit/examples
python -m videoedit.render "$E/beach.json" work/beach0
python -m videoedit.decode_metrics work/beach0 diag dog
python -m videoedit.appearance_metrics diag beach0
python -m videoedit.material_packet work/beach0 diag 12 packet12 dog

python -m videoedit.render "$E/beach.json" work/color2 --parent work/beach0 \
  --plan "$E/active/beach_active.json" --branch color2
for branch in sparse balance maintain; do
  python -m videoedit.render "$E/beach.json" "work/$branch" --parent work/beach0 \
    --plan "$E/material/feedback_runs.json" --branch "$branch"
done
for branch in color2 sparse balance maintain; do
  python -m videoedit.decode_metrics "work/$branch" diag dog
done
python -m videoedit.appearance_metrics diag color2 sparse balance maintain
python -m videoedit.texture_audit diag color2 sparse balance maintain
python -m videoedit.material_report diag
```

[反馈方案](../examples/material/feedback_runs.json)将实际从 balance 的 B37 分叉继续的 maintain 展开为从同一原始前缀 B12 运行到 B40。[组件拆分方案](../examples/material/ablation.json)也从 beach0 运行。新 Agent 只接收 packet12，按 system.md 输出 JSON。使用 videoedit.active.validate 校验回复，把 edit 的 program 放入计划的 edits，keep 则跳过。此实验的策略写作和复盘由主控组织，未内置外部模型服务。

[测量表](../examples/material/measurements.csv)中 early、active、free、last 依次为 B2–5、B29–36、B37–40、B38–40。free 是区间名称，maintain 在该区间持续干预。空值表示未测。material_report 也会输出各块的结果和缺测上下界，默认使用该片的 40 块与首块 9 帧约定。换模型时需适配解码、写回和时间轴，重设分割、部位和参考范围。