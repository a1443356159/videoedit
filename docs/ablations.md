# 文生视频配对实验和消融

一次实验有三个独立变量来源。宿主指定渲染器、种子、长度和实验配置。视觉 Agent 只接收一条场景描述与统一工作流。Agent 自己决定初始镜头计划、扩散文本、何时检查、是否修改以及怎样验收。对照组复用实际交给扩散模型的文本。

## 运动与接触实验

在 [cabin](../examples/generation/cabin.json) 的基础上，[scenery](../examples/generation/scenery.json) 新增一个像素工具。工具名 `scenery` 表示当前干净预测的空间变换，历史工具 `scene` 表示拿早期历史引导下一块。二者可以分别开关。[蓝车实验](../benchmarks/motion20/scenery.md)在干预块固定使用 full 历史。

- 写法为 `scenery:car:dx,dy,weight,feather`，也可追加 `,pan_x,edge`。类别随主体选择 car、horse 或 dog。dx、dy 是图像宽度归一到 416 后的正向速度，右下为正，限幅分别为 96 和 60。weight 在 0–1 截断。前三项允许使用 x、y、t、u、v 与受限数值函数。feather 必须是 10–64 的常数。pan_x 为 −24 到 24 的常数，默认 0。edge=0 固定四边，edge=1 允许沿画面边缘移动。设置 edge 时须先提供 pan_x。
- 联动主体时追加最后两个常量，完整格式为 `scenery:car:dx,dy,weight,feather,pan_x,edge,subject_x,subject_y`。主体和相连暗影的位移分量各限于 ±16，单位与背景一致，全景平移最后叠加。距离场在主体位移与背景位移之间插值。靠边时位移受边界限制。区域统计包含主体，不能把最大位移直接解释成道路变化量。
- 在每个预测帧内，未指定主体位移时取主体和相连暗影作为固定区域，在距离场上平滑放开背景。速度自动乘以块内时间的 smoothstep，首帧不动。通过七次位移复合求逆映射。在每个网格单元的四角检查双线性插值的面积变化，整块使用同一增益，直到行列式都落入 [0.08,10]。可选平移对所有内容生效，随 t 线性增加，复合映射后只对 RGB 采样一次。该约束检查像素映射，不能保证真实道路、遮挡或后续生成符合物理。
- Self Forcing 在预测请求中报告缺少主体检测的帧号，缺帧时移除该步的 scenery 选项。事件中 `edits[].scenery` 记录联合速度场增益、面积比上下界、峰值位移和单帧最大的移动覆盖率，均在全景平移前计算。遮挡导致的漏检、影子误分、天空或树木被拉伸、运动视差冲突仍需人工或视觉 Agent 复核。

[physics 配置](../examples/generation/physics.json)在上一轮 calibrated 上启用物理状态、field 像素程序与 scene 历史引导。另有 [late](../examples/generation/late.json) 仅把首次允许干预的块号调至 13、[no-field](../examples/generation/no-field.json) 仅去掉 field、[no-scene](../examples/generation/no-scene.json) 仅去掉 scene。工具可用和实际执行需要分开统计。两个独立 Agent 可能写不同程序。纯时机效应请用[固定干预试验](../experiments/README.md)。

- 启用 physics 后，要求每个预测回复给出 alarm，验收状态增加 contact、wake、status。风险枚举为 stable、warning、failure、unknown。审片页按每块首次 S2 的预警和最终提交的验收状态对照，退回和 S3 的观察不会覆盖首次预警。状态是 Agent 的自评。若本块已选择特殊历史，S2 观察可能已受干预影响。
- 原生后端用前后向光流的一致性筛选局部角点，在宽度 416 上给出主体上部、最下部、底边附近左右两侧的逐帧位移中位数和有效帧对数。少于 3 对省略。侧边可能是波浪、反射或扬尘，底部也可能是腾空的爪子。左右视差、转弯与运动模糊都会影响判断。不能据此单独确认滑步或逆行。
- 把 field 加入 pixel_tools 后，可对单主体使用 `field:dog:-16,0,-16,0` 这样的程序。顺序为主体水平和竖直位移、其余画面水平和竖直位移。按 416 宽图像中的像素给出**正向**位移，向右和向下为正。变量 x、y、t 在 [0,1]，u、v 为相对平滑检测框的位置，框外延拓。默认随块内时间 t 从零过渡，分量上限 24。主体框向下延伸 12%，外围平滑过渡，边缘衰减。用四次位移场复合积分后重采样一次。程序可分别调整近地面与远景，不做粘贴。该区域只近似覆盖接触和附着阴影，无法自动分离尘土或恢复遮挡。需要有可信检测。
- 把 scene 加入 history_tools 后，可从 B4 验收开始为下一块选择引导。主路仍用正常长上下文，辅路只读 B1、B2 和当前最近已提交块。两路对同一带噪输入各预测一次，按线性插值合并干净预测，再执行当步可用的 Agent 程序。插值权重为 scene_gain × 去噪系数 (1, 0.8, 0.45, 0) × 块内 latent 系数 (0.35, 0.675, 1)。该方式覆盖全景，无第二条成片可供挑选。下一块须重新决定，退回时重建两路上下文。事件记录辅助块号和实际预测差量。scene 引用错误的早期镜头也可能改变自然转向或运动节奏。
- [layers 配置](../examples/generation/layers.json)是后续的分层实验。layers 与 field 的四个位移参数一致。它把软掩码主体与底部相接的暗色区域单独移动，在原预测上用 OpenCV Telea 补出露出的背景，合并后写回预测。遮挡、深色路面、检测抖动和过长的投影会产生误差。缺少个别帧检测时临时采用连续场。在构图整体平移时建议使用 field。layers 仍需单独验证。
- 默认不启用这些工具。外部渲染器须先实现相应的历史读取和像素写回语义。按能力显式配置可用工具。对话协议与图像语言可移植，当前在线验证后端为 Self Forcing。

## 运行一个配对

在[原生模型工作区](adapters.md)启动，以下假设仓库位于当前目录下的 videoedit。外部服务按[接入说明](generator.md)配置。用独立上下文的子 Agent 时，改由它带 `--mailbox` 启动并按照[生成工作流](../skills/video-generate/SKILL.md)处理每个证据包。每个视频使用新上下文，评估程序独立运行，生成时不能访问对照或其他运行。

```bash
SETTINGS=videoedit/examples/generation
MOVIE=$(videoedit generate --blocks 32 --seed 91403 --config "$SETTINGS/diagnostics.json" \
  "A golden retriever runs to the left on wet sand, filmed in a continuous side tracking shot.")
RUN=$(dirname "$MOVIE")
videoedit verify-generation "$RUN"
python -m videoedit.compare_generation "$RUN" "$RUN/raw"
python -m videoedit.compare_generation "$RUN" "$RUN/raw" "$RUN/pair"
```

第一条 compare_generation 从头运行同一套 Self Forcing，使用生成任务中的 seed、prompt、blocks 和 fps。调用不带控制器，保留原生首块加最近五块的预填充与默认去噪，忽略 Agent 的工具、历史设置和所有编辑。已存在的目录不会覆盖。第二条检查两条时间线和回执，输出 original.mp4、comparison.mp4 和 pair.json。如果发生回退，另存 revisions.mp4，半速查看每个被退回的草稿和同噪声修正。历史预填充长度消融要另跑两组受控生成。

pair.json 中 first_nonidentical_jpeg 是首个字节不同的源帧编号，从 1 开始。prefix_matches 记录首次实际干预前的 JPEG 是否完全一致。B1 就干预时共同前缀长度为零，此项没有判别力。后续帧差异同时包含当前编辑和历史传播，不宜把每个后续差异都归因于当块操作。先确认是否匹配，再讨论效果。

如果需要对多轮 Agent 做严格的扩散条件控制，取第一轮 render/task.json 中的 prompt 作为下一轮唯一的请求文本，并设置 `literal_prompt=true`。这会限制规划阶段改写文本。对照与后续轮次不要共用运行目录或会话。即使输入一致，自主决策仍可能不同。估计单项参数效应需要多种子、同场景、同 Agent 和同一对照协议。

## 配置参数

在命令行传 `--config settings.json`，或在 Python 传递 `TextToVideo(config=Experiment(...))`，也接受字典和 JSON 路径。可用键见 [Experiment](../videoedit/experiment.py)。配置在模型启动前校验，未识别的字段报错。完整生效值写到每个 input.json 和 render/task.json，验收时交叉检查。后端能力仍受 RenderProfile 限制。

| 参数 | 默认值 | 修改时实际改变什么 |
| --- | --- | --- |
| blocks、seed | 40、91403 | 宿主参数，在生成命令中单独设置，首块 9 帧，后续每块 12 帧 |
| literal_prompt | false | 为 true 时渲染文本必须和输入逐字一致 |
| edit_steps | [2,3] | 可编辑的去噪检查点。只允许 3 时仍要在 2 观察并选 inspect 才能在 3 动手 |
| pixel_tools | geometry、tone、surface、memory | 可写程序种类。空列表禁用像素编辑，同时关闭依赖新程序的回退 |
| pixel_gain | 1.0 | 编码后的差量乘数，范围 (0,2]。不影响随机种子和历史工具 |
| allow_revision | true | 当前块至多一次同噪声退回，false 时只能提交或终止 |
| recent_blocks | 5 | 首块之外的最近块数，1 至 5。绝对块号控制噪声流 |
| history_tools | clean、refresh | 允许按块选择的历史工具，空列表仅保留常规预填充 |
| refresh_strength、refresh_static | 1.0、0.85 | 辅助预测融合强度和静态分量参数，前者 (0,1]，后者 [0,1] |
| color_gain、light_gain | 0.90、0.55 | clean 对局部色偏和亮度的修正增益，均为 [0,1] |
| physics | false | 在预测时提交风险分类，验收时维护接触、尾迹与状态。原生单主体场景提供局部光流 |
| start_block | 1 | 允许改动的第一块。限制预测编辑、退回和前一块验收时选择的历史工具。此前仍正常观察。固定短上下文本身不受此开关控制 |
| scene_gain | 0.72 | 选择 scene 时对辅助预测的最大权重，范围 (0,1]，本次试验设为 0.82 |
| diagnostics | false | 以 416 像素宽的尺度向 Agent 提供主体边界、前景及相邻背景位移 |
| preserve_dynamics | false | 提示词增加运动相位、地面参照、自然光照和避免重复遮盖的指引 |
| material_feedback | false | 对 S2、S3 和最终帧分别提供身体核心区及下部的颜色、细节和截断统计 |

[预置文件](../examples/generation/)包括单独控制历史、编辑、回退、材质记忆、去噪检查点、编辑强度的选项。full 和 short 都关闭动态历史路由以比较固定上下文长度。diagnostics 和 calibrated 同时改变多项设置，用于试运行，不能解释单个超参数的贡献。

### 建议的成组对照

| 目标 | 两组保持一致的设置 | 变化 |
| --- | --- | --- |
| 实时像素编辑 | 同一渲染提示词、相同固定上下文、关闭回退 | pixel_tools 为空或开放 |
| 自主历史选择 | 相同编辑权限、长度和参考 | history_tools 为空或开放 |
| 是否需要退回 | 两组都有像素程序、相同上下文 | allow_revision 开关 |
| 运动提示的影响 | 两组有相同相机指引和工具 | 只改变 diagnostics |
| 材质测量的影响 | 相同早期记忆、同阶段比较 | 只改变 material_feedback |
| 介入时间 | 相同干预类型和历史设置 | edit_steps 为 [2] 或 [3]，另记录未采用率 |
| 纠错强度 | 相同提示词、参考和工具 | pixel_gain 取 0.65、1.0 等 |

工具开放表示 Agent 可以调用。对每组分别统计请求、真正生效、被退回和最终提交的次数。原始组不调用 Agent。回退只针对已生成但未提交的一块，第一版草稿不能在第二次生成后重新参选。

## 测量和审片

```bash
python -m videoedit.shot_metrics "$RUN/raw" "$RUN/raw-metrics.json"
python -m videoedit.shot_metrics "$RUN/render" "$RUN/agent-metrics.json"
cp "$RUN/video.mp4" "$RUN/pair/agent.mp4"
python -m videoedit.review_page "$RUN/pair/index.html" \
  --shot "试验 1" "$RUN/timeline.json" "$RUN/pair/pair.json" comparison.mp4 original.mp4 agent.mp4
```

review_page 可以重复传 --shot，视频文件需与 HTML 同目录。它核对三条视频及时间线摘要。点击块号，查看该块预测时证据、实际执行程序、验收自评与可选的退回原因。回放资料包含模型回复，只作为数据呈现。

- shot_metrics 需要原生分割环境和 GPU。它以最终 JPEG 作为统一测量输入，不读取其他组的未来。当前支持单只狗、马或一辆车。检测器漏检和多目标歧义记为未知。near_edge 统计有效掩码边界到最近图像边缘不足相应尺寸 2% 的帧数，touching 是直接触边的帧数。first_three_near 记录首次连续三帧贴边的起点。未检出不作成功或失败判定，必须报告分母。
- 运动估计使用前后向匹配筛选的稀疏特征。relative_xy 是有效帧对上主体与附近背景中位位移之差，单位为 416 宽画面上的像素每帧。运动水面、遮挡、深度差与弯道跟拍都会干扰结果。用它检查异常候选，不能据此直接判定脚掌打滑、驾驶方向或真实速度。
- core、lower 向量依次为 CIELAB 的 L、a、b 中位数，亮度高频和中频绝对响应中位数，任一 RGB 通道小于等于 3 或大于等于 252 的百分比，以及偏黄绿色像素占比。core 取掩码中央躯干近似区域，lower 取包围框下方 35% 内的掩码区域。高频升高也可能是硬边、噪点或锐化。用于在线反馈的未压缩预测会按去噪阶段分别保留 B1–3 中位参考和上次提交记录，退回的草稿不会更新参考。
- within_mae 是每块内部相邻帧灰度平均绝对差的跨块中位数，seam_mae 是接缝的对应中位数。early 和 late 各取五块，时间位置相对各自片段。运动量大并不自动代表物理正确。
- 区分 Agent 自评、可见现象和因果证据。要测延缓崩坏的时间，建议预先定义独立的姿态翻转、逆行、越界和接触失效事件，盲评逐帧标注。片尾尚未发生的事件保留为右删失样本。

## 网络中断

`python -m videoedit.resume_generation OLD_RUN NEW_ROOT` 仅接收已经超时且有历史决策的文件方式任务。在完全相同的代码和模型环境重新生成，逐包核对输入、系统提示和全部图片摘要。任何不一致都会停止。出现 recovery.json 后由原 Agent 继续第一个待处理的包，恢复后的每次等待为 1800 秒。不要在重放期间并行写入回复。旧运行保持原样。重放恢复不计为干预回退。
