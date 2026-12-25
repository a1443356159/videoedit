# 从画面问题查找干预办法

生成者先看当前预测、连续帧和自己的早期历史，结合指令判断哪里有问题。可按现象查看方法，决定使用现有接口、组合成新程序、直接改数组或保持原样。回看去噪结果与未来轨迹，再决定继续、调整或回退。没有规定观察频率、编辑步号、修改次数或动作清单。正式评估到交付成片为止。

## 工具和经验如何配合

| 现象 | 可选操作 | 检查重点 |
| --- | --- | --- |
| 纹理变平，仍有细微结构 | `video.detail` 增减有界多尺度亮度残差 | 高反差轮廓出现光晕或刻痕，微小纹理在帧间闪烁 |
| 细节缺失，有清晰的早期参照 | 对齐当前可见表面，调用 `video.transfer` 迁移细节频带 | 遮挡、形变相位、纹理贴着屏幕不动 |
| 修复后反复出现相似偏差 | 用 `history` 回调选择历史块，或使用 `reread` 和 `patch_kv` | 后续动作、构图和非目标区域也可能改变 |
| 主体和支撑面相对运动异常 | 自编 RGB 或 latent 程序，分区调整时空采样 | 检查真实推进、接触和离地，防止倒放因果事件 |
| 背景结构开始相交 | 以近远景分别估计视差，编写分层变换和补洞程序 | 自然弯道、遮挡顺序、投影及镜头约束 |

[调用契约](../videoedit/free/api.md)给出具体形状和返回值。像素操作只产生数组，Agent 决定是否从当前 hook 返回结果。使用 `video.rgb` 和 `video.latent` 可读取自己的前缀或试算分支。读取前期纹理时，参考图对齐与可见性由调用者处理。直接用同位置的旧画面容易覆盖当前姿势。

### 三种历史操作

- `read` 按指定顺序重新预填已生成块。改变读取长度也会改变相对位置，不能把后续差异全归因于材质。
- `reread` 在同一噪声状态另做预测，按空间权重混合，再交给 Agent 的 hook。主路和辅路有独立注意力缓存，原有解码前缀保持不变。
- `patch_kv` 将对齐后的替代 latent 放回目标历史槽位，在相同前缀上重算该位置的 K、V，恢复原历史后仅按权重替换所选位置。避免搬用其他位置已经编码的键。已交历史不变，后续生成正常写入分支。空间选择无法保证只迁移材质，运动和语义仍会受影响。

`history(b, ids)` 每块调用一次，可返回空值。三种操作仅对本次预测生效。模型后端需要明确支持这些操作。当前只对 Self Forcing 做了 GPU 验证。没有历史接口的后端仍可使用原始渲染路径。

## 实验配置

所有组共享生成模型、原提示、初始噪声、观察和全编程权限、修改接口、计算块上限。每个提示和种子独立开四个空目录，各用新的 Agent 会话。

| 组别 | 增加的内容 |
| --- | --- |
| A | 只提供原始提示、工具和工作目录 |
| B | 加入旧版可移植的文字指导 |
| C | 可通过 `python client.py --methods` 自选问题，带关键词读取短说明 |
| D | C 的相同条目，另可用 `python client.py --example KEY` 查看示例 |

[条目与旧提示摘录](../videoedit/free/experience.py)是唯一资料源。B 组从生成 Skill、导演和预测提示、运动和材质指导逐句提取，保留观察和判断建议，去掉旧命令、动作权限、固定步数、强制拒交与输出格式。B 对 A 仅验证这份开场指导。C、D 按问题索引。已通过成片的分层合成、分区采样和构图反馈提供示例。局部好转但整片失败的案例只作反例。材质和历史操作属于候选能力。示例不传旧提示、评分、分支名、种子、固定遮罩或坐标。使用者可在自己的新任务中测量场景相关参数。

## 复现与核查

沿用[自由工作区](free.md)的信任约定。仓库源码、模型与依赖需在 Slurm 主机就绪。只在隔离的可信账户上运行自主生成的 Python，工作目录约定无法替代系统隔离。运行器默认沿用 CLI 的权限设置。`--trusted` 会启用本地完全访问，适用于明确允许本地命令和 SSH 的专用机器。命令在仓库根目录执行。主机目录下的 `agentlab/method1/v1` 存放冻结源码，另建 `logs` 与 `work`。

```sh
python benchmarks/motion20/method_run.py work/trial m01 m02 m03 m09 --host HOST --workers 2
python benchmarks/motion20/method_metrics.py work/trial --host HOST --script agentlab/method1/v1/benchmarks/motion20/method_evidence.py
python benchmarks/motion20/method_review.py work/trial m01
```

批量运行使用下列入口。主机的 `eval` 目录只需提供实验收据采集程序 `method_evidence.py`。续跑时跳过已交付的任务。新评审只使用独立 Agent，不调度 VBench 或 VBench-Long。

```sh
python benchmarks/motion20/method_suite.py work/trial --host HOST --workers 3
python benchmarks/motion20/method_suite.py work/trial --host HOST --workers 3 --keys m01 m02 m03 m09 m04 m05 m06 m07 m08 m10 m11 m12 m13 m14 m15 m16 m17 m18 m19 m20 n010 n011 n020 n021
python benchmarks/motion20/method_report.py work/trial work/report
python benchmarks/motion20/method_review.py work/trial m01 --labelled
```

每个工作线程同时只能运行一个生成者或评审者。每个样本四组均提交后，评审器把[独立评审指南](../skills/video-verifier/SKILL.md)直接交给新的评审 Agent。评审者只接触随机排列的四路时间序列、原提示和连续帧。首次评审密封后才解盲。相对 A 新增严重错误、新增持续重大错误或从通过变为未通过时，另请新评审独立复核。这些标记分开保留。持续违反指定机位未必同时得到严重画面退化标记。保留原判和复核，统计以首次评审为准。标注版视频按 A、B、C、D 排列。

当前评审从指令与镜头、物理、运动自然度、长程一致性、画面质量五个方面给出判断。逐片记录明确满足、轻微问题、重大问题或证据不足，附具体时段。允许全组不合格或偏好并列。瞬时严重问题单列，不能用外观优势抵消。保存实际评审指令、摘要和版本号。历史结果为 `legacy-v1`，新版为 `video-verifier-v2`。二者分开汇总，旧收据不追填新维度。

主动暂停可在试验根目录创建 `PAUSE`，已开始的任务继续。出现调度或执行失败时核对 `issues.json` 和对应收据。`--recover` 可以继续准备未启动的生成者。若生成者正常结束、文件传输中断，则只重新取回原始提交。已有执行记录但未正常退出的任务需要检查。禁止靠重复抽样替换不满意的成片。

报告将五个既有提示和两个新提示分开。无持续大错的观测长度到第 381 帧为止。首次持续大错为第 b 块时，只计该块之前的完整帧。未交片任务保留在生成表，不以虚构分数填入配对表。评审消耗单列，复核不作为新样本。可选的 `--sessions` 指向本机 CLI 的会话目录，只按本次生成和评审的会话编号统计工具返回的图片数量，不导出其内容。计数反映可见的图像次数，一张拼图也只记一次。

- 独立评审只接收 `review/样本/blind`。四宫格每个任务打乱顺序，原片哈希和映射另存。先按原提示判断各片合格与否，再比较相对偏好。首个持续严重错误回看连续帧，遮挡允许基于连续关系推断，证据不足记未知。报告损益分布，新增严重退化须复核，不能直接上线。
- `costs.csv` 的请求到文件可用时间包括排队和下载。子任务时间含思考、看图和等待。计算块计时还包含 hook 和存盘，不能当作纯 GPU 时间。缓存输入、推理输出是输入、输出的子项。查阅、实际调用和选中分支分列。程序自写、直接读取文件和最终采用的因果关系需要另行核对。
- `method_probe.py` 测写回、空操作与恢复。`method_material.py` 在固定前缀的短区间比较五条轨迹，单独报告。它们不属于自主生成样本。旧目录已有的自动分数仍可读取，供追溯使用。

## 可选实验 · Agent 建运动模型，Diffusion 渲染

运动模型可以很小。抓取时维护支撑面、手和物体的相对位置，记录抓紧、抬起、放下和释放时刻。周期动作可以分别维护躯干路径、各支撑点的触地时间、腾空高度和相机运动。发生接触时，接触点在画面里的速度应与当地支撑面一致。把局部观测变换到同一坐标系后，才能判断主体是否滑动。

- 用 `video.trajectory` 在整片时间上插值任意维度的关键状态，允许指定端点速度。给不同部件选不同事件时间。跨块时按画面帧号查询，第一块有 9 帧，后续每块 12 帧。重新观测到偏差，可以保留已经实现的状态和速度，重新规划未来的关键点。
- 用 `video.deform` 把可见图层按控制点移动到目标姿态，在补好的背景上合成，再将 RGB 交给剩余去噪步骤。遮挡和部件交叉时可以分层处理。逆向薄板样条没有骨长、碰撞或遮挡保证，过大的位移可能让图层折叠。
- 对照渲染结果和预期事件，分开看触地顺序、腾空、支撑面相对位移、身体起伏和局部质感。重复粘贴同一段姿势可能制造假动作。高频动作区应优先检查连续帧，静态区域可以对齐后看纹理和颜色。

[接口定义](../videoedit/free/motion.md)和按需查阅的运动示例只在扩展条件 E 中提供。示例给出随支撑面运动的接触点和摆动路径。它不提供特定物种的步态、像素坐标或种子。Agent 可以自己编程，也可以忽略这些工具。E 同时改变了工具和可选经验，不能从一次 E 对 D 的比较单独归因到某个函数。原四组入口保持不变。

```sh
python benchmarks/motion20/method_run.py work/motion m03 m08 m13 --host HOST --version v2 --arms E
python benchmarks/motion20/method_metrics.py work/motion --host HOST
```

`v2` 指部署了运动接口的新目录，保留原工作目录和原提交。`timeline.csv` 显示最终提交的每块帧范围、实际主历史、连续近期块数、辅助历史与编辑步骤。调用次数只表示程序执行过，效果要结合最终选中的画面检查。

## 复核 Agent 做出的选择

对同一任务的所有完整分支直接从生成机已保存的块导出。使用运行时同一环境和编码器，脚本会核对重新导出的提交版与原片完全一致。以下命令的 `$RUN` 是单个已交付任务的工作目录，含 `data/final.json`。目标目录应为新目录。把它连同 `hashes.json` 复制到复核机的 `work/choices/exports/m06D`。复核无需重新运行 Diffusion。

```sh
PYTHONPATH=. python benchmarks/motion20/method_evidence.py "$RUN" --export-candidates exports/m06D
python benchmarks/motion20/method_choice.py work/trial work/choices m06D --judge
```

支持同一任务的 2 至 4 条完整分支。固定将同种子其他条件按 A、B、C、D 顺序补足四路后随机打乱。评审看不到条件、生成顺序和入选状态。只有本次生成的落选分支通过而提交版未通过，才是 `missed_pass`。参考片通过不计。匿名顺序、各视频哈希和首次判断均冻结。单独看补充评审中严重性降低与完全通过的差异。

新增条件可在独立输出目录中与固定的三条原片一起复核。先用 `method_metrics.py` 采集新增条件的证据。以下命令对 A、B、D、E 重新盲评。保留原 A、B、C、D 结论，两个候选集的排名不合并。

```sh
python benchmarks/motion20/method_choice.py work/trial work/motion m03E m08E m13E --against ABD --judge
python benchmarks/motion20/method_choice.py work/trial work/motion m03E m08E m13E --against ABD --judge --round 2
```

第二行只在首评已封存后执行。复核使用相同匿名排列和视频，独立上下文中不带首评意见，写入单独的文件。能检验评审一致性，不能排除排列顺序的影响。

新版 `method_evidence.py` 还收集未入选分支各块的 RGB 和 latent 摘要。`timeline.csv` 中 `computed_sources` 和 `full_clip_sources` 是实际算过及被完整候选继承的来源数，`distinct_rgb` 和 `full_clip_distinct_rgb` 是对应的不重复像素结果数。旧版收据缺少摘要时不推算。`computed_after_first_clip` 记录第一条成片完成后在该位置成功计算的次数。`budget_left_at_first_clip` 扣除了此前所有计费尝试。用评审的 `case,arm,first_block` 对齐时间表中的 `case,arm,block`。首错块由独立评审事后标出，这些诊断只用于离线研究。
