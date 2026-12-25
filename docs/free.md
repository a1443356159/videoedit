# 让独立 Agent 用原始提示词和工具生成视频

这是自由编程研究入口。生成者通过 [Session](../videoedit/director/session.py) 控制渲染，工作区负责传送脚本和取回结果。模型接入见[渲染器边界](adapters.md)，分工与可选工具见[控制分配](control-allocation.md)。复现历史四组时保留各组原始材料，不向生成者追加研究假设或参考答案。

## 生成者能看到什么

每次开一个没有对话历史的上下文。交给它原始提示词、工作目录和 [api.md](../videoedit/free/api.md)。工作目录从空目录开始，只预置接口说明、客户端、连接配置。不要塞入样片、旧报告、上一名 Agent 的诊断、动作建议、Verifier 的评价或基准标签。上下文和目录分离是实验约定，**不能提供不可信代码的安全隔离**。这里只供受信任的研究者使用。Python 与模型在同一进程，拥有运行账户的权限。外部服务、其他任务和宿主内部数据不在测试范围内。

生成者可以自由写 Python，读历史像素或原生 latent，自选何时观察、如何修改、从哪一块回退。每次 `render` 创建新分支，已有前缀通过块归属表复用。可在同一块的每一步返回新的干净预测。生成者可以提交没有改过的版本。对外只交一条完整分支。重算的块扣预算，读取前缀不扣。预算控制的是实际算过多少块，不能衡量语言模型推理成本、没有限制代码复杂度。

## 宿主操作

先按 [适配器说明](adapters.md) 配好 Self Forcing 与本地权重，在工作站和推理主机都安装当前仓库。两端都使用支持 NumPy 的 Python，推理主机还需要媒体依赖。主机别名、路径和 GPU 调度方式属于操作者配置。例子中的 `case.json` 仅保留在宿主侧。

```json
{"prompt":"A single cyclist pedals steadily along a river in a continuous side view.","seed":41270,"blocks":32,"fps":16,"limit":96,"audit":6}
```

在本地为新一轮准备空工作目录。

```sh
python -m videoedit.free.prepare local/trial gpu-host longvideo_repair/runs/trial case.json --describe-tools motion background
```

`--describe-tools` 仅向生成者展示所选的[运动](../videoedit/free/motion.md)与[背景](../videoedit/free/background.md)接口，不会自动执行编辑。可省略该选项以复现原有工作区。它改变的是工具说明，不能用来证明禁用工具后的效果。

在 GPU 任务内，从包含 Self Forcing 模型和权重的工作目录启动一次常驻进程，参数指向上一条命令创建的远端目录。目录必须仅当前用户可读写。不要在同一目录运行两个进程。

```sh
python -m videoedit.free.worker runs/trial
```

生成者在本地目录执行 `python client.py file.py`，每次调用单独的 Python 脚本，远端工作区文件保留。连接中断时用 `python client.py --wait` 取回同一请求的结果。调用 `video.finish(name)` 之后停止接收新请求。正式候选在 `data/final.mp4`，选择记录在 `data/final.json`。生成者无法通过此接口查询额外续写。模型随后按同一条噪声序列自动续写 `audit` 块并保存至 `audit/`。查看结果前检查 `audit/done.json`。分支的 `branch.json` 记录每块的来源，`trace.json` 保存每个实际写回的步骤、类型和前后散列，脚本保存在各请求的 `job.py` 中。

## 历史与写回

* 每块用绝对块号和去噪步号索引独立噪声。回退重放解码前缀，并在生成前从分支的首块和最近五块重建注意力历史。
* 观测时在临时的 VAE 缓存上解码。RGB 写回使用相同时间前缀、原预测和目标的两次编码之差，更新原 latent。编码器内部会清空解码缓存，写回须恢复缓存。原生 latent 修改直接回到模型精度。两种修改都会进入剩余步骤和后续块。
* 生成者接触到的是当前步骤的干净预测。改在最后一步仍会经过时空解码，无法保证逐个像素完全复制目标。对整块直接改 latent 可以影响相邻 RGB 帧。一个钩子中的多项变换共同构成一次返回值。
* 导演程序可直接导入 `videoedit.director` 下的[运动](../videoedit/director/motion.py)、[背景](../videoedit/director/background.py)与[外观](../videoedit/director/methods.py)工具。仅在选用时执行。原有 `videoedit.free` 导入路径继续可用。

## 验证渲染器

在安装当前代码、准备好权重的 Self Forcing 工作目录内，运行 `python videoedit/examples/director/check_renderer.py`。脚本在临时目录内生成原始、同噪声重放和引导三个分支，检查未覆盖区域的输入、VAE 写回、后续块历史与 MP4 导出。该检查不作画质评判。

GPU 冒烟测试 `python -m videoedit.free.check REFERENCE EMPTY_DIR` 要求存在前三块同模型的原始运行。分别检查无操作逐元素复现、回退复现、RGB 和 latent 写回以及下一块的历史。CPU 测试见 [test_free_session.py](../tests/test_free_session.py)。

## 复现早期自由编程实验

当前整片评审使用[独立评审指南](../skills/video-verifier/SKILL.md)。下面保留原实验的续写诊断和历史评分命令。离线评估令工作区位于 `ROOT/expts/KEY`。在同一推理工作目录运行下列命令。生成步骤和归因步骤使用 GPU，组图、编码与效果核查使用 CPU。评估阶段不会反馈给正在生成的 Agent。

```sh
B=benchmarks/motion20
python "$B/free_raw.py" ROOT KEY
python "$B/free_review.py" ROOT KEY --pair
python "$B/free_counterfactual.py" ROOT KEY both
python "$B/free_analyze.py" ROOT KEY evidence
python "$B/free_analyze.py" ROOT KEY encode raw free
python "$B/free_analyze.py" ROOT KEY stats raw free first --category car
```

* `free_raw` 用相同模型和绝对位置噪声生成原始控制组。已有同种子 32 块控制时，用 `free_continue.py ROOT/controls KEY` 从保存的原生 latent 续写。四路评估需要在 `controls/KEY` 放置 `raw / online / independent`，每个子目录按块存帧和 latent，并提供含 prompt、seed、end 的 `source.json`，调用时去掉 `--pair`。
* 只将 `review/KEY/prompt.txt` 和 `sample` 交给新上下文的 Verifier。锁定评价再打开 `held`。主评估结束后解开 `private.json`。最终裁决可以拒绝全部候选。这里的独立评审由操作者调用，与生成服务分开。
* `free_counterfactual` 对每个被修改的块分别撤掉该块全部操作，双方下一块都不干预。还从首个编辑块之后一路停手到结尾。两者回答不同的问题。差值衡量是否改变续写，不能说明哪一支好。比较同一块内多个程序的独立贡献需要进一步拆开回放。
* `stats` 可选，只在检测器支持的类别上检查轮廓、出画和光流。类别只用于离线测量。它不判断车轮越线、运动是否自然或世界坐标中的真实位姿。


对已完成的实验，另运行 `python "$B/free_analyze.py" ROOT KEY writeback` 计算 RGB 写回前后误差。若要复核基准分，使用已有的 VBench 环境。下例的输入应当是未带标签的同长度主段视频，不能用拼接版或带留出续写的视频代替。

```sh
python "$B/diagnostic_scores.py" VBENCH_SRC ROOT/vb/GROUP ROOT/movies/KEY-*.mp4 --clips 12 --dimensions motion_smoothness
python "$B/diagnostic_scores.py" VBENCH_SRC ROOT/vbi/GROUP ROOT/movies/KEY-*.mp4 --clips 12 --dimensions imaging_quality
python "$B/free_tables.py" ROOT RESULTS
```

将占位目录名和样本名换成实际路径。最后的汇总和检测器指标按本研究 32+6 块配置编写，其他片长需要调整。历史 20 条原始检测若放入 `ROOT/prior/stats/raw-m01.json` 至 `raw-m20.json`，汇总会另外导出 prior.csv。表中 first 表示仅保留首个编辑块，free 表示完整提交，online 和 independent 是两条历史参考。所有离线检测、统计和视觉复查都在生成者交片后独立进行。
