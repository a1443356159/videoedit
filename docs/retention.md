# Agent 如何决定历史里哪些信息值得继承

这个实验把问题拆成三项。去掉质量下降的历史后，模型自己能生成多少毛发细节？加入早期材质能否保住毛束？当外观改善影响构图时，能否通过恢复近期信息减轻副作用？

## 执行过程

测试沿用[海滩跑动任务](../examples/beach.json)，Self Forcing DMD EMA、Wan 1.3B，832 × 480、16 fps、40 块、477 帧。种子 91327、文本、按块按去噪步生成的噪声流相同。第一块 9 帧，其后每块 12 帧。基线以首块加最近五块预填 KV。各方法只生成一个后续轨迹，没有用多种子挑选。第一次筛选在 B6 前执行，起点由开发者指定。方案是在同一个开发镜头上迭代出来的，独立上下文的 Agent 可以看到前一轮实验暴露的失败。

**材质记忆**　冻结 B1–3，每块从第 2 帧起每隔 3 帧取样，共 11 幅。用躯干细节覆盖率和主体尺度代表性选取一张纹理参考，保留样本的覆盖率中位数。此例选中 B1 第 5 帧。将参考帧的有符号亮度频带和低频 Lab 差量映射到当前躯干。按主体掩码的横向质量分位数与背脊高度建立坐标，结合前后向光流搬运参考坐标，遮挡或偏移过大时减弱光流，软掩码限制轮廓污染。这只是一种侧身近似，无法保证对应同一根毛或同一个关节。

Agent 写的表达式对上一个已提交块的细节统计做反馈，新变量见[提示词](../videoedit/prompts/memory.md)。编辑当前块 S3 的干净预测，计算同一 VAE 历史下编码差量，在 S4 去噪后提交。默认毛色逻辑仍会覆盖躯干外的主体区域。光流每块用已提交的最后 3 帧预热。开发后针对小尺寸输入，修正了光流估计器跨调用残留状态，在本机合成样例和服务器原尺寸样例做了重复性检查。

**历史筛选**　独立 Agent 根据证据编写保留策略，运行器逐块读取已生成图像并执行。[第一轮规则](../examples/fur/historian.json)固定保留 B1 与紧邻当前块的上一块。其余候选来自最近五块。对躯干细带、中带、细带分布、明度四项，各计算当前块与 B1–3 参考中位数中较小值除以较大值。腿色分为 max(0, 1 − 偏绿百分比 / 15)。五项权重为 0.35、0.27、0.23、0.10、0.05。分数低于 0.91 的非必留块不参与本次预填。保留块按时间顺序重新建 KV，位置被压紧。因此整块筛选同时改变了上下文长度、历史内容和相对位置。原始潜变量文件不变，跳过的块可以在仍属候选时被重新评估。

例子见[逐块轨迹](../examples/fur/retention.csv)。admit 的 B6 读取 1、2、3、5，B4 得分 0.777，被略过。B5 得分 0.843，因紧邻当前块而保留。B10 只读 1、9，B22 读 1、18、19、20、21。无像素干预时，这个策略在 B6–40 平均读取 3.40 块。相同规则加材质后 35 次中有 32 次只读首块和最近一块，必须跟固定短历史比较。

**局部遗忘**　localGate 完成默认预填后，针对低分的非必留块移除躯干对应的 K/V 条目。把每个历史块的实例掩码按时间分组，映射至 3 × 30 × 52 个位置，在所有自注意力层保持相同的保留顺序。保持全局位置索引和已旋转的键不变，调整局部缓存长度。B15 实际屏蔽 B10–13 的躯干共 2025 个位置。B6–40 累计屏蔽 63571 个位置，按生成块计数，不叠加层数。该操作只切断一部分直接读取，其他位置的表示已经混入被过滤的信息。

**反馈修订**　首轮出现过亮与构图放大，第二位独立 Agent 提出两个早期参考加三块近期历史。主控还测了三早期加两近期。构图保护版从组合版的 B16 后分叉，读取上一块主体掩码面积占比与 B1–3 参考的比值。大于等于 1.25 时强制保留最近两块，大于等于 1.38 或上一块测量失效时保留最近三块。此时即使材质分低仍能保留运动和镜头线索。阈值来自这个镜头的开发观察。主动推镜头时应该改变目标，不能直接沿用这些阈值。

## 实验索引

| 方案文件 | 分支 | 改动 |
|---|---|---|
| 上轮 [feedback_runs](../examples/material/feedback_runs.json) | maintain | 上一版 B12–40 调色与受限细节增强 |
| [material](../examples/fur/material.json) | earlyControl、fiber6、recall6、recall12 | 上版提前到 B6、独立 Agent 轻迁移、主控迁移从 B6 或 B12 开始 |
| [routes](../examples/fur/routes.json) | admit、short、salvage、localGate | 按质量筛选、固定首块加最近一块、固定前三块加最近一块、局部过滤。均无像素干预 |
| [second](../examples/fur/second.json) | stable、guarded | 强制保留五块，余下一块动态选择。无像素干预 |
| [routes](../examples/fur/routes.json) | mix | 第一轮筛选加 recall6 同款材质 |
| [matched](../examples/fur/matched.json) | fixedMix、twinMix | 相同材质，固定首块加最近一块，或两个早期参考加近期筛选 |
| [frame](../examples/fur/frame.json) | frameGuard | **父轨迹为 mix**，从 B17 开始用主体面积保护构图 |

## 如何读测量

[测量表](../examples/fur/measurements.csv)按有效帧取中位数。early 为 B2–5，middle 为 B16–23，late 为 B29–36，end 为 B37–40。详细色彩及高斯差分定义见[上一轮分析](material.md)。原尺寸测量可能被主体放大、锐化或过曝影响。等尺度复测先把由躯干横向质量分位数推得的宽度统一为 160 像素，再测同样的细、中尺度响应。该量仍受插值、光照和姿态影响。贴边帧以掩码距任一边缘最多 2 像素计，可能只是尾尖接近边缘。主体占比是分割面积除以整帧面积。

细带分布高意味着响应更均匀，细节强度过大也能来自重复硬纹。smooth 是局部细、中带响应同时偏弱的面积占比。relative_motion 是腿部与躯干运动差的第 75 百分位，受尺度影响，不能证明步态正确。缺失值跳过，另给出缺测上下界。算法评分和评测共享部分特征，必须辅以成片与匿名图组。

### B37–40 的结果

以下取最后 48 帧的中位数，触边取可测帧的比例。maintain 仅 37 帧可测。早期 B2–5 的等尺度细带为 1.70，等尺度中带为 2.41，主体面积为 14.90%。

| 方法 | 等尺度细带 | 等尺度中带 | 腿部偏绿 | 主体面积 | 触边帧 |
|---|---:|---:|---:|---:|---:|
| 原始 beach0 | 0.60 | 0.99 | 30.03% | 13.55% | 0% |
| 上版 maintain | 1.15 | 1.56 | 0.04% | 13.80% | 0% |
| 材质从 B12 开始 recall12 | 1.21 | 1.72 | 0.01% | 14.48% | 0% |
| 材质从 B6 开始 recall6 | 1.34 | 1.81 | 0.07% | 17.01% | 0% |
| 只按质量筛选 admit | 0.99 | 1.36 | 5.72% | 18.85% | 0% |
| 只局部过滤 localGate | 1.18 | 1.78 | 30.84% | 17.31% | 0% |
| 固定前三块与最近一块 salvage | 1.36 | 1.94 | 0.10% | 36.20% | 39.58% |
| 材质 + 固定首块和最近一块 fixedMix | 1.67 | 2.23 | <0.01% | 41.81% | 100% |
| 材质 + 筛选 mix | 1.79 | 2.50 | <0.01% | 38.01% | 75% |
| 材质 + 两个早期参考与筛选 twinMix | 1.60 | 2.18 | <0.01% | 44.52% | 100% |
| 材质 + 筛选 + 构图保护 frameGuard | 1.40 | 1.67 | 0.03% | 20.73% | 0% |

三个独立上下文各评一组。输入为匿名抽帧、局部裁图与 B37–38 的部分连续帧，没有看原速全片。[匿名映射与评审](../examples/fur/reviews.json)包含证据和局限。

1. 默认历史的材质组首选 recall6，次选 recall12。把干预起点提前到 B6 后，同一材质程序在片尾的原尺寸细带均约 1.11，等尺度复测才出现差异。不能把一个镜头的差异解读为普遍的最优预警时点。
2. 纯历史组首选固定的 salvage，构图优先时倾向 admit。short 的等尺度细带达 2.15，画面中出现规则波纹和放大。按质量筛选和局部过滤均未在所有维度胜出。
3. 联合组综合首选 mix，毛发首选 twinMix，全身构图以 frameGuard 最完整。mix 与 fixedMix 的历史选择只在 B6、B7、B8 三块上不同，B9–40 都是首块加最近一块，两个版本都出现了较自然的毛束和明显拉近。结果支持测试历史干扰和材质维护的互补性，尚不足以证明评分比固定短历史更有效。

这些分支间并非只差某一个潜在变量。新的前缀会改变后续姿态、光照、评分和编辑量。单次试验不能证明从哪一层开始产生误差，也不能断言真实物理崩坏被推迟了多少秒。

## 相关研究与边界

[Relax Forcing](https://arxiv.org/abs/2603.21366)讨论历史数量与放置方式对运动的影响。[SedimentKV](https://arxiv.org/abs/2612.04959)讨论中段 KV 的价值及错误传递。[Commit Forcing](https://arxiv.org/abs/2611.00937)分别组织提交和去噪所读的历史。[Reference Forcing](https://arxiv.org/abs/2611.21559)使用初始区域参考引导注意力并纠正缓存值。已有研究与本实验的操作空间重叠。这里要检验的是，基于外观和运动冲突调整历史准入，能否在等预算、匹配块数的固定策略上取得可重复增益。当前实验尚未完成跨样本证明。

## 复现与独立 Agent

沿用[材质环境](material.md)和已有的 work/beach0、diag 数据。运行目录保持为包含模型权重的目录，输出路径使用新目录。给两个独立上下文各自的 packet 目录，回复只读 JSON。先审核再执行。下面使用保存的回复复现 mix。

```bash
export PYTHONPATH="$PWD/videoedit:$PYTHONPATH"
E=videoedit/examples
python -m videoedit.material_packet work/beach0 diag 6 hist_request dog --mode history
python -m videoedit.material_packet work/beach0 diag 6 coat_request dog --mode memory
python -m videoedit.memory_plan "$E/beach.json" mix.json mix 6 dog \
  --history "$E/fur/historian.json" --material "$E/fur/recall.json"
python -m videoedit.render "$E/beach.json" work/mix --parent work/beach0 --plan mix.json --branch mix
python -m videoedit.render "$E/beach.json" work/frameGuard --parent work/mix \
  --plan "$E/fur/frame.json" --branch frameGuard
for n in mix frameGuard; do
  python -m videoedit.decode_metrics "work/$n" diag dog
  ln -s "$(realpath "work/$n")" "diag/$n"
  python -m videoedit.appearance_metrics diag "$n"
  python -m videoedit.texture_audit diag "$n"
  python -m videoedit.fur_audit diag "$n"
  python -m videoedit.scale_audit diag "$n"
done
python -m videoedit.fur_report diag analysis mix frameGuard
```

省去 --material 可测纯历史，省去 --history 可测默认上下文中的材质程序。--method 由主控选择。程序不在每个块另发一次模型请求。新模型需实现对应的缓存预填、位置索引、解码与写回；局部 KV 网格、主体区域、材质与色彩先验均需要重新标定。
