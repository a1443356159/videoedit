# 单轨主动纠错原型

[完整设计](method.md) · [开发实验](active-results.md) · [系统提示](../videoedit/prompts/active.md)

在 Self Forcing 四步推理的选定块暂停。干净 latent 解码后生成证据包，Agent 用 JSON 回复本块操作。仅 edit 可以修改当前预测。每块至多写入一次，剩余步骤按原噪声日程继续。模型的最终输出进入历史。没有同一块的多个扩散结果可供挑选。使用者需先准备[后端依赖与模型文件](adapters.md)，并安装项目的 pixels 依赖。

## 用文件接入独立 Agent

从已完成的同任务原片恢复前缀。以下例子以第 32 块为第一个检查点。把示例路径替换为项目中 examples 所在位置，模型运行目录保持不变。

```bash
python -m videoedit.active examples/turn.json work/active1 work/requests1 \
  --parent work/turn0 --blocks 32 33 34 --step 2 --timeout 300
```

1. 运行目录与请求目录都使用新路径。没有 parent 时从第 1 块按常规生成。parent 只贡献首个检查点以前的历史。任务、模型、种子和原提示必须匹配。支持 step 2 或 3。默认从 S2 开始，inspect 可以等到同块 S3 再作一次决定。
2. 等待 `work/requests1/b0032s2/READY`。只给新上下文这个包，先读 system.md、input.json，再按时间查看 contact.jpg、同去噪步的 anchors.jpg、统计和可选的 feedback.jpg。真实隔离须由调用方的访问控制保证。不要把父目录、基线未来、文件系统权限或旧的评审意见一起发给模型。
3. 将 JSON 回复先写到临时文件，完成后原子重命名为 `work/requests1/b0032s2.json`，与同名目录平级。只接受 action、evidence、preserve、prediction、program 五项。keep、unresolved 和 inspect 的程序留空。几何程序与调色程序见系统提示。返回根据视觉证据编写的受限表达式，解释器不会执行模型提供的 Python。
4. JSON 或语法校验失败可以从带 _retry 后缀的请求读取相同证据和 error.json，再修订一次。第二次仍无效、数值运算异常、空编辑或超时会中止该次运行并留下日志，防止把错误当成静默成功。每个请求有独立时限。原型只做语法和基本数值校验，未实现完整的几何安全检查。
5. 输出中每个受检查块有 decision 文件，另有原始预测、可选 draft、实际成片与 events.json。反馈图按最近两次已执行动作，分别列出 S 预测、D 目标、F 最终结果。亮度和色度统计来自缩小后的图板内容，仅供诊断。

用本地可信包装器可在命令末尾追加 `--command python /path/to/bridge.py`。包装器会收到请求目录作为最后一个参数，向标准输出写单个 JSON，诊断写到标准错误。包装器负责挑选图像和发给指定模型，可连接不同 VLM。不要把模型回复拼成命令。文件方式和命令方式共享校验器。尚未在多个原生视频后端验证。

## 在已有前缀上开发策略

```bash
python -m videoedit.observe work/turn0 32 2 work/prefix32
```

该命令只读此前块和本块指定步的预测。可以先让独立 Agent 在保存的预览上决策，再用实时请求逐一核对证据。不要把选定的检查点当作自主报警时间。已有完整渲染结果时仍需确认历史与当前预测一致，尤其当第一处编辑开始影响后续生成。

## 重放已记录的定向干预

```bash
python -m videoedit.render examples/turn.json work/replay3 \
  --parent work/turn0 --plan examples/active/turn_active.json --branch turn3
```

同样可重放 beach_active 的 color2、rally_active 的 car2。计划包含上游已执行动作，均相对于对应原片展开。重放用于复核执行路径，不会再次调用 Agent。硬件、模型和软件版本变化可能导致生成分化。分支标签、控制点以及评审对应关系见[开发实验](active-results.md)。
