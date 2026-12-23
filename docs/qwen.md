# 用独立的 Qwen3-VL 进程做规划或审片

新版[文生视频入口](generator.md)可以直接连接此服务。第一轮支持纯文本规划，后续轮次附带按时间排列的 JPEG 图。服务端读取 `VIDEOEDIT_KEY`，生成客户端使用相同值的 `VIDEOEDIT_API_KEY`。

参考服务在本机环回地址提供 `GET /health` 和 `POST /v1/chat/completions`。它串行处理非流式的两条消息，按请求重新构造上下文，贪心解码。只接受内嵌 JPEG，不抓取 URL。它是实验用服务，支持本文客户端所需的请求子集。不要直接对公网开放。

在有兼容 CUDA 和 PyTorch 的环境中安装 `python -m pip install -e ".[qwen]"`。准备 [Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) 的完整本地模型目录。包含权重分片、索引、分词器和多模态预处理器。推理使用 BF16、SDPA 和 Accelerate 的自动设备映射。模型的活跃参数量不代表显存需求，全部专家权重都要装载。

在规划与验收已打包时，可以一次加载模型处理多个独立请求。脚本生成临时密钥，退出时终止自己拉起的服务。

```bash
bash examples/serve_and_test.sh /models/Qwen3-VL-30B-A3B-Instruct \
    work/plan work/plan.json work/review work/review.json
```

若要常驻服务供后续回退使用，可以在同一 shell 内设置环境后启动。

```bash
export VIDEOEDIT_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export NO_PROXY="127.0.0.1,localhost"
python -m videoedit.server /models/Qwen3-VL-30B-A3B-Instruct --port 8765 &
server=$!
curl -fsS http://127.0.0.1:8765/health
# 等待 ready 为 true 后再运行以下命令
python -m videoedit agent work/plan work/qwen.json --model Qwen3-VL-30B-A3B-Instruct \
    --env VIDEOEDIT_KEY --url http://127.0.0.1:8765/v1
kill "$server"
```

规划和渲染分别使用独立的资源。若服务占用了全部 GPU，就先完成计划、关闭服务再渲染，然后重新打包盲评。生成器与服务可以使用不同的 Python 环境。已有 vLLM、SGLang 或其他 OpenAI 兼容视觉服务时，可以直接配置其地址和模型名。

## 显存与长图板

本次使用两张 40 GB A100。第一次读入整组图像时，Transformers 4.57.3 在 MoE 专家输出张量处超出显存。参考服务对该版本的 Qwen3VLMoeTextExperts 层按 512 个 token 拆分前向计算，保留完整自注意力上下文。只为单序列请求启用。小型同类专家层的 1029 token 对照在 CPU float32 上最大绝对误差为 0。实际 BF16 推理仍可能存在舍入差异。更换依赖版本时需要复核专家层接口。

## 实测行为

实际在同一台计算节点运行本仓库的服务和 HTTP 客户端。每个请求都是一条系统消息加一条含有任务信息和图板的用户消息。脚本结束后释放 GPU，服务没有对外开放。图板是 Self Forcing 生成的真实视频预测和成片。

| 请求 | 实际表现 | 处理 |
| --- | --- | --- |
| 常规分支规划 | 首次输出用了未定义的 u、v 变量，重试后给出 [keep](qwen-trial/qplan.json)，把出画判断为顺利掉头 | 不采用，保留原始失败证据 |
| 指定步骤的多层 JSON | 两次缺少闭合符号 | 新增六字段受控试验协议 |
| 第一次简版请求 | [模型输出](qwen-trial/qcompact.source.json) 的坐标只有时间和常数，所有位置从同一像素采样 | 早期版本已实际跑过，B31 的即时 RGB 平均变化为 42.65。现在要求空间变量并检查维度塌缩 |
| 受控复试 | 提供了[起跑方向和出画观察](qwen-trial/qfix-input.json)，模型输出[六字段计划](qwen-trial/qfixplan.source.json) | 展开为 [B25–34 第 3 步编辑](../examples/rounds/turnq.json)，由渲染器重跑完整后缀 |
| 盲评 | [分开图板](reviews/qcompare.json)和[同步并排](reviews/qpaired.json)都选了原片，对两版都给五项满分。并排评语只改了候选字母，还将块号误写为 F34、F36 | 原始回复中的 accept 不等于系统放行。更新后 decide 会把同文证据、无效帧号退回 provisional |

第二次简版规划在本次机器上的输入为 5036 token，输出为 177 token，计时 16.3 秒，不含装载模型和重新渲染。该次使用已知错误信息，适合评估按观察执行编辑的能力，不能据此声称自动预警成功。

复现时在模型工作目录运行以下命令。输入基线的准备见 [模型适配](adapters.md)。若只想重放原始方案，直接使用存档计划。Qwen 的程序在来源坐标中减去偏移，倾向于将画面向右推。主控额外构建了[反号对照](../examples/rounds/turns.json)，仅改变水平位移符号。两组都保持 91388 和基础提示词。

```bash
python -m videoedit.render videoedit/examples/turn.json work/qgood1 \
  --parent work/turn0 --plan videoedit/examples/rounds/turnq.json --branch trial
python -m videoedit.render videoedit/examples/turn.json work/qsign \
  --parent work/turn0 --plan videoedit/examples/rounds/turns.json --branch sign_control
```

## 失败处理

* 每次请求都有尺寸限制。先用 `--per 3 --rows 8 --width 176` 看全程，把逐帧图限定在真正有风险的块。评审包中的候选越多，图像预算消耗越大。
* 结构校验失败时，客户端写入 `*.attemptN.json`，只将校验错误带入下一次独立请求。默认重试一次。计划必须通过本地校验，禁止把模型回复直接交给 shell。
* 当规划结果为 inspect 时，按 focus 和可选的 crop 补包再发新请求。自动 loop 已处理这一轮细查。若是 keep，请保留原始版本并送审。
* 评审给出 retry 或 uncertain 时，保存失败证据。服务健康、计划合法、像素发生了变化和成片合格是四件需要分别验证的事。
