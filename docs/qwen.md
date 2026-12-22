# 用独立的 Qwen3-VL 进程做规划或审片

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

## 失败处理

* 每次请求都有尺寸限制。先用 `--per 3 --rows 8 --width 176` 看全程，把逐帧图限定在真正有风险的块。评审包中的候选越多，图像预算消耗越大。
* 结构校验失败时，客户端写入 `*.attemptN.json`，只将校验错误带入下一次独立请求。默认重试一次。计划必须通过本地校验，禁止把模型回复直接交给 shell。
* 当规划结果为 inspect 时，按 focus 和可选的 crop 补包再发新请求。自动 loop 已处理这一轮细查。若是 keep，请保留原始版本并送审。
* 评审给出 retry 或 uncertain 时，保存失败证据。服务健康、计划合法、像素发生了变化和成片合格是四件需要分别验证的事。
