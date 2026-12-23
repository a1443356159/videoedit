"""Small, single-worker Qwen3-VL agent server for a local research GPU."""

import argparse
import base64
import json
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO

from PIL import Image


def decode_messages(doc):
    messages = doc["messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Expected a system message and one user request")
    system, user = messages
    if (
        system["role"] != "system"
        or user["role"] != "user"
        or not isinstance(system["content"], str)
        or not isinstance(user["content"], list)
    ):
        raise ValueError("Invalid message format")
    parts = []
    pixels = 0
    text_length = len(system["content"])
    for part in user["content"]:
        if part["type"] == "text" and isinstance(part["text"], str):
            text_length += len(part["text"])
            parts.append({"type": "text", "text": part["text"]})
        elif part["type"] == "image_url":
            prefix, _, data = part["image_url"]["url"].partition(",")
            if prefix != "data:image/jpeg;base64":
                raise ValueError("Only inline JPEG panels are supported")
            with Image.open(
                BytesIO(base64.b64decode(data, validate=True)), formats=["JPEG"]
            ) as img:
                pixels += img.width * img.height
                if pixels > 20_000_000:
                    raise ValueError("Reduce the number or resolution of panels")
                parts.append({"type": "image", "image": img.convert("RGB")})
        else:
            raise ValueError("Unexpected content")
    # A new shot starts with just the user's text. Vision turns add JPEG panels.
    if not any(p["type"] == "text" and p["text"].strip() for p in parts) or text_length > 48000:
        raise ValueError("Need a concise user request")
    return [
        {"role": "system", "content": [{"type": "text", "text": system["content"]}]},
        {"role": "user", "content": parts},
    ]


def chunk_experts(forward, chunk_size=512):
    """Keep full attention. Evaluate the tokenwise expert MLP in bounded pieces."""

    def split(hidden_states, routing_weights, router_indices):
        if hidden_states.shape[0] != 1 or hidden_states.shape[1] <= chunk_size:
            return forward(hidden_states, routing_weights, router_indices)
        import torch

        pieces = []
        for i in range(0, hidden_states.shape[1], chunk_size):
            sl = slice(i, i + chunk_size)
            pieces.append(forward(hidden_states[:, sl], routing_weights[sl], router_indices[sl]))
        return torch.cat(pieces, dim=1)

    return split


def load_model(weights):
    import torch
    from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
        weights,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()

    # Transformers 4.57.3 materializes every expert's output at prefill.
    # This worker uses one sequence, so routing tensors have one row per token.
    count = 0
    for layer in model.modules():
        if type(layer).__name__ == "Qwen3VLMoeTextExperts":
            layer.forward = chunk_experts(layer.forward)
            count += 1
    print(f"Chunked {count} expert layers", flush=True)

    @torch.inference_mode()
    def answer(messages, limit):
        batch = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        prefix = batch.input_ids.shape[-1]
        if prefix + limit > 24576:
            raise ValueError("Reduce the context or output budget")
        outputs = model.generate(**batch, max_new_tokens=limit, do_sample=False, use_cache=True)
        generated = outputs[:, prefix:]
        return (
            processor.batch_decode(generated, skip_special_tokens=True)[0],
            prefix,
            generated.shape[-1],
        )

    return answer


def handler(answer, key, model_id):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def respond(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, {"ready": True, "model": model_id})
            else:
                self.respond(404, {})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self.respond(404, {})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 32000000:
                    return self.respond(413, {"error": "Bad request length"})
                body = self.rfile.read(n)
                if not secrets.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + key
                ):
                    return self.respond(401, {"error": "Authentication required"})
                doc = json.loads(body)
                if doc.get("model") != model_id or doc.get("stream"):
                    raise ValueError("Unknown model or unsupported streaming")
                limit = doc.get("max_tokens", 1024)
                if type(limit) != int or not 1 <= limit <= 4096:
                    raise ValueError("Token limit out of range")
                messages = decode_messages(doc)
                start = time.monotonic()
                result, pre, post = answer(messages, limit)
            except (KeyError, TypeError, ValueError, AttributeError, OSError) as e:
                return self.respond(400, {"error": str(e)[:240]})
            except (RuntimeError, MemoryError, IndexError):
                import traceback

                traceback.print_exc()
                return self.respond(500, {"error": "Inference error"})
            print(f"input={pre} output={post} seconds={time.monotonic() - start:.1f}", flush=True)
            self.respond(
                200,
                {
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result},
                            "finish_reason": "length" if post == limit else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": pre,
                        "completion_tokens": post,
                        "total_tokens": pre + post,
                    },
                },
            )

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("--model", default="Qwen3-VL-30B-A3B-Instruct")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--env", default="VIDEOEDIT_KEY")
    args = parser.parse_args()
    key = os.environ[args.env]
    if len(key) < 16 or not key.isascii():
        parser.error("Provide a fresh random ASCII key of at least 16 characters")
    with HTTPServer(
        ("127.0.0.1", args.port), handler(load_model(args.weights), key, args.model)
    ) as server:
        print("Ready on loopback", args.port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
