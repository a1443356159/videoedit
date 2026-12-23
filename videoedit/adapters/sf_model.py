"""Inference adapter for guandeh17/Self-Forcing at 33593df3, Wan 1.3B DMD EMA.

No changes to the checkout. All latent tensors use [1, time, 16, 60, 104].
Run from the directory containing Self-Forcing/, wan_models/ and checkpoints/.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path("Self-Forcing").resolve()))
from utils.scheduler import FlowMatchScheduler
from utils.wan_wrapper import WanVAEWrapper
from wan.modules import model as wan_model
from wan.modules.attention import attention
from wan.modules.causal_model import CausalWanModel
from wan.modules.t5 import umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer

WAN = Path("wan_models/Wan2.1-T2V-1.3B")
CKPT = Path("checkpoints/self_forcing_dmd.pt")
DT = torch.bfloat16
F = 3
TOKENS = 1560
LENGTH = 21
# The T2V code uses unpadded, dense cross attention with context_lens=None.
# The upstream attention wrapper selects SDPA if flash-attn is unavailable.
wan_model.flash_attention = attention


def encode_prompts(prompts):
    enc = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=DT, device="meta")
    params = torch.load(
        WAN / "models_t5_umt5-xxl-enc-bf16.pth", map_location="cpu", weights_only=True
    )
    enc.load_state_dict(params, strict=True, assign=True)
    del params
    enc.eval().requires_grad_(False).to("cuda", DT)
    tok = HuggingfaceTokenizer(name=str(WAN / "google/umt5-xxl"), seq_len=512, clean="whitespace")
    ids, mask = tok(list(prompts.values()), return_mask=True, add_special_tokens=True)
    features = enc(ids.cuda(), mask.cuda())
    features[mask.cuda() == 0] = 0
    return dict(zip(prompts, features.split(1)))


def load_net():
    config = json.loads((WAN / "config.json").read_text())
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    net = CausalWanModel(**config, local_attn_size=LENGTH, sink_size=0)
    net.num_frame_per_block = F
    state = torch.load(CKPT, map_location="cpu", weights_only=True)["generator_ema"]
    net.load_state_dict({k.removeprefix("model."): v for k, v in state.items()}, strict=True)
    return net.eval().requires_grad_(False).to("cuda", DT)


class Rollout:
    def __init__(self, net, condition, seed):
        self.net, self.condition, self.seed = net, condition, seed
        self.sched = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        self.sched.set_timesteps(1000, training=True)
        self.ts = self.sched.timesteps[[0, 250, 500, 750]].tolist()
        shape = (1, LENGTH * TOKENS, 12, 128)
        kv = lambda: torch.zeros(shape, dtype=DT, device="cuda")
        index = lambda: torch.zeros(1, dtype=torch.long, device="cuda")
        self.kv = [
            {"k": kv(), "v": kv(), "global_end_index": index(), "local_end_index": index()}
            for _ in net.blocks
        ]
        self.cross = [{"is_init": False} for _ in net.blocks]

    def noise(self, i, j):
        # Per-block streams are unaffected by editing, replay, VAE or RNG consumption.
        g = torch.Generator(device="cuda").manual_seed(self.seed * 100000 + 8 * i + j)
        return torch.randn((1, F, 16, 60, 104), dtype=DT, device="cuda", generator=g)

    def predict(self, x, t, i):
        time = torch.full((1, F), t, device="cuda", dtype=torch.float32)
        v = self.net(
            x.transpose(1, 2),
            t=time,
            context=self.condition,
            seq_len=32760,
            kv_cache=self.kv,
            crossattn_cache=self.cross,
            current_start=i * F * TOKENS,
        ).transpose(1, 2)
        if t == 0:
            return
        k = (self.sched.timesteps - t).abs().argmin()
        s = self.sched.sigmas[k].to("cuda", torch.float64)
        return (x.double() - s * v.double()).to(DT)

    def sample(self, i, hook=None, noise_index=None, refine=None):
        stream = i if noise_index is None else noise_index
        x = self.noise(stream, 0)
        for j, t in enumerate(self.ts):
            clean = self.predict(x, t, i)
            if refine is not None:
                clean = refine(j + 1, x, t, clean)
            if hook is not None:
                clean = hook(j + 1, clean)
            if j < 3:
                flat = clean.flatten(0, 1)
                next_t = torch.full((F,), self.ts[j + 1], device="cuda")
                x = self.sched.add_noise(flat, self.noise(stream, j + 1).flatten(0, 1), next_t)
                x = x.unflatten(0, (1, F))
        return clean

    def commit(self, i, clean):
        # One clean pass at the SAME offsets overwrites all provisional keys & values.
        self.predict(clean, 0, i)
        assert self.kv[-1]["global_end_index"].item() == (i + 1) * F * TOKENS


def load_vae():
    return WanVAEWrapper().to("cuda", DT).eval().requires_grad_(False)


def decode(vae, z):
    # [time, H, W, RGB], float in [0, 1]
    x = vae.decode_to_pixel(z, use_cache=False)[0].permute(0, 2, 3, 1)
    return (x + 1) * 0.5


def encode(vae, x):
    y = (2 * x - 1).permute(3, 0, 1, 2).unsqueeze(0).to(DT)
    return vae.encode_to_latent(y)
