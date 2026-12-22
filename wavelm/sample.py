"""สร้างข้อความตัวอย่างระหว่างเทรน เพื่อดูด้วยตาว่าโมเดลเก่งขึ้นไหม"""

from __future__ import annotations

import torch

from .data import format_chat
from .tokenizer import ThaiTokenizer


def make_sampler(tok: ThaiTokenizer, prompts: list[str], chat: bool, max_new_tokens: int = 40):
    stop = {tok.token_id("<|end|>"), tok.token_id("<|endoftext|>")}
    counter = {"i": 0}

    def sample(model) -> str:
        prompt = prompts[counter["i"] % len(prompts)]
        counter["i"] += 1
        if chat:
            ids, _ = format_chat(tok, [{"role": "user", "content": prompt}], add_generation_prompt=True)
        else:
            ids = tok.encode(prompt, allow_special=False)
        device = next(model.parameters()).device
        x = torch.tensor([ids[-(model.cfg.block_size // 2) :]], device=device)
        out = list(model.generate(x, max_new_tokens, temperature=0, stop_ids=stop))
        text = tok.decode(out, skip_special=True).replace("\n", " ")
        return f"{prompt} → {text}" if chat else prompt + text

    return sample
