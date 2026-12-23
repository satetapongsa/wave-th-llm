"""โมเดล GPT (decoder-only Transformer) เขียนเองด้วย PyTorch

โครงสร้างแบบ LLM สมัยใหม่:
- RMSNorm แทน LayerNorm
- RoPE (rotary position embedding) บอกตำแหน่ง token
- Causal self-attention (มองเห็นแค่ token ก่อนหน้า)
- SwiGLU feed-forward
- ผูก weight ของ embedding กับ output head (ประหยัดพารามิเตอร์)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


def rope_cache(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos = cos[None, None, :, :].to(x.dtype)
    sin = sin[None, None, :, :].to(x.dtype)
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd ต้องหารด้วย n_head ลงตัว"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            # ตอนสร้างข้อความ: ต่อ k, v กับของเดิม ไม่ต้องคำนวณใหม่ทั้งหมด
            if kv_cache.get("k") is not None:
                k = torch.cat([kv_cache["k"], k], dim=2)
                v = torch.cat([kv_cache["v"], v], dim=2)
            kv_cache["k"], kv_cache["v"] = k, v

        is_causal = T > 1
        if is_causal and k.size(2) != T:
            # มี cache และป้อนหลาย token พร้อมกัน: ทำ mask เอง
            Tk = k.size(2)
            mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(diagonal=Tk - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal, dropout_p=self.dropout if self.training else 0.0
            )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = 64 * ((hidden + 63) // 64)
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w3 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w2 = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin, kv_cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

        cos, sin = rope_cache(cfg.block_size, cfg.n_embd // cfg.n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # ชั้น projection ท้าย residual ให้ค่าเริ่มเล็กลง ช่วยให้เทรนเสถียร
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, kv_caches=None, start_pos: int = 0):
        B, T = idx.shape
        if start_pos + T > self.cfg.block_size:
            raise ValueError(f"ความยาว {start_pos + T} เกิน block_size {self.cfg.block_size}")
        cos = self.rope_cos[start_pos : start_pos + T]
        sin = self.rope_sin[start_pos : start_pos + T]

        x = self.drop(self.tok_emb(idx))
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, kv_caches[i] if kv_caches is not None else None)
        x = self.norm(x)

        if targets is None:
            return self.head(x[:, -1:, :]), None
        logits = self.head(x)
        # targets = -100 คือไม่คิด loss ตำแหน่งนั้น (ใช้ตอน fine-tune แชท)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def configure_optimizer(self, weight_decay: float, lr: float, device_type: str):
        decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=device_type == "cuda")

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.9,
        repetition_penalty: float = 1.1,
        stop_ids: set[int] | None = None,
    ):
        """สร้างข้อความทีละ token (yield ออกมาทีละตัว เพื่อแสดงผลแบบ streaming)"""
        self.eval()
        idx = idx[:, -self.cfg.block_size :]
        caches = [dict() for _ in self.blocks]
        logits, _ = self(idx, kv_caches=caches, start_pos=0)
        pos = idx.size(1)
        generated: list[int] = idx[0].tolist()

        for _ in range(max_new_tokens):
            logits_last = logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                prev = torch.tensor(sorted(set(generated[-64:])), device=idx.device)
                scores = logits_last[0, prev]
                logits_last[0, prev] = torch.where(
                    scores > 0, scores / repetition_penalty, scores * repetition_penalty
                )
            if temperature <= 0:
                next_id = int(logits_last.argmax(-1))
            else:
                logits_last = logits_last / temperature
                if top_k:
                    v, _ = torch.topk(logits_last, min(top_k, logits_last.size(-1)))
                    logits_last[logits_last < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits_last, dim=-1)
                if top_p and top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = sp.cumsum(-1)
                    sp[cum - sp > top_p] = 0
                    probs = torch.zeros_like(probs).scatter(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                next_id = int(torch.multinomial(probs, 1))

            if stop_ids and next_id in stop_ids:
                break
            if _is_looping(generated + [next_id]):
                break  # พูดวนซ้ำ หยุดก่อน
            yield next_id
            generated.append(next_id)
            if pos >= self.cfg.block_size:
                break  # บริบทเต็มแล้ว
            logits, _ = self(torch.tensor([[next_id]], device=idx.device), kv_caches=caches, start_pos=pos)
            pos += 1


def _is_looping(ids: list[int], max_n: int = 8, repeats: int = 3) -> bool:
    """จริงถ้าท้ายข้อความมีชุด token ยาว 1..max_n ซ้ำติดกันอย่างน้อย repeats ครั้ง (ยกเว้น token เดียวที่ซ้ำ 3 ครั้ง ต้องซ้ำ 6)"""
    for n in range(1, max_n + 1):
        need = 6 if n == 1 else repeats
        if len(ids) < n * need:
            continue
        tail = ids[-n:]
        if all(ids[-n * (k + 1) : len(ids) - n * k] == tail for k in range(need)):
            return True
    return False
