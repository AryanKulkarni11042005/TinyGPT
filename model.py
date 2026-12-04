"""
TinyGPT model: decoder-only transformer with an optional KV cache for generation.

State-dict keys match the training notebook (03_gpt-scaled.ipynb), so model/gpt_best.pt loads directly.
"""
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 4096
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.0


class Head(nn.Module):
    def __init__(self, cfg: GPTConfig, head_size: int):
        super().__init__()
        self.key   = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False)
        # persistent=False: the mask is rebuilt on init, not stored in saved weights
        self.register_buffer("tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size)), persistent=False)
        self.dropout = nn.Dropout(cfg.dropout)
        self.k_cache = None
        self.v_cache = None

    def forward(self, x, use_cache=False):
        k = self.key(x)                                           # (B, T_new, hs)
        q = self.query(x)                                         # (B, T_new, hs)
        v = self.value(x)                                         # (B, T_new, hs)

        if use_cache:
            if self.k_cache is not None:                          # decode: append new k, v
                k = torch.cat([self.k_cache, k], dim=1)           # (B, T_total, hs)
                v = torch.cat([self.v_cache, v], dim=1)
            self.k_cache, self.v_cache = k, v

        T_q, T_k = q.shape[1], k.shape[1]
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5       # (B, T_q, T_k)
        if T_q > 1:                                               # prefill / no cache: causal mask
            wei = wei.masked_fill(self.tril[:T_q, :T_k] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ v                                            # (B, T_q, hs)


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList(Head(cfg, head_size) for _ in range(cfg.n_head))
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, use_cache=False):
        out = torch.cat([h(x, use_cache) for h in self.heads], dim=-1)   # (B, T, C)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.sa   = MultiHeadAttention(cfg)
        self.ffwd = FeedForward(cfg)
        self.ln1  = nn.LayerNorm(cfg.n_embd)
        self.ln2  = nn.LayerNorm(cfg.n_embd)

    def forward(self, x, use_cache=False):
        x = x + self.sa(self.ln1(x), use_cache)
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding_table      = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.positional_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks  = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f    = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.token_embedding_table.weight = self.lm_head.weight    # weight tying

    def reset_cache(self):
        for block in self.blocks:
            for h in block.sa.heads:
                h.k_cache = None
                h.v_cache = None

    def forward(self, idx, targets=None, use_cache=False, start_pos=0):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                  # (B, T, C)
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = tok_emb + self.positional_embedding_table(pos)                         # (B, T, C)
        for block in self.blocks:
            x = block(x, use_cache)
        logits = self.lm_head(self.ln_f(x))                                        # (B, T, V)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss

    @staticmethod
    def _next_token(logits, greedy, temperature=1.0):
        if greedy:
            return logits.argmax(dim=-1, keepdim=True)
        probs = F.softmax(logits.float() / temperature, dim=-1)
        return torch.multinomial(probs, 1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, greedy=False, temperature=1.0):
        """Baseline: re-runs the whole sequence every step (no cache)."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            idx = torch.cat([idx, self._next_token(logits[:, -1, :], greedy, temperature)], dim=1)
        return idx

    @torch.no_grad()
    def generate_kv(self, idx, max_new_tokens, greedy=False, temperature=1.0):
        """Prefill the prompt once, then feed only the newest token each step."""
        assert idx.shape[1] + max_new_tokens <= self.cfg.block_size, \
            f"prompt + new tokens must be <= block_size ({self.cfg.block_size})"
        self.reset_cache()
        logits, _ = self(idx, use_cache=True, start_pos=0)                          # prefill
        for i in range(max_new_tokens):
            next_id = self._next_token(logits[:, -1, :], greedy, temperature)
            idx = torch.cat([idx, next_id], dim=1)
            if i < max_new_tokens - 1:
                logits, _ = self(next_id, use_cache=True, start_pos=idx.shape[1] - 1)  # decode
        self.reset_cache()
        return idx


def _clean_state_dict(state):
    # older checkpoints stored the causal mask; it is rebuilt on init now
    return {k: v for k, v in state.items() if not k.endswith(".tril")}


def load_model(path, device="cpu"):
    """Load either the training checkpoint (gpt_best.pt) or a weights-only export."""
    ckpt = torch.load(path, map_location=device)
    cfg = GPTConfig(**{**ckpt["config"], "dropout": 0.0})
    model = GPTLanguageModel(cfg)
    state = ckpt["model"] if "model" in ckpt else ckpt["state_dict"]
    model.load_state_dict(_clean_state_dict(state))
    return model.to(device).eval(), cfg


def save_weights(model, path):
    """Weights + config only (no optimizer state) -- what you ship to an app."""
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict()}, path)
