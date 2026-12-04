"""
Weight-only INT8 quantization, symmetric, per output channel (one scale per row of W).

    scale_row = max(|W_row|) / 127
    W_int8    = round(W / scale_row)            in [-127, 127]
    W_approx  = W_int8 * scale_row              (dequantized on the fly in forward)

Weights are stored as int8 (1 byte instead of 4), and turned back into floats at matmul time.
That saves memory; it does not use int8 matmul kernels, so it is not expected to be faster.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import GPTConfig, GPTLanguageModel


class Int8Linear(nn.Module):
    def __init__(self, weight_int8, scale, bias):
        super().__init__()
        self.register_buffer("weight_int8", weight_int8)   # (out, in)  int8
        self.register_buffer("scale", scale)               # (out, 1)   float32
        self.register_buffer("bias", bias)                 # (out,) or None
        self.out_features, self.in_features = weight_int8.shape

    @classmethod
    def from_linear(cls, linear: nn.Linear):
        w = linear.weight.detach().float()                               # (out, in)
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0  # (out, 1): one scale per row
        w_int8 = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        bias = linear.bias.detach().clone() if linear.bias is not None else None
        return cls(w_int8, scale, bias)

    def dequantize(self, dtype=torch.float32):
        return self.weight_int8.to(dtype) * self.scale.to(dtype)        # (out, in)

    def forward(self, x):
        w = self.dequantize(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, int8 per-channel"


def quantize_model(model: nn.Module, skip=("lm_head",), inplace=False):
    """Replace every nn.Linear (except names in `skip`) with Int8Linear.

    lm_head is skipped: it is tied to the token embedding, so quantizing it would
    also change the embedding table, and both ends of the model are the most sensitive.
    """
    if not inplace:
        model = copy.deepcopy(model)
    replaced = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child_name not in skip:
                setattr(parent, child_name, Int8Linear.from_linear(child))
                replaced.append(f"{parent_name}.{child_name}" if parent_name else child_name)
    return model, replaced


def weight_bytes(model: nn.Module):
    """Bytes of all weights (parameters + int8 buffers); shared tensors counted once, masks excluded."""
    seen, total = set(), 0
    tensors = list(model.named_parameters()) + list(model.named_buffers())
    for name, t in tensors:
        if name.endswith("tril") or t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total


def save_int8(model, path):
    from dataclasses import asdict
    torch.save({"config": asdict(model.cfg), "state_dict": model.state_dict(), "quantized": "int8"}, path)


def load_int8(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    model, _ = quantize_model(GPTLanguageModel(cfg), inplace=True)   # build the int8 structure
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg
