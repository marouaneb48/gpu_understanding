"""A decoder-only Transformer, small enough to study on a laptop GPU.

Read this file from top to bottom. Shape names used throughout:
B = batch size, T = sequence length, C = model width, H = attention heads.
There is no tokenizer download, pretrained checkpoint, or training framework.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 128
    max_seq_len: int = 256
    width: int = 128
    heads: int = 4
    layers: int = 2
    attention: str = "manual"  # "manual" exposes the math; "sdpa" lets PyTorch choose kernels.
    checkpoint_blocks: bool = False

    def __post_init__(self):
        for name in ("vocab_size", "max_seq_len", "width", "heads", "layers"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.attention not in ("manual", "sdpa"):
            raise ValueError("attention must be 'manual' or 'sdpa'")


# Each layer can remember its past keys and values during generation.
KVCache = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.width // config.heads
        self.implementation = config.attention
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.output = nn.Linear(config.width, config.width)

    def forward(self, x, past: KVCache | None = None, use_cache=False):
        batch, length, width = x.shape
        query, key, value = self.qkv(x).chunk(3, dim=-1)

        # [B, T, C] -> [B, H, T, C/H]; each head attends independently.
        query = query.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

        past_length = 0 if past is None else past[0].shape[2]
        if past is not None:
            # Concatenation is easy to understand but copies the cache each step.
            # Production serving systems usually use preallocated or paged storage.
            key = torch.cat((past[0], key), dim=2)
            value = torch.cat((past[1], value), dim=2)

        if self.implementation == "sdpa" and past is None:
            attended = F.scaled_dot_product_attention(
                query, key, value, is_causal=True, dropout_p=0.0
            )
        else:
            # Query positions include the cached prefix. This also handles a
            # multi-token chunk after a cache, not only single-token decoding.
            query_positions = torch.arange(length, device=x.device) + past_length
            key_positions = torch.arange(key.shape[2], device=x.device)
            allowed = key_positions[None, :] <= query_positions[:, None]
            if self.implementation == "sdpa":
                attended = F.scaled_dot_product_attention(
                    query, key, value, attn_mask=allowed, dropout_p=0.0
                )
            else:
                scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
                scores = scores.masked_fill(~allowed, float("-inf"))
                # FP32 softmax improves stability in our transparent implementation.
                probabilities = F.softmax(scores.float(), dim=-1).to(query.dtype)
                attended = probabilities @ value

        # Put the heads back together: [B, H, T, C/H] -> [B, T, C].
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        present = (key, value) if use_cache else None
        return self.output(attended), present


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.width)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(
            nn.Linear(config.width, 4 * config.width),
            nn.GELU(),
            nn.Linear(4 * config.width, config.width),
        )

    def forward(self, x, past=None, use_cache=False):
        attended, present = self.attention(self.attention_norm(x), past, use_cache)
        x = x + attended                 # Residual path keeps information flowing.
        x = x + self.mlp(self.mlp_norm(x))
        return x, present

    def forward_hidden(self, x):
        """Checkpointing needs only hidden states, not an inference cache."""
        return self(x)[0]


class TinyTransformer(nn.Module):
    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.width)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.layers))
        self.final_norm = nn.LayerNorm(config.width)
        self.lm_head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.apply(self._initialize)
        # Weight tying: input embeddings and output vocabulary share one parameter.
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, token_ids, cache: list[KVCache] | None = None, use_cache=False):
        if token_ids.ndim != 2 or token_ids.shape[1] == 0:
            raise ValueError("token_ids must have shape [batch, nonempty sequence]")
        if cache is not None and len(cache) != self.config.layers:
            raise ValueError("The cache must contain one (key, value) pair per layer")
        if self.training and (use_cache or cache is not None):
            raise ValueError("KV caching is an inference experiment: call model.eval() first")
        offset = 0 if cache is None else cache[0][0].shape[2]
        length = token_ids.shape[1]
        if offset + length > self.config.max_seq_len:
            raise ValueError("Sequence plus cached prefix exceeds max_seq_len")

        positions = torch.arange(offset, offset + length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        new_cache = []
        for layer_index, block in enumerate(self.blocks):
            past = None if cache is None else cache[layer_index]
            if self.config.checkpoint_blocks and self.training and torch.is_grad_enabled():
                # Save fewer activations; recompute this block during backward.
                hidden = checkpoint(block.forward_hidden, hidden, use_reentrant=False)
                present = None
            else:
                hidden, present = block(hidden, past, use_cache)
            if use_cache:
                new_cache.append(present)
        logits = self.lm_head(self.final_norm(hidden))  # [B, T, vocabulary]
        return logits, new_cache if use_cache else None

    @property
    def parameter_count(self):
        # parameters() counts the tied weight once.
        return sum(parameter.numel() for parameter in self.parameters())
