from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from llm_from_scratch.model_config import GPTConfig


# ---------------------------------------------------------------------------
# Causal Self-Attention
# ---------------------------------------------------------------------------
# This is the core of every transformer block.
#
# What it does:
#   Every token looks at every previous token (and itself) and decides how
#   much to "attend" to each one. The result is a weighted mix of value
#   vectors, where the weights come from query-key dot products.
#
# "Causal" means a token at position t cannot see positions t+1, t+2, ...
# We enforce this by filling future positions with -inf before softmax, so
# they get 0 attention weight.
#
# "Multi-head" means we do this n_heads times in parallel with smaller
# head_dim = d_model / n_heads. Each head can learn a different pattern.
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()

        # Separate Q, K, V projections kept explicit for readability.
        # (Many implementations fuse these into one linear for speed, but
        # separate projections make the data-flow obvious when learning.)
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)

        # Output projection recombines all head outputs back to d_model.
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.use_bias)

        self.n_heads = config.n_heads
        self.head_dim = config.head_dim

        # Scale factor: prevents dot products from growing too large before softmax.
        # Without this, large dot products → near-zero gradients through softmax.
        self.scale = config.head_dim ** -0.5

        # Causal mask as a non-parameter buffer.
        # Shape (max_seq_len, max_seq_len). True means "cannot attend here".
        # triu(diagonal=1) fills the upper triangle excluding the diagonal,
        # which blocks each position from attending to future positions.
        seq = config.max_seq_len
        mask = torch.ones(seq, seq, dtype=torch.bool).triu(diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape  # batch, sequence length, d_model

        q = self.q_proj(x)  # (B, T, d_model)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape to (B, n_heads, T, head_dim) so each head operates independently.
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention scores: (B, n_heads, T, T)
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Apply causal mask: future positions become -inf so softmax makes them 0.
        attn = attn.masked_fill(self.causal_mask[:T, :T], float("-inf"))

        # Softmax over the last dimension turns scores into attention weights.
        attn = F.softmax(attn, dim=-1)

        # Weighted mix of value vectors: (B, n_heads, T, head_dim)
        out = attn @ v

        # Merge heads back: (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Feed-Forward MLP (Position-wise)
# ---------------------------------------------------------------------------
# Applied independently to each position after attention.
#
# What it does:
#   Two linear layers with a GELU non-linearity between them.
#   The hidden layer is wider than d_model (here 4x = ffn_hidden_size).
#   This is where most "knowledge storage" capacity lives in a transformer.
#
# GELU (Gaussian Error Linear Unit) is the standard non-linearity for
# GPT-style models. It is smoother than ReLU and trains better in practice.
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.up_proj = nn.Linear(config.d_model, config.ffn_hidden_size, bias=config.use_bias)
        self.down_proj = nn.Linear(config.ffn_hidden_size, config.d_model, bias=config.use_bias)

    def forward(self, x: Tensor) -> Tensor:
        # approximate="tanh" is a fast approximation of exact GELU.
        # It is the version used in GPT-2 and many downstream models.
        return self.down_proj(F.gelu(self.up_proj(x), approximate="tanh"))


# ---------------------------------------------------------------------------
# Transformer Block (Pre-Norm)
# ---------------------------------------------------------------------------
# One complete transformer layer = attention + MLP, each wrapped in a
# residual connection with LayerNorm applied before (not after) each sub-layer.
#
# Pre-norm vs post-norm:
#   Original "Attention is All You Need" used post-norm (LN after residual).
#   Almost all modern large models use pre-norm (LN before sub-layer).
#   Pre-norm makes gradient flow more stable and training less sensitive
#   to learning rate, which matters a lot when training from scratch.
#
# Residual connections (x = x + sub_layer(LN(x))) are critical.
# They allow gradients to flow directly backwards through the network,
# which is why deep transformers can be trained at all.
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.mlp = MLP(config)

    def forward(self, x: Tensor) -> Tensor:
        # Pre-norm attention with residual.
        x = x + self.attn(self.ln_1(x))
        # Pre-norm MLP with residual.
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------
# GPT: Full Decoder-Only Language Model
# ---------------------------------------------------------------------------
# Assembles token embeddings, position embeddings, transformer blocks,
# a final LayerNorm, and an LM head that predicts the next token.
#
# Input:  token IDs of shape (batch, sequence_length)
# Output: logits of shape (batch, sequence_length, vocab_size)
#
# The logit at position t predicts which token comes at position t+1.
# During training, cross-entropy is computed between these logits and
# the actual ground-truth tokens shifted by one position.
# ---------------------------------------------------------------------------

class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        # Token embeddings: each of the vocab_size tokens gets a d_model vector.
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        # Positional embeddings: each position 0..max_seq_len-1 gets a d_model vector.
        # These are learned, not fixed sinusoidal. The model learns which positions
        # matter rather than having it hard-coded.
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)

        # Stack of identical transformer blocks.
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )

        # Final LayerNorm before the output projection.
        self.ln_f = nn.LayerNorm(config.d_model)

        # LM head: projects d_model → vocab_size to produce token logits.
        # When tie_word_embeddings=True the head weight is shared with token_emb.
        # Sharing reduces parameters and often improves small-model quality because
        # the model is forced to use consistent token representations.
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        # GPT-2-style weight initialization.
        # Most weights use a small normal distribution (std=0.02).
        # Output projections that feed into residual streams are scaled down
        # by 1/sqrt(2 * n_layers) so the residual accumulation does not grow
        # too large at initialization depth.
        std = 0.02
        residual_scale = std / math.sqrt(2 * self.config.n_layers)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "out_proj" in name or "down_proj" in name:
                    nn.init.normal_(module.weight, mean=0.0, std=residual_scale)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(self, input_ids: Tensor) -> Tensor:
        B, T = input_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"
        )

        # Build position indices for this batch.
        positions = torch.arange(T, device=input_ids.device)

        # Token + position embeddings are summed.
        # Shape: (B, T, d_model)
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        # Pass through all transformer blocks.
        for block in self.blocks:
            x = block(x)

        # Final norm and projection to vocabulary.
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        return logits

    def num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
