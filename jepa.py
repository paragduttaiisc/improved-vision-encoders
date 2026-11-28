"""JEPA objective: predict latent features of masked patches, not pixels.

I-JEPA style (Assran et al. 2023) with data2vec 2.0's multi-mask trick:

- Context encoder: the usual `Encoder`, run with gradients on a small set of
  visible context tokens (default 25%, like MAE).
- Target encoder: an EMA copy of the context encoder, run without gradients
  on the full image. Its layer-normed outputs at the masked positions are the
  regression targets. Its mean-pooled output also feeds the online linear
  probe for free (MAE needs an extra full-image forward for that).
- Predictor: a narrow transformer (same size as the MAE pixel decoder) that
  sees the context latents plus a mask token at every target position and
  regresses the target features. There is no pixel decoder.
- Masking: inverse block masking. Context tokens come from a few random
  rectangular blocks, so most targets are far from any visible token and
  have to be inferred semantically; all remaining tokens are targets.
  Token counts are fixed (static shapes for torch.compile).
- `n_masks` > 1 encodes several independently masked context views per
  image against one target-encoder pass (data2vec 2.0), so the expensive
  full-image forward is shared.
"""

import argparse
import math

import torch
import torch.nn.functional as F
from torch import nn

from model import BaseModel


class Predictor(BaseModel):
    """Narrow transformer: context latents + mask tokens -> target latents.

    Uses the decoder size flags (--decoder_n_embed/heads/layers), so it costs
    the same as the MAE pixel decoder. It only processes the context and
    target tokens (n_ctx + n_tgt), not the full grid.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(
            args.decoder_n_embed, args.decoder_n_heads, 1, 1,
            args.decoder_n_layers, args.token_mixer, "SqReLU", args.dropout)
        num_patches = (args.image_size // args.patch_size) ** 2
        self.n_embed = args.decoder_n_embed
        self.embed = nn.Linear(args.n_embed, args.decoder_n_embed)
        self.mask_token = nn.Parameter(torch.empty(1, 1, args.decoder_n_embed))
        self.pos_emb = nn.Parameter(
            torch.empty(1, num_patches, args.decoder_n_embed))
        self.head = nn.Linear(args.decoder_n_embed, args.n_embed)
        self.apply(self._init_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

    def forward(
            self, ctx: torch.Tensor, ids_ctx: torch.Tensor,
            ids_tgt: torch.Tensor) -> torch.Tensor:
        """ctx [B, Kc, D_enc] at positions ids_ctx [B, Kc]; returns
        predictions [B, Kt, D_enc] for positions ids_tgt [B, Kt]."""
        B, n_tgt = ids_tgt.shape
        pos = self.pos_emb.expand(B, -1, -1)
        idx = lambda ids: ids.unsqueeze(-1).expand(-1, -1, self.n_embed)
        x_ctx = self.embed(ctx) + torch.gather(pos, 1, idx(ids_ctx))
        x_tgt = self.mask_token.expand(B, n_tgt, -1) \
            + torch.gather(pos, 1, idx(ids_tgt))
        x, _ = self.forward_features(torch.cat([x_ctx, x_tgt], dim=1))
        return self.head(x[:, -n_tgt:])


def sample_masks(
        batch: int, grid: int, n_ctx: int, n_tgt: int, n_blocks: int,
        device: torch.device,
        block_scale: tuple[float, float] = (0.1, 0.2),
        aspect: tuple[float, float] = (0.75, 1.5),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse block masking with fixed token counts, vectorized on device.

    Each sample gets `n_blocks` random rectangles (area fraction in
    `block_scale`, aspect ratio log-uniform in `aspect`). Context = n_ctx
    tokens, preferring tokens inside the blocks (random fill if the blocks
    cover fewer). Targets = n_tgt of the remaining tokens, chosen at random.
    Returns ids_ctx [B, n_ctx] and ids_tgt [B, n_tgt], disjoint per sample.
    """
    n = grid * grid
    assert n_ctx + n_tgt <= n, (n_ctx, n_tgt, n)
    area = torch.empty(batch, n_blocks, device=device).uniform_(*block_scale)
    log_ar = torch.empty(batch, n_blocks, device=device).uniform_(
        math.log(aspect[0]), math.log(aspect[1]))
    ar = log_ar.exp()
    h = (area * n * ar).sqrt().round().clamp(1, grid)
    w = (area * n / ar).sqrt().round().clamp(1, grid)
    top = (torch.rand(batch, n_blocks, device=device) * (grid - h + 1)).floor()
    left = (torch.rand(batch, n_blocks, device=device) * (grid - w + 1)).floor()
    r = torch.arange(grid, device=device).view(1, 1, grid, 1)
    c = torch.arange(grid, device=device).view(1, 1, 1, grid)
    inside = ((r >= top[..., None, None]) & (r < (top + h)[..., None, None])
              & (c >= left[..., None, None]) & (c < (left + w)[..., None, None]))
    in_block = inside.any(dim=1).view(batch, n).float()
    # Block tokens score in (1, 2), others in (0, 1): topk takes block
    # tokens first, in random order.
    score = in_block + torch.rand(batch, n, device=device)
    ids_ctx = score.topk(n_ctx, dim=1).indices
    tgt_score = torch.rand(batch, n, device=device)
    tgt_score.scatter_(1, ids_ctx, -1.0)
    ids_tgt = tgt_score.topk(n_tgt, dim=1).indices
    return ids_ctx, ids_tgt


def ema_momentum(step: int, total_steps: int, start: float, end: float) -> float:
    """Cosine schedule from `start` to `end` over training (BYOL / I-JEPA)."""
    t = min(step / max(total_steps, 1), 1.0)
    return end - (end - start) * (math.cos(math.pi * t) + 1) / 2


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, momentum: float) -> None:
    """target <- momentum * target + (1 - momentum) * online (in place)."""
    t_params: list[torch.Tensor] = list(target.parameters())
    o_params: list[torch.Tensor] = list(online.parameters())
    torch._foreach_lerp_(t_params, o_params, 1.0 - momentum)


def jepa_targets(target_out: torch.Tensor, ids_tgt: torch.Tensor) -> torch.Tensor:
    """Layer-normed target-encoder features at ids_tgt: [B, Kt, D]."""
    D = target_out.shape[-1]
    t = F.layer_norm(target_out.float(), (D,))
    return torch.gather(t, 1, ids_tgt.unsqueeze(-1).expand(-1, -1, D))
