"""A small action-conditioned world model in latent (DINOv2 feature) space, written from scratch.

    tokens = [ image tokens of camera 1 (64) | image tokens of camera 2 (64) | state (1) | actions (H) ]
                 each projected to d_model, plus a learned position embedding and a type embedding
    -> Transformer encoder (bidirectional self-attention: image tokens can attend to the actions)
    -> a linear head on the image tokens predicts the change of each feature vector H steps ahead

Predicting the change (not the future features themselves) makes "nothing changes" the zero output,
so the copy-current-features baseline is the natural starting point the model has to improve on.
With `use_actions=False` the action tokens are simply left out: same model, no action input.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class WorldModelConfig:
    feat_dim: int = 384
    num_cameras: int = 2
    tokens_per_camera: int = 64
    state_dim: int = 6
    action_dim: int = 6
    horizon: int = 15
    d_model: int = 256
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    use_actions: bool = True


class WorldModel(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        n_img = cfg.num_cameras * cfg.tokens_per_camera
        n_tok = n_img + 1 + (cfg.horizon if cfg.use_actions else 0)
        self.n_img = n_img
        self.img_in = nn.Linear(cfg.feat_dim, cfg.d_model)
        self.state_in = nn.Linear(cfg.state_dim, cfg.d_model)
        self.action_in = nn.Linear(cfg.action_dim, cfg.d_model) if cfg.use_actions else None
        self.pos = nn.Parameter(torch.zeros(1, n_tok, cfg.d_model))  # which camera patch / which future step
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.num_heads, 4 * cfg.d_model, cfg.dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, cfg.num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.feat_dim)
        nn.init.zeros_(self.head.weight)  # start exactly at the copy baseline (predicted change = 0)
        nn.init.zeros_(self.head.bias)

    def forward(self, feats: torch.Tensor, state: torch.Tensor, actions: torch.Tensor | None = None) -> torch.Tensor:
        """feats (B, cams, T, F), state (B, S), actions (B, H, A) -> predicted change (B, cams, T, F).

        All inputs are already normalized; the output is in normalized-change units.
        """
        b, c, t, f = feats.shape
        parts = [self.img_in(feats.reshape(b, c * t, f)), self.state_in(state)[:, None]]
        if self.cfg.use_actions:
            if actions is None:
                raise ValueError("this model was built with use_actions=True; pass actions")
            parts.append(self.action_in(actions))
        x = torch.cat(parts, dim=1) + self.pos
        x = self.norm(self.encoder(x))
        return self.head(x[:, : self.n_img]).reshape(b, c, t, f)
