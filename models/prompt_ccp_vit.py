from typing import Tuple

import torch
from torch import nn


class ContextNet(nn.Module):
    """MLP that maps grouped ViT tokens into prompt embeddings."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TokenGroupPromptGenerator(nn.Module):
    """Generate conditional prompts by grouping ViT patch tokens.""" # 将图像的patch token分组后生成条件提示

    def __init__(
        self,
        num_groups: int,
        token_dim: int,
        prompt_dim: int,
        group_size: int,
        hidden_dim: int = 2048,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.token_dim = token_dim
        self.prompt_dim = prompt_dim
        self.group_size = group_size
        self.context = ContextNet(group_size * token_dim, prompt_dim, hidden_dim)
        self.base_prompt = nn.Parameter(torch.empty(num_groups, prompt_dim, dtype=dtype))
        nn.init.normal_(self.base_prompt, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [batch, num_tokens, token_dim]"""
        bsz, num_tokens, token_dim = tokens.shape  # batch,196,768
        if token_dim != self.token_dim:
            raise ValueError("Token dimension mismatch")
        required_tokens = self.num_groups * self.group_size
        if num_tokens < required_tokens:
            padding = required_tokens - num_tokens
            pad = torch.zeros(bsz, padding, token_dim, device=tokens.device, dtype=tokens.dtype)
            tokens = torch.cat([tokens, pad], dim=1)
        else:
            tokens = tokens[:, :required_tokens, :]
        grouped = tokens.view(bsz, self.num_groups, self.group_size, token_dim)
        grouped = grouped.reshape(bsz * self.num_groups, self.group_size * token_dim)
        delta = self.context(grouped).view(bsz, self.num_groups, self.prompt_dim)
        return self.base_prompt.unsqueeze(0) + delta

    @property
    def prompt_shape(self) -> Tuple[int, int]:
        return self.num_groups, self.prompt_dim