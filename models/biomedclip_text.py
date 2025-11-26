from typing import List, Optional, Sequence, Tuple

import torch
from torch import nn
from transformers import AutoTokenizer

from models.prompt_ccp_vit import TokenGroupPromptGenerator
from models.biomedclip_paths import BIOMEDCLIP_DIR, require_files


class BiomedCLIPPromptLearner(nn.Module):
    """Prompt learner that builds token-wise conditional prompts."""

    def __init__(
        self,
        clip_model: nn.Module,
        classnames: Sequence[str],
        num_groups: int,
        ctx_init: Optional[str] = None,
        hidden_dim: int = 2048,
    ) -> None:
        super().__init__()
        self.classnames = [name.replace("_", " ") for name in classnames]
        self.num_classes = len(self.classnames)
        self.num_groups = num_groups
        require_files("config.json", "tokenizer.json", "vocab.txt")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(BIOMEDCLIP_DIR),
            local_files_only=True,
            use_fast=True,
        )
        text_model = clip_model.text
        visual = clip_model.visual
        self.context_length = text_model.context_length
        token_embedding = text_model.transformer.get_input_embeddings()
        text_width = token_embedding.embedding_dim
        vision_width: Optional[int] = None
        num_tokens: Optional[int] = None
        if hasattr(visual, "transformer"):
            vision_width = getattr(visual.transformer, "width", None)
            input_resolution = getattr(visual, "input_resolution", None)
            patch_size = getattr(getattr(visual, "conv1", None), "kernel_size", (16,))[0]
            if input_resolution is not None and patch_size:
                num_tokens = (input_resolution // patch_size) ** 2
        elif hasattr(visual, "trunk"):
            trunk = visual.trunk
            vision_width = getattr(trunk, "embed_dim", getattr(visual, "output_dim", None))
            patch_embed = getattr(trunk, "patch_embed", None)
            if patch_embed is not None:
                if hasattr(patch_embed, "num_patches"):
                    num_tokens = patch_embed.num_patches
                elif hasattr(patch_embed, "grid_size"):
                    grid_size = patch_embed.grid_size
                    if isinstance(grid_size, tuple):
                        num_tokens = int(grid_size[0] * grid_size[1])
        if vision_width is None or num_tokens is None:
            raise ValueError("Unable to infer vision tower configuration for prompt learner")
        group_size = (num_tokens + num_groups - 1) // num_groups
        dtype = token_embedding.weight.dtype
        self.prompt_generator = TokenGroupPromptGenerator(
            num_groups=num_groups,
            token_dim=vision_width,
            prompt_dim=text_width,
            group_size=group_size,
            hidden_dim=hidden_dim,
            dtype=dtype,
        )
        if ctx_init is None:
            ctx_init = " ".join(["mri"] * num_groups)
        init_tokens = self._tokenize(ctx_init)
        init_embeddings = token_embedding(init_tokens).type(dtype)  # 尺寸为1,512,768
        ctx_slice = init_embeddings[0, 1 : 1 + num_groups, :] # 为何只截取了num_groups个token的embedding?尺寸为num_groups=4,768
        if ctx_slice.shape[0] < num_groups:
            pad = torch.zeros(num_groups - ctx_slice.shape[0], text_width, dtype=dtype)
            ctx_slice = torch.cat([ctx_slice, pad], dim=0)
        with torch.no_grad():
            self.prompt_generator.base_prompt.copy_(ctx_slice)
        prompts = [f"{ctx_init} {name}." for name in self.classnames]
        tokenized = torch.cat([self._tokenize(p) for p in prompts], dim=0)
        embeddings = token_embedding(tokenized).type(dtype)
        self.register_buffer("tokenized_prompts", tokenized, persistent=False)
        self.register_buffer("token_prefix", embeddings[:, :1, :], persistent=False)
        self.register_buffer("token_suffix", embeddings[:, 1 + num_groups :, :], persistent=False)  # 为何截取num_groups之后的token embedding
        self.ctx_dim = text_width

    def _tokenize(self, text: str) -> torch.LongTensor:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.context_length,
        )
        return encoded["input_ids"]

    def generate_context(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.prompt_generator(tokens)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        prompts_delta = self.generate_context(tokens)
        prompts_out: List[torch.Tensor] = []
        dtype = self.token_prefix.dtype
        device = prompts_delta.device
        token_prefix = self.token_prefix.to(device=device, dtype=dtype)
        token_suffix = self.token_suffix.to(device=device, dtype=dtype)
        tokenized = self.tokenized_prompts.to(device)
        for instance_prompt in prompts_delta:
            conditioned = instance_prompt.to(dtype).unsqueeze(0).expand(self.num_classes, -1, -1)
            full_prompt = torch.cat([token_prefix, conditioned, token_suffix], dim=1)
            prompts_out.append(full_prompt)
        stacked = torch.stack(prompts_out, dim=0)
        return stacked, tokenized


class BiomedCLIPTextEncoder(nn.Module):
    """Wrapper around the frozen BiomedCLIP text transformer."""

    def __init__(self, clip_model: nn.Module) -> None:
        super().__init__()
        text_model = clip_model.text
        for param in text_model.parameters():
            param.requires_grad = False
        text_model.eval()
        self.text_model = text_model
        self.embedding = text_model.transformer.get_input_embeddings()
        self.context_length = text_model.context_length
        self.pad_token_id = getattr(text_model.config, "pad_token_id", None)
        self.output_dim = text_model.output_dim

    def forward(self, prompts: torch.Tensor, tokenized_prompts: torch.Tensor) -> torch.Tensor:
        batch_size, num_sequences, seq_len, width = prompts.shape
        flat_prompts = prompts.reshape(batch_size * num_sequences, seq_len, width)
        flat_prompts = flat_prompts.to(dtype=self.embedding.weight.dtype)
        if tokenized_prompts.dim() == 2:
            tokens = tokenized_prompts.unsqueeze(0).expand(batch_size, -1, -1)
        elif tokenized_prompts.dim() == 3:
            tokens = tokenized_prompts
        else:
            raise ValueError("tokenized_prompts must be rank 2 or 3")
        if tokens.shape[0] != batch_size:
            raise ValueError("Token batch dimension mismatch with prompts")
        tokens = tokens.reshape(batch_size * num_sequences, -1).to(flat_prompts.device)
        if self.pad_token_id is None:
            attn_mask = torch.ones_like(tokens, dtype=torch.long)
        else:
            attn_mask = (tokens != self.pad_token_id).long()
        outputs = self.text_model.transformer(inputs_embeds=flat_prompts, attention_mask=attn_mask)
        pooled = self.text_model.pooler(outputs, attn_mask)
        projected = self.text_model.proj(pooled)
        return projected.view(batch_size, num_sequences, -1)