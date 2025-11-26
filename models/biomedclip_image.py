import json
from typing import Tuple

import torch
from torch import nn
from open_clip import create_model_and_transforms

from models.mri_2d_slices import MRISliceEncoder
from models.biomedclip_paths import BIOMEDCLIP_DIR, require_files


require_files(
    "open_clip_config.json",
    "open_clip_pytorch_model.bin",
    "config.json",
    "tokenizer.json",
    "vocab.txt",
)

MODEL_ID = f"local-dir:{BIOMEDCLIP_DIR}"


class VisionTransformerAdapter(nn.Module):
    """Wrapper that exposes both CLS embedding and patch tokens."""

    def __init__(self, visual: nn.Module) -> None:
        super().__init__()
        self.mode = "clip"
        self.visual = visual

        if hasattr(visual, "conv1"):
            # Standard CLIP vision transformer
            self.conv1 = visual.conv1
            self.class_embedding = visual.class_embedding
            self.positional_embedding = visual.positional_embedding
            self.ln_pre = visual.ln_pre
            self.transformer = visual.transformer
            self.ln_post = visual.ln_post
            self.proj = visual.proj
            self.output_dim = visual.output_dim
            self.token_dim = self.transformer.width
        elif hasattr(visual, "trunk"):
            # BiomedCLIP uses timm VisionTransformer wrapped by TimmModel
            self.mode = "timm"
            self.trunk = visual.trunk
            self.head = visual.head
            self.output_dim = getattr(visual, "output_dim", None)
            if self.output_dim is None:
                # Linear layer is always last element for BiomedCLIP
                last_module = list(self.head.modules())[-1]
                self.output_dim = getattr(last_module, "out_features", self.trunk.embed_dim)
            self.token_dim = getattr(self.trunk, "embed_dim", self.output_dim)
        else:
            raise ValueError("Unsupported vision tower type for VisionTransformerAdapter")

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "clip":
            x = self.conv1(images.type(self.conv1.weight.dtype))
            bsz, width, grid_h, grid_w = x.shape
            x = x.reshape(bsz, width, grid_h * grid_w).permute(0, 2, 1)
            cls_token = self.class_embedding.to(x.dtype) + torch.zeros(
                bsz, 1, x.shape[-1], dtype=x.dtype, device=x.device
            )
            x = torch.cat([cls_token, x], dim=1)
            positional = self.positional_embedding.to(x.dtype)
            if positional.shape[0] != x.shape[1]:
                positional = positional[: x.shape[1]]
            x = x + positional
            x = self.ln_pre(x)
            x = x.permute(1, 0, 2)
            x = self.transformer(x)
            x = x.permute(1, 0, 2)
            patch_tokens = x[:, 1:, :]
            cls = x[:, 0, :]
            cls = self.ln_post(cls)
            if self.proj is not None:
                cls = cls @ self.proj
            return cls, patch_tokens

        # timm VisionTransformer path
        x = self.trunk.forward_features(images)
        if x.ndim != 3:
            raise RuntimeError("Expected token sequence from timm VisionTransformer")
        if getattr(self.trunk, "cls_token", None) is not None:
            cls = x[:, 0, :]
            patch_tokens = x[:, 1:, :]
        else:
            # Some ViT variants omit cls token; fall back to mean pooling
            cls = x.mean(dim=1)
            patch_tokens = x
        fc_norm = getattr(self.trunk, "fc_norm", None)
        if fc_norm is not None:
            cls = fc_norm(cls)
        head_drop = getattr(self.trunk, "head_drop", None)
        if head_drop is not None:
            cls = head_drop(cls)
        cls = self.head(cls)
        return cls, patch_tokens


def load_biomedclip_model(model_id: str = MODEL_ID):
    config_path = BIOMEDCLIP_DIR / "open_clip_config.json"
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    text_cfg = dict(cfg["model_cfg"]["text_cfg"])
    text_cfg.update(
        {
            "hf_model_name": str(BIOMEDCLIP_DIR),
            "hf_tokenizer_name": str(BIOMEDCLIP_DIR),
            "hf_model_pretrained": False,
        }
    )
    model, _, preprocess = create_model_and_transforms(
        model_id,
        pretrained_text=False,
        text_cfg=text_cfg,
    )
    return model, preprocess


class BiomedCLIPImageEncoder(nn.Module):
    """BiomedCLIP visual encoder frozen for MRI slice aggregation."""

    def __init__(
        self,
        clip_model: nn.Module,
        preprocess,
        slice_axis: str = "axial",
        slices_per_batch: int = 16,
    ) -> None:
        super().__init__()
        for param in clip_model.visual.parameters():
            param.requires_grad = False
        clip_model.visual.eval()
        self.visual = VisionTransformerAdapter(clip_model.visual)
        for param in self.visual.parameters():
            param.requires_grad = False
        self.slice_encoder = MRISliceEncoder(
            vision_module=self.visual,
            preprocess=preprocess,
            slice_axis=slice_axis,
            slices_per_batch=slices_per_batch,
        )
        self.output_dim = self.visual.output_dim
        self.token_dim = self.visual.token_dim

    def forward(self, volumes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.slice_encoder(volumes)