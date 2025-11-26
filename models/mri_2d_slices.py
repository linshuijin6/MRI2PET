import math
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn


def _normalize_slice_to_rgb(slice_tensor: torch.Tensor) -> Image.Image:
    """Convert a single-channel slice to an RGB PIL image with corrected orientation.

    The raw slice orientation from the volume is rotated 90 degrees
    counter-clockwise to match the conventional neuroimaging view.
    """
    slice_np = slice_tensor.detach().cpu().numpy()
    range_span = slice_np.max() - slice_np.min()
    if range_span < 1e-6:
        normalized = np.zeros_like(slice_np, dtype=np.uint8)
    else:
        normalized = ((slice_np - slice_np.min()) / (range_span + 1e-6) * 255.0).astype(np.uint8)
    rgb_np = np.stack([normalized] * 3, axis=-1)
    pil = Image.fromarray(rgb_np, mode="RGB")
    # Rotate 90 degrees counter-clockwise as required
    pil = pil.rotate(90, expand=True)
    return pil


class MRISliceEncoder(nn.Module):
    """Encode a 3D MRI volume by slicing into 2D images and pooling embeddings."""

    def __init__(
        self,
        vision_module: nn.Module,
        preprocess,
        slice_axis: str = "axial",
        slices_per_batch: int = 16,
    ) -> None:
        super().__init__()
        # Map human-readable plane names to volume axes.
        # Note: the original mapping was misaligned with actual
        # anatomical planes for this dataset. We correct it here so that
        # the YAML config uses conventional naming:
        #   axial    -> slices along axis 2 (volume[:, :, idx])
        #   coronal -> slices along axis 1 (volume[:, idx, :])
        #   sagittal-> slices along axis 0 (volume[idx, ...])
        axis_map = {"sagittal": 0, "coronal": 1, "axial": 2}
        if slice_axis not in axis_map:
            raise ValueError(f"Unsupported slice axis '{slice_axis}'")
        self.slice_dim = axis_map[slice_axis]
        self.preprocess = preprocess
        self.vision = vision_module
        self.slices_per_batch = slices_per_batch
        self.register_buffer("_dummy", torch.empty(0), persistent=False)

    @property
    def device(self) -> torch.device:
        return next(self.vision.parameters()).device

    def forward(self, volumes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if volumes.ndim != 5:
            raise ValueError("Expected volumes with shape [B, 1, D, H, W]")
        batch_embeddings: List[torch.Tensor] = []
        batch_tokens: List[torch.Tensor] = []
        for volume in volumes:
            embedding, tokens = self._encode_single_volume(volume)
            batch_embeddings.append(embedding)
            batch_tokens.append(tokens)
        return torch.stack(batch_embeddings, dim=0), torch.stack(batch_tokens, dim=0)

    def _encode_single_volume(self, volume: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # 对160个224*224的slice，每bs=10个送入Image.Encoder，获得160个embedding和Token，在做一次平均，获得最终的embedding和token，通道为1
        slices = self._extract_slices(volume)
        if not slices:
            raise RuntimeError("No slices extracted from volume")
        embeddings: List[torch.Tensor] = []
        tokens: List[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, len(slices), self.slices_per_batch):
                batch = slices[start:start + self.slices_per_batch]
                stacked = torch.stack(batch, dim=0).to(self.device)
                emb, tok = self.vision(stacked)
                embeddings.append(emb)
                tokens.append(tok)
        stacked_embeddings = torch.cat(embeddings, dim=0)  # 160,512
        stacked_tokens = torch.cat(tokens, dim=0)
        pooled_embedding = stacked_embeddings.mean(dim=0)
        pooled_tokens = stacked_tokens.mean(dim=0)
        return pooled_embedding, pooled_tokens

    def _extract_slices(self, volume: torch.Tensor) -> List[torch.Tensor]:
        volume = volume.squeeze(0)
        slices: List[torch.Tensor] = []
        indices = range(volume.shape[self.slice_dim])
        for idx in indices:
            if self.slice_dim == 0:
                slice_tensor = volume[idx]
            elif self.slice_dim == 1:
                slice_tensor = volume[:, idx, :]
            else:
                slice_tensor = volume[:, :, idx]
            pil_image = _normalize_slice_to_rgb(slice_tensor)
            processed = self.preprocess(pil_image)  # 使用biomedclip_image.py中的preprocess对pil_image进行处理至224*224尺寸
            slices.append(processed)
        return slices