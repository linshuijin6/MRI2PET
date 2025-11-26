import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from models.biomedclip_image import BiomedCLIPImageEncoder, load_biomedclip_model
from models.biomedclip_text import BiomedCLIPPromptLearner, BiomedCLIPTextEncoder
from models.text_prompt_builder import TextPromptBuilder, TextPromptEncoder


class BiomedCLIPForMRI(nn.Module):
	"""BiomedCLIP-based CLIP-Lung variant for MRI classification."""

	def __init__(
		self,
		classnames: Sequence[str],
		num_prompt_groups: int = 4,
		slice_axis: str = "axial",
		slices_per_batch: int = 16,
		ctx_init: Optional[str] = None,
		attr_norm_method: str = "none",
		attr_stats_path: Optional[str] = None,
		attr_keys: Optional[Sequence[str]] = None,
	) -> None:
		super().__init__()
		clip_model, preprocess = load_biomedclip_model()
		self.prompt_builder = TextPromptBuilder(classnames=classnames)
		normalized_classnames = self.prompt_builder.classnames
		self.image_encoder = BiomedCLIPImageEncoder(
			clip_model=clip_model,
			preprocess=preprocess,
			slice_axis=slice_axis,
			slices_per_batch=slices_per_batch,
		)
		self.prompt_learner = BiomedCLIPPromptLearner(
			clip_model=clip_model,
			classnames=normalized_classnames,
			num_groups=num_prompt_groups,
			ctx_init=ctx_init,
		)
		self.text_encoder = BiomedCLIPTextEncoder(clip_model)
		self.text_prompt_encoder = TextPromptEncoder(self.prompt_learner, self.text_encoder)
		self.class_prompts = self.prompt_builder.build_class_prompts()
		self.attr_prompts = self.prompt_builder.build_attribute_prompts()
		self.num_attr = len(self.attr_prompts)
		self.attr_keys = list(attr_keys) if attr_keys else [
			"mmse",
			"cdr",
			"faq",
			"gdscale",
			"npiq",
		]
		self.attr_norm_method = (attr_norm_method or "none").lower()
		self.attr_stats = self._load_attr_stats(attr_stats_path)
		embed_dim = self.image_encoder.output_dim
		self.image_proj = nn.Linear(embed_dim, embed_dim, bias=False)
		self.text_proj = nn.Linear(self.text_encoder.output_dim, self.text_encoder.output_dim, bias=False)
		self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

	def forward(self, batch: torch.Tensor | Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
		if isinstance(batch, torch.Tensor):
			volumes = batch
			batch_size = volumes.shape[0]
			attr_values = volumes.new_zeros(batch_size, self.num_attr)
			class_texts = [list(self.class_prompts) for _ in range(batch_size)]
			attr_texts = [list(self.attr_prompts) for _ in range(batch_size)]
			class_ids = None
		else:
			volumes = batch["mri_volume"]
			attr_values = batch["attr_values"]
			class_texts = self._normalize_prompt_batch(batch.get("class_text"), self.class_prompts, volumes.shape[0])
			attr_texts = self._normalize_prompt_batch(batch.get("attr_texts"), self.attr_prompts, volumes.shape[0])
			class_ids = batch.get("class_id")
		batch_size = volumes.shape[0]
		image_features, token_features = self.image_encoder(volumes)
		class_prompts, class_tokens, attr_prompts, attr_tokens = self.text_prompt_encoder.encode_text_with_prompts(
			class_texts,
			attr_texts,
			token_features,
		)
		class_features = self.text_encoder(class_prompts, class_tokens)
		attr_features = self.text_encoder(attr_prompts, attr_tokens)
		attr_values = self._normalize_attr_values(attr_values.to(image_features.device))
		attr_weights = attr_values.unsqueeze(-1)
		attr_summary = (attr_weights * attr_features).sum(dim=1)
		denom = attr_values.sum(dim=1, keepdim=True).clamp_min(1e-6)
		attr_summary = attr_summary / denom
		text_features = class_features + attr_summary.unsqueeze(1)
		num_classes = text_features.shape[1]
		projected_images = self.image_proj(image_features)
		projected_text = self.text_proj(text_features)
		projected_attr = self.text_proj(attr_summary)
		logits = torch.einsum("bd,bkd->bk", projected_images, projected_text)
		logits = logits * self.logit_scale.exp()
		contrast_loss = self._compute_multi_view_contrast(
			projected_images,
			projected_text,
			projected_attr,
			class_ids,
		)
		return logits, contrast_loss

	def _normalize_prompt_batch(
		self,
		prompts: Optional[Sequence[Any]],
		default_prompts: Sequence[str],
		batch_size: int,
	) -> Sequence[Sequence[str]]:
		if prompts is None:
			return [list(default_prompts) for _ in range(batch_size)]
		if isinstance(prompts, list) and prompts:
			first = prompts[0]
			# Case 1: already batch-aligned
			if len(prompts) == batch_size and isinstance(first, (list, tuple)):
				return [list(p) for p in prompts]
			# Case 2: collate grouped by prompt index -> transpose
			if isinstance(first, (list, tuple)) and len(first) == batch_size:
				transposed = list(zip(*prompts))
				return [list(t) for t in transposed]
			# Case 3: single list of strings shared across batch
			if isinstance(first, str):
				return [list(prompts) for _ in range(batch_size)]
		return [list(default_prompts) for _ in range(batch_size)]

	def _compute_multi_view_contrast(
		self,
		image_repr: torch.Tensor,
		class_repr_all: torch.Tensor,
		attr_repr: torch.Tensor,
		class_ids: Optional[torch.Tensor],
	) -> torch.Tensor:
		batch_size = image_repr.shape[0]
		if batch_size == 0:
			return image_repr.new_zeros(())
		if class_ids is not None:
			if class_ids.dim() > 1:
				class_ids = class_ids.view(batch_size)
			class_ids = class_ids.long().to(image_repr.device)
			class_repr = class_repr_all[torch.arange(batch_size, device=image_repr.device), class_ids]
		else:
			class_repr = class_repr_all.mean(dim=1)
		attr_repr = attr_repr.to(image_repr.device)
		loss_ic = self._pairwise_contrast(image_repr, class_repr)
		loss_ia = self._pairwise_contrast(image_repr, attr_repr)
		loss_ca = self._pairwise_contrast(class_repr, attr_repr)
		return (loss_ic + loss_ia + loss_ca) / 3.0

	def _pairwise_contrast(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
		a_norm = F.normalize(a, dim=-1)
		b_norm = F.normalize(b, dim=-1)
		scale = self.logit_scale.exp()
		logits = torch.matmul(a_norm, b_norm.t()) * scale
		labels = torch.arange(a.shape[0], device=a.device)
		loss_ab = F.cross_entropy(logits, labels)
		loss_ba = F.cross_entropy(logits.t(), labels)
		return 0.5 * (loss_ab + loss_ba)

	def _load_attr_stats(self, stats_path: Optional[str]) -> Optional[Dict[str, Dict[str, float]]]:
		if stats_path is None:
			return None
		path = Path(stats_path)
		if not path.exists():
			return None
		with path.open("r", encoding="utf-8") as f:
			return json.load(f)

	def _normalize_attr_values(self, attr_values: torch.Tensor) -> torch.Tensor:
		if self.attr_stats is None or self.attr_norm_method in {"none", ""}:
			return attr_values
		columns = []
		max_cols = min(attr_values.shape[1], len(self.attr_keys))
		for idx in range(max_cols):
			col = attr_values[:, idx]
			stats = self.attr_stats.get(self.attr_keys[idx]) if isinstance(self.attr_stats, dict) else None
			if not stats:
				columns.append(col)
				continue
			if self.attr_norm_method in {"z_score", "zscore"}:
				mean = float(stats.get("mean", 0.0))
				std = float(stats.get("std", 1.0))
				if std < 1e-8:
					columns.append(col - mean)
				else:
					columns.append((col - mean) / std)
			elif self.attr_norm_method in {"minmax", "min_max", "max-min", "maxmin"}:
				min_v = stats.get("min")
				max_v = stats.get("max")
				if min_v is None or max_v is None or float(max_v) - float(min_v) < 1e-8:
					columns.append(col)
				else:
					min_v = float(min_v)
					max_v = float(max_v)
					columns.append((col - min_v) / (max_v - min_v))
			else:
				columns.append(col)
		if not columns:
			return attr_values
		normalized = torch.stack(columns, dim=1)
		if attr_values.shape[1] > normalized.shape[1]:
			normalized = torch.cat([normalized, attr_values[:, normalized.shape[1]:]], dim=1)
		return normalized
	