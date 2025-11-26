from __future__ import annotations

from typing import List, Sequence, Union

import torch


CTX_INIT = "an MRI image of"
ATTR_INIT = "the subject shows"
DEFAULT_CLASSNAMES = [
    "Cognitively Normal",
    "Mild Cognitive Impairment",
    "Alzheimer's Disease",
]
DEFAULT_ATTRNAMES = [
    "normal global cognitive function",
    "clinical evidence of dementia",
    "impairment in daily functional abilities",
    "signs of depressive symptoms",
    "neuropsychiatric behavioral disturbances",
]


class TextPromptBuilder:
    """Utility that formats class and attribute prompt strings."""

    def __init__(
        self,
        classnames: Sequence[str] | None = None,
        attrnames: Sequence[str] | None = None,
        ctx_init: str = CTX_INIT,
        attr_init: str = ATTR_INIT,
    ) -> None:
        self.classnames = list(classnames or DEFAULT_CLASSNAMES)
        self.attrnames = list(attrnames or DEFAULT_ATTRNAMES)
        self.ctx_init = ctx_init.strip()
        self.attr_init = attr_init.strip()

    def build_class_prompts(self) -> List[str]:
        return [f"{self.ctx_init} {name}".strip() for name in self.classnames]

    def build_attribute_prompts(self) -> List[str]:
        return [f"{self.attr_init} {attr}".strip() for attr in self.attrnames]


class TextPromptEncoder:
    """Constructs CCP prompts from free-form text tokens."""

    def __init__(self, prompt_learner, text_encoder) -> None:
        self.prompt_learner = prompt_learner
        self.text_encoder = text_encoder
        self.tokenizer = prompt_learner.tokenizer
        self.embedding = text_encoder.embedding
        self.context_length = text_encoder.context_length

    def encode_text_with_prompts(
        self,
        class_text: Union[str, Sequence[str], Sequence[Sequence[str]]],
        attr_texts: Union[Sequence[str], Sequence[Sequence[str]]],
        image_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = image_tokens.shape[0]  # image_tokens: bs,196,768
        class_batches = self._expand_to_batch(self._normalize_inputs(class_text), batch_size)
        attr_batches = self._expand_to_batch(self._normalize_inputs(attr_texts), batch_size)
        context_tokens = self.prompt_learner.generate_context(image_tokens)
        class_prompts, class_token_ids = self._build_prompts(class_batches, context_tokens)
        attr_prompts, attr_token_ids = self._build_prompts(attr_batches, context_tokens)
        return class_prompts, class_token_ids, attr_prompts, attr_token_ids

    def _normalize_inputs(
        self, text_input: Union[str, Sequence[str], Sequence[Sequence[str]]]
    ) -> List[List[str]]:
        if isinstance(text_input, str):
            return [[text_input]]
        if isinstance(text_input, (list, tuple)):
            if not text_input:
                return [[]]
            first = text_input[0]
            if isinstance(first, str):
                return [list(text_input)]
            return [list(item) for item in text_input]
        raise TypeError("Unsupported text input type for prompt encoding")

    def _expand_to_batch(self, text_batches: List[List[str]], batch_size: int) -> List[List[str]]:
        if len(text_batches) == batch_size:
            return text_batches
        if len(text_batches) == 1:
            return text_batches * batch_size
        raise ValueError("Text batch dimension does not match image batch size")

    def _build_prompts(
        self,
        text_batches: List[List[str]],
        context_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = len(text_batches)
        counts = [len(sample) for sample in text_batches]
        if any(count == 0 for count in counts):
            raise ValueError("Each sample must include at least one prompt string")
        if len(set(counts)) != 1:
            raise ValueError("All samples must include the same number of prompts")
        per_sample = counts[0]
        flat_texts = [text for sample in text_batches for text in sample]
        device = context_tokens.device
        dtype = context_tokens.dtype
        encoded = self.tokenizer(
            flat_texts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.context_length,
        )
        token_ids = encoded["input_ids"].to(device)
        embeddings = self.embedding(token_ids).to(dtype)
        seq_len = embeddings.shape[1]
        ctx_len = context_tokens.shape[1]
        embeddings = embeddings.view(batch_size, per_sample, seq_len, -1)
        prefix = embeddings[:, :, :1, :]
        ctx = context_tokens.unsqueeze(1).expand(-1, per_sample, -1, -1)
        suffix_start = min(1 + ctx_len, seq_len)
        suffix = embeddings[:, :, suffix_start:, :]
        prompts = torch.cat([prefix, ctx, suffix], dim=2)
        token_ids = token_ids.view(batch_size, per_sample, seq_len)
        return prompts, token_ids
