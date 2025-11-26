from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm


@dataclass
class TrainMetrics:
    loss: float
    ce_loss: float
    contrast_loss: float
    accuracy: float


@dataclass
class EvalMetrics:
    ce_loss: float
    contrast_loss: float
    accuracy: float


class BiomedCLIPTrainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        lambda_ce: float = 1.0,
        lambda_contrast: float = 1.0,
        use_amp: bool = False,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.lambda_ce = lambda_ce
        self.lambda_contrast = lambda_contrast
        self.criterion = nn.CrossEntropyLoss()
        self.scaler = GradScaler(enabled=use_amp)
        self.use_amp = use_amp

    def _forward(self, batch):
        return self.model(batch)

    def _prepare_batch(self, batch):
        batch["mri_volume"] = batch["mri_volume"].to(self.device)
        batch["class_id"] = batch["class_id"].to(self.device)
        batch["attr_values"] = batch["attr_values"].to(self.device)
        return batch

    def train_epoch(
        self,
        dataloader,
        epoch: int = 0,
        sample_logger=None,
        step_logger: Optional[Callable[[], None]] = None,
    ) -> TrainMetrics:
        self.model.train()
        total_loss = 0.0
        total_ce = 0.0
        total_contrast = 0.0
        correct = 0
        total = 0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}", leave=False)
        for step, batch in enumerate(pbar):
            if sample_logger is not None and step == 0:
                cpu_batch = {}
                for key, value in batch.items():
                    if torch.is_tensor(value):
                        cpu_batch[key] = value.detach().cpu()
                    else:
                        cpu_batch[key] = value
                sample_logger(cpu_batch)
            batch = self._prepare_batch(batch)
            labels = batch["class_id"]
            self.optimizer.zero_grad()
            with autocast(enabled=self.use_amp):
                logits, contrast_loss = self._forward(batch)
                ce_loss = self.criterion(logits, labels)
                loss = self.lambda_ce * ce_loss + self.lambda_contrast * contrast_loss
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_ce += ce_loss.item() * labels.size(0)
            total_contrast += contrast_loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            avg_loss = total_loss / max(total, 1)
            pbar.set_postfix({"avg_loss": f"{avg_loss:.4f}"})
            if step_logger is not None:
                step_logger()
        return TrainMetrics(
            loss=total_loss / max(total, 1),
            ce_loss=total_ce / max(total, 1),
            contrast_loss=total_contrast / max(total, 1),
            accuracy=correct / max(total, 1),
        )

    @torch.no_grad()
    def evaluate(self, dataloader) -> EvalMetrics:
        self.model.eval()
        total_ce = 0.0
        total_contrast = 0.0
        correct = 0
        total = 0
        for batch in dataloader:
            batch = self._prepare_batch(batch)
            labels = batch["class_id"]
            logits, contrast_loss = self._forward(batch)
            ce_loss = self.criterion(logits, labels)
            total_ce += ce_loss.item() * labels.size(0)
            total_contrast += contrast_loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        return EvalMetrics(
            ce_loss=total_ce / max(total, 1),
            contrast_loss=total_contrast / max(total, 1),
            accuracy=correct / max(total, 1),
        )