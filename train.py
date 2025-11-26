import os
os.environ['CUDA_VISIBLE_DEVICES'] = '5'
import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict
from report_error import email_on_error
import torch
import yaml
from torch.utils.data import DataLoader

from TextAdaptWithFiLM import ADNIMRITextDataset
from logging_utils import TeeLogger, create_log_dir, init_tensorboard_writer, rename_log_dir
from models.resnet import BiomedCLIPForMRI
from trainers.trainer_biomedclip import BiomedCLIPTrainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dataloader(cfg: Dict[str, Any], split: str) -> DataLoader:
    data_cfg = cfg["data"][split]
    dataset = ADNIMRITextDataset(
        json_list_path=data_cfg["json"],
        cache_dir=data_cfg["cache_dir"],
        transform=None,
        image_size=cfg["model"].get("image_size", 224),
    )
    return DataLoader(
        dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=data_cfg.get("shuffle", split == "train"),
        num_workers=data_cfg.get("num_workers", 4),
        pin_memory=True,
    )


def create_model(cfg: Dict[str, Any]) -> BiomedCLIPForMRI:
    model_cfg = cfg["model"]
    attr_cfg = cfg.get("attributes", {})
    return BiomedCLIPForMRI(
        classnames=model_cfg["classnames"],
        num_prompt_groups=model_cfg.get("prompt_groups", 4),
        slice_axis=model_cfg.get("slice_axis", "axial"),
        slices_per_batch=model_cfg.get("slices_per_batch", 16),
        ctx_init=model_cfg.get("ctx_init"),
        attr_norm_method=attr_cfg.get("normalization_method", "none"),
        attr_stats_path=attr_cfg.get("stats_path", "norm_stats.json"),
        attr_keys=attr_cfg.get("keys"),
    )

# @email_on_error()
def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiomedCLIP MRI model")
    parser.add_argument("--config", default='configs/biomedclip_mri.yaml', help="Path to YAML configuration file")
    args = parser.parse_args()
    cfg = load_config(args.config)
    log_paths = create_log_dir(args.config)
    log_parent = log_paths["root"].parent
    base_log_name = log_paths["root"].name.split("_epoch")[0]
    original_stdout = sys.stdout
    tee_logger = TeeLogger(log_paths["log_file"], stream=original_stdout)
    sys.stdout = tee_logger
    writer = None
    try:
        print(f"Logging directory: {log_paths['root']}")
        seed = cfg["training"].get("seed", random.randint(0, 10000))
        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_loader = build_dataloader(cfg, "train")
        val_loader = build_dataloader(cfg, "val")
        model = create_model(cfg)
        model.to(device)
        optimizer_cfg = cfg["optimizer"]
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=optimizer_cfg.get("lr", 1e-4),
            weight_decay=optimizer_cfg.get("weight_decay", 1e-5),
        )
        scheduler = None
        if "scheduler" in cfg:
            sched_cfg = cfg["scheduler"]
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=sched_cfg.get("t_max", cfg["training"].get("epochs", 100)),
                eta_min=sched_cfg.get("eta_min", 1e-6),
            )
        trainer = BiomedCLIPTrainer(
            model=model,
            optimizer=optimizer,
            device=device,
            lambda_ce=cfg["training"].get("lambda_ce", 1.0),
            use_amp=cfg["training"].get("amp", False),
        )
        output_dir = Path(cfg["training"].get("output_dir", "./ckpt/biomedclip"))
        output_dir.mkdir(parents=True, exist_ok=True)
        best_acc = 0.0
        epochs = cfg["training"].get("epochs", 100)
        log_cfg = cfg.get("log", {})
        save_every = log_cfg.get("save_every", 10)
        rename_every = log_cfg.get("rename_every", 10)
        writer = init_tensorboard_writer(log_paths["tblog"])
        global_step = 0

        def log_lr_step() -> None:
            nonlocal global_step
            lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("lr", lr, global_step)
            global_step += 1

        def maybe_update_log_dir(epoch_idx: int) -> None:
            nonlocal log_paths
            if rename_every is None or rename_every <= 0:
                return
            if (epoch_idx + 1) % rename_every != 0:
                return
            new_root = log_parent / f"{base_log_name}_epoch{epoch_idx + 1:02d}"
            log_paths = rename_log_dir(log_paths, new_root)
            print(f"Log directory renamed to: {log_paths['root']}")

        for epoch in range(epochs):
            train_metrics = trainer.train_epoch(train_loader, epoch, step_logger=None)
            val_metrics = trainer.evaluate(val_loader)
            if scheduler is not None:
                scheduler.step()
            writer.add_scalar("train/loss", train_metrics.loss, epoch)
            writer.add_scalar("train/ce_loss", train_metrics.ce_loss, epoch)
            writer.add_scalar("train/contrast_loss", train_metrics.contrast_loss, epoch)
            writer.add_scalar("train/accuracy", train_metrics.accuracy, epoch)
            writer.add_scalar("val/ce_loss", val_metrics.ce_loss, epoch)
            writer.add_scalar("val/contrast_loss", val_metrics.contrast_loss, epoch)
            writer.add_scalar("val/accuracy", val_metrics.accuracy, epoch)
            print(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_metrics.loss:.4f} | Train Acc: {train_metrics.accuracy:.4f} | "
                f"Val CE: {val_metrics.ce_loss:.4f} | Val Acc: {val_metrics.accuracy:.4f}"
            )
            checkpoint = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "epoch": epoch + 1,
                "best_acc": best_acc,
                "config": cfg,
            }
            if (epoch + 1) % save_every == 0:
                epoch_ckpt = log_paths["checkpoints"] / f"epoch_{epoch+1:02d}.pth"
                torch.save(checkpoint, epoch_ckpt)
            if val_metrics.accuracy > best_acc:
                best_acc = val_metrics.accuracy
                best_checkpoint = {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "best_acc": best_acc,
                    "config": cfg,
                }
                torch.save(best_checkpoint, log_paths["checkpoints"] / "best_model.pt")
                torch.save(best_checkpoint, output_dir / "best_model.pt")
            # maybe_update_log_dir(epoch)
        print(f"Training finished. Best accuracy: {best_acc:.4f}")
    finally:
        if writer is not None:
            writer.close()
        tee_logger.close()
        sys.stdout = original_stdout


if __name__ == "__main__":
    main()