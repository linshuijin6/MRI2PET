"""Utility helpers for logging, checkpoints, and TensorBoard writers."""
from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict

from torch.utils.tensorboard import SummaryWriter


def create_log_dir(config_path: str) -> Dict[str, Path]:
    """Create the log directory tree and copy the current config file."""
    date_str = datetime.now().strftime("%m.%d")
    pid = os.getpid()
    log_root = Path("log") / f"{date_str}_{pid}"
    checkpoints_dir = log_root / "checkpoints"
    tensorboard_dir = log_root / "tblog"
    log_root.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_root / "log.txt"
    log_file.touch(exist_ok=True)
    config_dst = log_root / "config.yaml"
    shutil.copy2(Path(config_path), config_dst)
    return {
        "root": log_root,
        "log_file": log_file,
        "checkpoints": checkpoints_dir,
        "tblog": tensorboard_dir,
        "config": config_dst,
    }


class TeeLogger:
    """Mirror stdout messages into a log file while filtering tqdm noise."""

    def __init__(self, log_path: Path, stream=None) -> None:
        self.stream = stream or sys.stdout
        self.log_file = open(log_path, "a", encoding="utf-8")

    def write(self, message: str) -> None:
        self.stream.write(message)
        if message in ("\n", "\r"):
            return
        if message.startswith("\r"):
            return
        self.log_file.write(message)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return getattr(self.stream, "isatty", lambda: False)()

    def fileno(self):
        return getattr(self.stream, "fileno", lambda: None)()

    def close(self) -> None:
        self.log_file.close()


def init_tensorboard_writer(tblog_dir: Path) -> SummaryWriter:
    """Create a SummaryWriter whose files live under the requested directory."""
    return SummaryWriter(log_dir=str(tblog_dir))


def rename_log_dir(log_paths: Dict[str, Path], new_root: Path) -> Dict[str, Path]:
    """Rename the existing log root and refresh path references inside log_paths."""
    current_root = log_paths["root"]
    if current_root == new_root:
        return log_paths
    if new_root.exists():
        raise FileExistsError(f"Log directory {new_root} already exists; refusing to overwrite.")
    current_root.rename(new_root)
    log_paths["root"] = new_root
    log_paths["log_file"] = new_root / "log.txt"
    log_paths["checkpoints"] = new_root / "checkpoints"
    log_paths["tblog"] = new_root / "tblog"
    log_paths["config"] = new_root / "config.yaml"
    return log_paths
