from pathlib import Path

BIOMEDCLIP_DIR = Path("/mnt/nfsdata/nfsdata/linshuijin/BiomedCLIP")

if not BIOMEDCLIP_DIR.exists():
    raise FileNotFoundError(
        "BiomedCLIP weights directory missing; expected at /mnt/nfsdata/nfsdata/linshuijin/BiomedCLIP"
    )


def require_files(*relative_names: str) -> None:
    for name in relative_names:
        path = BIOMEDCLIP_DIR / name
        if not path.exists():
            raise FileNotFoundError(
                f"Required BiomedCLIP asset '{name}' not found under {BIOMEDCLIP_DIR}"
            )
