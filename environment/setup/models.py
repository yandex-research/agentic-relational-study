"""Materialize only the checkpoint files visible to the workers."""

import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

KUMO_REV = "3c3e10bbdb590ace29e7026847f92db3c603096d"
cache = Path(sys.argv[1]) if len(sys.argv) > 1 else None
kit = Path(__file__).resolve().parents[1] / "kits/models-v1/input"
repo = kit / "models/hub/models--nvidia--Kumo-Tabular"
for line in Path(__file__).with_name("models.sha256").read_text().splitlines():
    expected, key = line.split("  ")
    dest = kit / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        if dest.name == "v1.0.1":
            dest.write_text(KUMO_REV)
        else:
            rel = dest.relative_to(kit / "models")
            if cache:
                src = cache / rel
            elif rel.parts[0] == "tabpfn":
                src = hf_hub_download("Prior-Labs/tabpfn_3_5", rel.name)
            else:
                src = hf_hub_download(
                    "nvidia/Kumo-Tabular",
                    str(rel.relative_to("kumo")),
                    revision=KUMO_REV,
                )
            shutil.copyfile(src, dest)
    with dest.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected checkpoint {dest}")
link = repo / "snapshots" / KUMO_REV
link.parent.mkdir(exist_ok=True)
if not link.exists():
    link.symlink_to("../../../kumo", target_is_directory=True)
assert link.resolve() == kit / "models/kumo"
