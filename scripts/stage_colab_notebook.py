"""Embed the compact eval/ + data/eval/ tarball into a Colab notebook copy for upload.

Keeps git-tracked notebooks clean while making uploaded Colab notebooks 100%
self-contained (no GitHub auth or Google Drive OAuth required).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def build_eval_bundle_b64() -> tuple[str, int]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_dir in ("eval", "data/eval"):
            base = REPO / rel_dir
            for p in sorted(base.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    tf.add(p, arcname=str(p.relative_to(REPO)))
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw)


def stage_notebook(src_nb: Path, dst_nb: Path) -> None:
    nb = json.loads(src_nb.read_text(encoding="utf-8"))
    b64, raw_len = build_eval_bundle_b64()
    replaced = False
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        new_src = []
        for line in cell.get("source", []):
            if line.strip() == 'EVAL_BUNDLE_B64 = ""':
                new_src.append(f'EVAL_BUNDLE_B64 = "{b64}"\n')
                replaced = True
            else:
                new_src.append(line)
        cell["source"] = new_src
    if not replaced:
        raise ValueError(f'Could not find `EVAL_BUNDLE_B64 = ""` placeholder in {src_nb}')
    dst_nb.parent.mkdir(parents=True, exist_ok=True)
    dst_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Staged {dst_nb} (embedded bundle: {raw_len / 1024:.1f} KB gzipped, {len(b64) / 1024:.1f} KB b64)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="Source .ipynb in repo")
    ap.add_argument("dst", type=Path, help="Destination staged .ipynb path")
    args = ap.parse_args()
    stage_notebook(args.src, args.dst)


if __name__ == "__main__":
    main()
