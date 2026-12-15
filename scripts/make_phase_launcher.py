"""Build a compact single-line Colab launcher that updates repo scripts and runs a command."""

from __future__ import annotations

import argparse
import ast
import base64
import io
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DEFAULT_PATHS = [
    "eval",
    "data/eval",
    "data_gen",
    "scripts/augment_context_splits.py",
    "scripts/colab_phase1_data.py",
    "scripts/colab_phase2_sft.py",
    "scripts/colab_phase3_grpo.py",
    "scripts/lora_utils.py",
    "scripts/train_state.py",
    "scripts/bf16_optim.py",
    "scripts/colab_soup_sweep.py",
    "scripts/colab_scale_run_all.py",
    "scripts/colab_round2_data.py",
    "scripts/colab_round3_data.py",
    "scripts/colab_round3_run_all.py",
    "scripts/colab_r4_smoke_profile.py",
]


def bundle_members(include_paths: list[str] = DEFAULT_PATHS, repo: Path = REPO) -> list[str]:
    """Repo-relative paths of every file the launcher archive carries, in archive order."""
    out: list[str] = []
    for rel in include_paths:
        t = repo / rel
        if t.is_file():
            out.append(rel)
        elif t.is_dir():
            for p in sorted(t.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    out.append(str(p.relative_to(repo)))
    return out


def build_launcher(out_path: Path, cmd_args: list[str], include_paths: list[str] = DEFAULT_PATHS) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tf:
        for rel in bundle_members(include_paths):
            tf.add(REPO / rel, arcname=rel)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cmd_repr = repr(cmd_args)
    code = (
        "import base64,io,subprocess,sys,tarfile;"
        "from pathlib import Path;"
        "d=Path(\"/content/SwiftFineTunedModelv1\");"
        "d.mkdir(parents=True,exist_ok=True);"
        f"tarfile.open(fileobj=io.BytesIO(base64.b64decode(\"{b64}\")),mode=\"r:xz\").extractall(d);"
        "print(\"UPDATED_SCRIPTS_OK\",flush=True);"
        f"p=subprocess.Popen([sys.executable,\"-u\",*{cmd_repr}],cwd=str(d),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);"
        "[print(l,end=\"\",flush=True) for l in p.stdout];"
        "rc=p.wait();"
        "assert rc==0,f\"exit {rc}\""
    )
    ast.parse(code)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")
    print(f"Wrote {out_path} ({len(code)} chars, {len(buf.getvalue())} xz bytes)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Arguments after python3 -u (e.g. scripts/colab_phase1_data.py ...)")
    args = ap.parse_args()
    cmd = [c for c in args.cmd if c != "--"]
    if not cmd:
        raise SystemExit("Provide command args after out path")
    build_launcher(args.out, cmd)


if __name__ == "__main__":
    main()
