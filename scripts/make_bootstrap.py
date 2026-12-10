"""Generate a single-cell Colab bootstrap Python script embedding minimal repo files.

Bundles eval/, data/eval/swifteval/, and scripts/colab_phase0_runner.py (~18 KB gzipped),
unpacks into /content/SwiftFineTunedModelv1, and streams the runner live.
"""

from __future__ import annotations

import argparse
import base64
import io
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

INCLUDE_PATHS = [
    "eval",
    "data/eval/swifteval",
    "scripts/colab_phase0_runner.py",
]


def build_bootstrap(out_path: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for rel in INCLUDE_PATHS:
            target = REPO / rel
            if target.is_file():
                tf.add(target, arcname=rel)
            elif target.is_dir():
                for p in sorted(target.rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                        tf.add(p, arcname=str(p.relative_to(REPO)))
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    wrapped = "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100))

    code = f'''# Phase 0 Bootstrap — Unpack SwiftFineTunedModelv1 eval harness & run sweep + Swift 6.4 scoring
import base64, io, subprocess, sys, tarfile
from pathlib import Path

REPO_DIR = Path("/content/SwiftFineTunedModelv1")
REPO_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_B64 = """\\
{wrapped}
"""

raw = base64.b64decode("".join(BUNDLE_B64.split()))
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    tf.extractall(REPO_DIR)
print(f"Unpacked {{len(raw) / 1024:.1f}} KB -> {{REPO_DIR}}", flush=True)

proc = subprocess.Popen(
    [sys.executable, "-u", str(REPO_DIR / "scripts/colab_phase0_runner.py")],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Phase 0 runner exited with code {{rc}}")
'''
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")
    print(f"Wrote {out_path} ({len(code) / 1024:.1f} KB total, {len(raw) / 1024:.1f} KB gzipped bundle)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    build_bootstrap(args.out)


if __name__ == "__main__":
    main()
