"""Disposable Docker sandbox for compiling and executing generated Swift code.

Compile workers only run `swiftc`; generated binaries run exclusively in fresh
disposable containers (`--network none`, read-only root, non-root, all caps dropped,
cgroup memory/pids/cpu limits, CPU and file-size rlimits).
"""

from __future__ import annotations

import os
import queue
import secrets
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = os.environ.get(
    "SWIFT_DOCKER_IMAGE",
    "swift@sha256:ba9cf5581a1e3995eea88826033863114e2dbca8c0e7f6af1988d7cbb3fdce40",
)
FALLBACK_IMAGE = "swift:6.4-bookworm"


def resolve_image(image: str | None = None) -> str:
    if image:
        return image
    p = subprocess.run(
        ["docker", "image", "inspect", DEFAULT_IMAGE],
        capture_output=True,
    )
    if p.returncode == 0:
        return DEFAULT_IMAGE
    return FALLBACK_IMAGE


def jobs_root() -> Path:
    root = REPO / "data/sandbox/jobs"
    root.mkdir(parents=True, exist_ok=True)
    return root


@dataclass
class CompileResult:
    ok: bool
    job_dir: Path
    stderr: str
    seconds: float
    timed_out: bool = False
    # Check before truncating stderr. Long source excerpts can hide the diagnostic.
    swift_error: bool = False


@dataclass
class RunResult:
    status: str  # ok | nonzero | timeout | killed | output_truncated | error
    stdout: str = ""
    exit_code: int = -1
    stderr: str = ""
    seconds: float = 0.0


class CompilePool:
    """N long-lived Swift containers running only `swiftc`."""

    def __init__(
        self,
        workers: int = 4,
        image: str | None = None,
        compile_timeout_s: int = 60,
    ):
        self.image = resolve_image(image)
        self.n = max(1, workers)
        self.timeout_s = compile_timeout_s
        self.root = jobs_root()
        self.names = [f"sft-swc-{uuid.uuid4().hex[:8]}-{i}" for i in range(self.n)]
        self._free: queue.Queue[str] = queue.Queue()

    def __enter__(self) -> "CompilePool":
        for name in self.names:
            subprocess.run(
                [
                    "docker", "run", "-d", "--rm", "--name", name,
                    "--network", "none", "--cap-drop", "ALL",
                    "--security-opt", "no-new-privileges",
                    "--read-only", "--tmpfs", "/tmp:rw,exec,size=512m",
                    "--memory", "2g", "--memory-swap", "2g", "--pids-limit", "256",
                    "--user", "65534:65534", "-e", "HOME=/tmp",
                    "--mount", f"type=bind,source={self.root},target=/jobs",
                    self.image, "sleep", "infinity",
                ],
                check=True,
                capture_output=True,
            )
            self._free.put(name)
        return self

    def __exit__(self, *exc) -> None:
        subprocess.run(["docker", "rm", "-f", *self.names], capture_output=True)

    def new_job(self, source: str) -> Path:
        d = self.root / uuid.uuid4().hex[:16]
        d.mkdir()
        d.chmod(0o777)
        (d / "main.swift").write_text(source, encoding="utf-8")
        return d

    def compile(
        self,
        source: str,
        flags: tuple[str, ...] = ("-swift-version", "5", "-Onone"),
    ) -> CompileResult:
        job = self.new_job(source)
        name = self._free.get()
        t0 = time.monotonic()
        try:
            p = subprocess.run(
                [
                    "docker", "exec", name,
                    "timeout", "-s", "KILL", str(self.timeout_s),
                    "swiftc", *flags, "-static-stdlib",
                    "-module-cache-path", "/tmp/mc",
                    f"/jobs/{job.name}/main.swift", "-o", f"/jobs/{job.name}/a.out",
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_s + 15,
            )
            timed_out = p.returncode == 137
            return CompileResult(
                p.returncode == 0,
                job,
                p.stderr[-8000:],
                time.monotonic() - t0,
                timed_out,
                swift_error="error:" in p.stderr and "main.swift" in p.stderr,
            )
        except subprocess.TimeoutExpired:
            return CompileResult(False, job, "", time.monotonic() - t0, timed_out=True)
        finally:
            self._free.put(name)


def run_binary(
    job_dir: Path,
    *,
    image: str,
    run_timeout_s: int = 5,
    max_output_bytes: int = 1_048_576,
    max_capture_bytes: int = 65_536,
) -> RunResult:
    """Execute job_dir/a.out once in a fresh disposable container."""
    name = f"sft-swr-{uuid.uuid4().hex[:12]}"
    nonce = secrets.token_hex(8)
    script = (
        f"timeout -k 1 {run_timeout_s} /work/a.out </dev/null >/tmp/o 2>/tmp/e; c=$?; "
        f"printf '{nonce} BEGIN\\n'; head -c {max_capture_bytes} /tmp/o; "
        f"printf '\\n{nonce} EXIT=%s SIZE=%s\\n' $c $(wc -c < /tmp/o); "
        "head -c 4096 /tmp/e >&2"
    )
    cmd = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none", "--read-only",
        "--mount", f"type=bind,source={job_dir},target=/work,readonly",
        "--tmpfs", "/tmp:rw,size=16m",
        "--memory", "512m", "--memory-swap", "512m",
        "--cpus", "1", "--pids-limit", "64",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--ulimit", f"cpu={run_timeout_s + 2}",
        "--ulimit", f"fsize={max_output_bytes}",
        image, "/bin/sh", "-c", script,
    ]
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=run_timeout_s + 15)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return RunResult("timeout", seconds=time.monotonic() - t0)

    out = p.stdout.decode(errors="replace")
    err = p.stderr[:16384].decode(errors="replace")
    secs = time.monotonic() - t0

    parts = out.split(f"{nonce} BEGIN\n", 1)
    if len(parts) < 2:
        return RunResult("error", stderr=err, seconds=secs)
    body, sep, tail = parts[1].rpartition(f"\n{nonce} EXIT=")
    if not sep:
        return RunResult("error", stderr=err, seconds=secs)
    code_s, _, size_s = tail.split("\n", 1)[0].partition(" SIZE=")
    code = int(code_s)
    size = int(size_s or 0)

    if code == 124:
        status = "timeout"
    elif code in (137, 152, 153):
        status = "killed"
    elif size > len(body.encode()):
        status = "output_truncated"
    elif code != 0:
        status = "nonzero"
    else:
        status = "ok"
    return RunResult(status=status, stdout=body, exit_code=code, stderr=err, seconds=secs)


def _parse_nonce_output(
    out: str, err: str, nonce: str, secs: float
) -> RunResult:
    parts = out.split(f"{nonce} BEGIN\n", 1)
    if len(parts) < 2:
        return RunResult("error", stderr=err, seconds=secs)
    body, sep, tail = parts[1].rpartition(f"\n{nonce} EXIT=")
    if not sep:
        return RunResult("error", stderr=err, seconds=secs)
    code_s, _, size_s = tail.split("\n", 1)[0].partition(" SIZE=")
    code = int(code_s)
    size = int(size_s or 0)

    if code == 124:
        status = "timeout"
    elif code in (137, 152, 153):
        status = "killed"
    elif size > len(body.encode()):
        status = "output_truncated"
    elif code != 0:
        status = "nonzero"
    else:
        status = "ok"
    return RunResult(status=status, stdout=body, exit_code=code, stderr=err, seconds=secs)


def _assert_colab_linux() -> None:
    if sys.platform != "linux":
        raise RuntimeError(
            "The 'colab' backend is only permitted inside disposable Linux VMs "
            "(never on macOS/host). Use the default 'docker' backend on macOS."
        )


class LocalCompilePool:
    """Linux-only compile pool for disposable Colab VMs (never allowed on macOS)."""

    def __init__(
        self,
        workers: int = 4,
        compile_timeout_s: int = 60,
    ):
        _assert_colab_linux()
        self.image = "colab-linux"
        self.n = max(1, workers)
        self.timeout_s = compile_timeout_s
        self.root = Path(f"/tmp/swiftbench_jobs_{uuid.uuid4().hex[:8]}")
        self.mc_root = Path(f"/tmp/swiftbench_mc_{uuid.uuid4().hex[:8]}")
        self._free: queue.Queue[Path] = queue.Queue()

    def __enter__(self) -> "LocalCompilePool":
        _assert_colab_linux()
        self.root.mkdir(parents=True, exist_ok=True)
        for i in range(self.n):
            mc = self.mc_root / f"w{i}"
            mc.mkdir(parents=True, exist_ok=True)
            self._free.put(mc)
        return self

    def __exit__(self, *exc) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.mc_root, ignore_errors=True)

    def new_job(self, source: str) -> Path:
        d = self.root / uuid.uuid4().hex[:16]
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.swift").write_text(source, encoding="utf-8")
        return d

    def compile(
        self,
        source: str,
        flags: tuple[str, ...] = ("-swift-version", "5", "-Onone"),
    ) -> CompileResult:
        _assert_colab_linux()
        job = self.new_job(source)
        mc = self._free.get()
        t0 = time.monotonic()
        try:
            p = subprocess.run(
                [
                    "timeout", "-s", "KILL", str(self.timeout_s),
                    "swiftc", *flags,
                    "-module-cache-path", str(mc),
                    str(job / "main.swift"), "-o", str(job / "a.out"),
                ],
                capture_output=True,
                text=True,
                timeout=self.timeout_s + 15,
            )
            timed_out = p.returncode == 137
            return CompileResult(
                p.returncode == 0,
                job,
                p.stderr[-8000:],
                time.monotonic() - t0,
                timed_out,
            )
        except subprocess.TimeoutExpired:
            return CompileResult(False, job, "", time.monotonic() - t0, timed_out=True)
        finally:
            self._free.put(mc)


def run_binary_local(
    job_dir: Path,
    *,
    run_timeout_s: int = 5,
    max_output_bytes: int = 1_048_576,
    max_capture_bytes: int = 65_536,
) -> RunResult:
    """Execute job_dir/a.out inside a disposable Linux Colab VM with rlimits."""
    _assert_colab_linux()
    nonce = secrets.token_hex(8)
    fsize_blocks = max(1, max_output_bytes // 512)
    out_f = job_dir / "o"
    err_f = job_dir / "e"
    script = (
        f"ulimit -t {run_timeout_s + 2} -f {fsize_blocks} 2>/dev/null || true; "
        f"timeout -k 1 {run_timeout_s} '{job_dir}/a.out' </dev/null >'{out_f}' 2>'{err_f}'; c=$?; "
        f"printf '{nonce} BEGIN\\n'; head -c {max_capture_bytes} '{out_f}'; "
        f"printf '\\n{nonce} EXIT=%s SIZE=%s\\n' $c $(wc -c < '{out_f}'); "
        f"head -c 4096 '{err_f}' >&2"
    )
    t0 = time.monotonic()
    try:
        p = subprocess.run(
            ["/bin/sh", "-c", script],
            capture_output=True,
            timeout=run_timeout_s + 15,
            cwd=str(job_dir),
        )
    except subprocess.TimeoutExpired:
        return RunResult("timeout", seconds=time.monotonic() - t0)

    out = p.stdout.decode(errors="replace")
    err = p.stderr[:16384].decode(errors="replace")
    return _parse_nonce_output(out, err, nonce, time.monotonic() - t0)


def cleanup_job(job_dir: Path) -> None:
    shutil.rmtree(job_dir, ignore_errors=True)


def swift_version(image: str | None = None, backend: str = "docker") -> str:
    if backend == "colab":
        _assert_colab_linux()
        p = subprocess.run(["swift", "--version"], capture_output=True, text=True)
        return p.stdout.splitlines()[0] if p.stdout else p.stderr.strip()
    img = resolve_image(image)
    p = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", img, "swift", "--version"],
        capture_output=True,
        text=True,
    )
    return p.stdout.splitlines()[0] if p.stdout else p.stderr.strip()
