"""Reads OpenCodeInstruct parquet files for scripts/round6_build.py. Needs pyarrow and nothing from this project, so it can run
in any Python that has it:

    python -I -B data_gen/round6_parquet.py rows FILE     every row with average_test_score 1, as JSON lines
    python -I -B data_gen/round6_parquet.py types SIZE:URL...  one JSON line per file: its blocks of [type, first row, rows]

`types` asks the server for the footer and two small columns only. It uses curl, because Python's own connections hang on this
Mac (curl tries IPv4 and IPv6 at the same time, Python one after the other).
"""
import io
import itertools
import json
import subprocess
import sys

import pyarrow.parquet as pq


class Remote(io.RawIOBase):
    """A web file that is read with range requests."""

    def __init__(self, url, size):
        self.url, self.size, self.at, self.got = url, size, 0, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n=-1):
        n = self.size - self.at if n is None or n < 0 else min(n, self.size - self.at)
        if n <= 0:
            return b""
        data = subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "10", "--max-time", "60", "-r",
                               f"{self.at}-{self.at + n - 1}", self.url], capture_output=True, check=True).stdout
        if len(data) != n:
            raise OSError(f"asked for {n} bytes, got {len(data)}")
        self.at += n
        self.got += n
        return data


def rows(path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2000):
        for r in batch.to_pylist():
            if r["average_test_score"] is not None and float(r["average_test_score"]) == 1.0:
                print(json.dumps(r, ensure_ascii=False))


def types(arg):
    size, url = arg.split(":", 1)
    remote = Remote(url, int(size))
    t = pq.ParquetFile(remote, pre_buffer=False).read(["domain", "generation_algorithm"], use_threads=False).to_pydict()
    blocks, at = [], 0
    for name, run in itertools.groupby(f"{d}/{g}" for d, g in zip(t["domain"], t["generation_algorithm"])):
        n = len(list(run))
        blocks.append([name, at, n])
        at += n
    print(json.dumps({"url": url, "bytes_read": remote.got, "blocks": blocks}), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[2:]:
        {"rows": rows, "types": types}[sys.argv[1]](arg)
