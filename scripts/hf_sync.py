"""Mirror a training run directory to a Hugging Face model repo (for ephemeral machines).

    # restore the latest checkpoint + metrics into a fresh run dir (no-op if repo is empty)
    python scripts/hf_sync.py pull RUN_DIR REPO_ID
    # watch RUN_DIR and upload after every epoch until process PID exits
    python scripts/hf_sync.py push RUN_DIR REPO_ID --pid PID [--keep-every 10]

Uploaded: checkpoint.pt (latest), metrics.jsonl, .hydra/config.yaml, and
checkpoints/epoch_N.pt for every N divisible by --keep-every.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

RESTORE = ["checkpoint.pt", "metrics.jsonl"]


def pull(run_dir: Path, repo_id: str) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in RESTORE:
        if (run_dir / name).exists():
            print(f"keep local {name}", flush=True)
            continue
        try:
            hf_hub_download(repo_id, name, local_dir=run_dir)
            print(f"restored {name} from {repo_id}", flush=True)
        except (EntryNotFoundError, RepositoryNotFoundError):
            print(f"{name}: not on {repo_id}", flush=True)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _latest_epoch(run_dir: Path) -> int:
    eps = [int(m.group(1)) for p in (run_dir / "checkpoints").glob("epoch_*.pt")
           if (m := re.fullmatch(r"epoch_(\d+)\.pt", p.name))]
    return max(eps, default=0)


def push(run_dir: Path, repo_id: str, pid: int, keep_every: int, interval: float,
         private: bool) -> None:
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    synced = -1
    while True:
        running = _alive(pid)
        epoch = _latest_epoch(run_dir)
        if epoch > synced and (run_dir / "checkpoint.pt").exists():
            ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(run_dir / n))
                   for n in ["checkpoint.pt", "metrics.jsonl", ".hydra/config.yaml"]
                   if (run_dir / n).exists()]
            if keep_every and epoch % keep_every == 0:
                name = f"checkpoints/epoch_{epoch}.pt"
                ops.append(CommitOperationAdd(path_in_repo=name,
                                              path_or_fileobj=str(run_dir / name)))
            try:
                api.create_commit(repo_id, operations=ops, commit_message=f"epoch {epoch}")
                synced = epoch
                print(f"[{time.ctime()}] pushed epoch {epoch} to {repo_id}", flush=True)
            except Exception as e:  # network hiccup: retry next tick
                print(f"[{time.ctime()}] push failed ({e!r}); retrying", flush=True)
        if not running:
            if (run_dir / "metrics.jsonl").exists():  # final metrics after last epoch
                try:
                    api.upload_file(path_or_fileobj=str(run_dir / "metrics.jsonl"),
                                    path_in_repo="metrics.jsonl", repo_id=repo_id,
                                    commit_message="final metrics")
                except Exception as e:
                    print(f"final metrics push failed ({e!r})", flush=True)
            print(f"[{time.ctime()}] training pid {pid} exited; sync stopped", flush=True)
            return
        time.sleep(interval)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pull", "push"])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("repo_id")
    ap.add_argument("--pid", type=int)
    ap.add_argument("--keep-every", type=int, default=10)
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    if a.mode == "pull":
        pull(a.run_dir, a.repo_id)
    else:
        if a.pid is None:
            ap.error("push needs --pid")
        push(a.run_dir, a.repo_id, a.pid, a.keep_every, a.interval, a.private)


if __name__ == "__main__":
    main()
