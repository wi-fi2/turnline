"""Fetch the benchmark data: a seeded sample of Smart Turn v3.2 shards and EdAcc Indian-English clips.

Audio is written to data/clips/<id>.flac as it arrives in the source parquet (no re-encoding), and
one manifest row per clip goes to data/manifest.jsonl. Shards are deleted after extraction, so the
peak disk use is one shard (~0.5 GB) plus the kept clips.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

SMART_TURN = {
    "train": ("pipecat-ai/smart-turn-data-v3.2-train", "f8c95d284595defb6b88a715c356cbc5c31b7ad1", 83),
    "test": ("pipecat-ai/smart-turn-data-v3.2-test", "dfc179241fee65b0efe81ca37786f41ce26f38ec", 10),
}
EDACC = ("edinburghcstr/edacc", "d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66")
LANGUAGES = ("eng", "hin")


def pick_shards(n_total: int, k: int, seed: int) -> list[int]:
    return sorted(random.Random(seed).sample(range(n_total), k))


def split_of(clip_id: str, source_split: str, val_share: float = 0.2) -> str:
    """The official test split stays test. Train clips go to train/val by a hash of the id, so the
    assignment does not depend on download order or on which other shards were fetched."""
    if source_split == "test":
        return "test"
    h = int(hashlib.sha256(clip_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_share else "train"


def _download(repo: str, rev: str, filename: str, out: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=rev, local_dir=out / "raw"))


def prepare_smart_turn(out: Path, train_shards: int = 4, test_shards: int = 3, seed: int = 0) -> int:
    import pyarrow.parquet as pq

    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    done = {json.loads(line)["shard"] for line in manifest.open()} if manifest.exists() else set()
    written = 0
    for source_split, n in (("test", test_shards), ("train", train_shards)):
        repo, rev, n_total = SMART_TURN[source_split]
        for shard in pick_shards(n_total, n, seed):
            filename = f"data/train-{shard:05d}-of-{n_total:05d}.parquet"
            tag = f"{source_split}/{shard}"
            if tag in done:
                continue
            path = _download(repo, rev, filename, out)
            rows = []
            pf = pq.ParquetFile(path)
            for rg in range(pf.metadata.num_row_groups):
                for r in pf.read_row_group(rg).to_pylist():
                    if r["language"] not in LANGUAGES:
                        continue
                    (clips / f"{r['id']}.flac").write_bytes(r["audio"]["bytes"])
                    rows.append(
                        {
                            "id": r["id"],
                            "split": split_of(r["id"], source_split),
                            "shard": tag,
                            "language": r["language"],
                            "complete": bool(r["endpoint_bool"]),
                            "synthetic": bool(r["synthetic"]),
                            "source": r["dataset"],
                            "midfiller": r["midfiller"],
                            "endfiller": r["endfiller"],
                        }
                    )
            with manifest.open("a") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
            written += len(rows)
            path.unlink()
            print(f"{tag}: {len(rows)} clips", flush=True)
    return written


def prepare_edacc(out: Path, n: int = 200, seed: int = 0) -> int:
    """A seeded sample of EdAcc test utterances whose speaker accent is labelled Indian English."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    dest = out / "edacc"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "manifest.jsonl"
    if manifest.exists():
        return sum(1 for _ in manifest.open())
    repo, rev = EDACC
    fs = HfFileSystem()
    rows = []
    for f in sorted(fs.glob(f"datasets/{repo}@{rev}/data/test-*.parquet")):
        local = _download(repo, rev, "data/" + f.split("/")[-1], out)
        for r in pq.read_table(local).to_pylist():
            if r["accent"] == "Indian English" and r["text"].strip():
                rows.append(r)
        local.unlink()
    rows.sort(key=lambda r: hashlib.sha256(r["audio"]["bytes"]).hexdigest())
    random.Random(seed).shuffle(rows)
    kept = rows[:n]
    with manifest.open("w") as fh:
        for i, r in enumerate(kept):
            ext = Path(r["audio"].get("path") or "x.wav").suffix or ".wav"
            name = f"edacc-{i:04d}{ext}"
            (dest / name).write_bytes(r["audio"]["bytes"])
            fh.write(json.dumps({"file": name, "text": r["text"], "speaker": r["speaker"], "l1": r["l1"]}) + "\n")
    print(f"edacc: kept {len(kept)} of {len(rows)} Indian-English test utterances", flush=True)
    return len(kept)


def load_manifest(root: Path) -> list[dict]:
    return [json.loads(line) for line in (root / "manifest.jsonl").open()]
