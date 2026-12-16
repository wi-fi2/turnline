"""Write results/data_provenance.json: where the benchmark data and models came from, from the local
data/ directory (which is not committed). Licence strings were read from the sources' pages on the
date given and are copied here, not fetched.

python scripts/provenance.py [--data data]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from turnline.bench_live import IGNORE
from turnline.data import EDACC, LANGUAGES, SMART_TURN, pick_shards
from turnline.endpoint.dataset import _order
from turnline.endpoint.smartturn import URL as SMART_TURN_URL
from turnline.paths import WHISPER_REVISIONS
from turnline.tts import VOICE_REV, VOICES
from turnline.vad import SILERO_URL

CHECKED = "2026-12-16"
WHISPER_FILES = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    root = Path(args.data)

    manifest = [json.loads(line) for line in (root / "manifest.jsonl").open()]
    asr = [json.loads(line) for line in (root / "features" / "asr.jsonl").open()]
    by_id = {r["id"]: r for r in manifest}
    edacc = [json.loads(line) for line in (root / "edacc" / "manifest.jsonl").open()]
    edacc_used = [r for r in edacc if r["text"].strip() != IGNORE]

    shards = {s: sorted({int(r["shard"].split("/")[1]) for r in manifest if r["shard"].startswith(s + "/")}) for s in SMART_TURN}

    eng_order = [r["id"] for r in _order([r for r in manifest if r["language"] == "eng"])]
    transcribed = {r["id"] for r in asr}
    in_prefix = sum(1 for i in eng_order[: len(transcribed)] if i in transcribed)

    def counts(rows):
        c = Counter((r["split"], r["language"], "synthetic" if r["synthetic"] else "human") for r in rows)
        return {"/".join(k): v for k, v in sorted(c.items())}

    model_files = {
        "silero_vad.onnx": "data/models/silero_vad.onnx",
        "smart-turn-v3.2-cpu.onnx": "data/models/smart-turn-v3.2-cpu.onnx",
        **{f"faster-whisper-base/{f}": f"data/models/faster-whisper-base/{f}" for f in WHISPER_FILES},
        **{f"piper/en_US-ljspeech-medium{e}": f"data/models/piper/en_US-ljspeech-medium{e}" for e in (".onnx", ".onnx.json")},
    }
    sizes = {k: Path(v).stat().st_size for k, v in model_files.items() if Path(v).exists()}

    out = {
        "generated_by": "scripts/provenance.py from the local data/ directory",
        "smart_turn_data": {
            "repos": {
                split: {
                    "repo": repo,
                    "revision": rev,
                    "shards_total": n,
                    "shards_picked": shards[split],
                    "matches_seeded_pick": shards[split] == pick_shards(n, len(shards[split]), args.seed),
                }
                for split, (repo, rev, n) in SMART_TURN.items()
            },
            "seed": args.seed,
            "languages_kept": list(LANGUAGES),
            "licence": "cc-by-4.0",
            "licence_source": f"dataset card metadata and body of both repos, read {CHECKED}: 'This dataset is licensed under the "
            "Creative Commons Attribution 4.0 International License (CC BY 4.0).' The cards also credit third-party audio "
            "(Liva AI, Midcentury, MundoAI) and CC0 freesound noise without stating their terms separately.",
            "clips": len(manifest),
            "clips_per_shard": dict(sorted(Counter(r["shard"] for r in manifest).items())),
            "clips_by_split_language_source": counts(manifest),
        },
        "asr_pass": {
            "model": sorted({r["asr_model"] for r in asr}),
            "clips_transcribed": len(asr),
            "by_split_language_source": counts([by_id[r["id"]] for r in asr]),
            "in_first_n_of_fixed_order": in_prefix,
            "note": "English clips, transcribed in the fixed hash order of endpoint/dataset.py and stopped for time. "
            "in_first_n_of_fixed_order counts how many of them are among the first N (= clips_transcribed) clips of that "
            "order; the rest were transcribed at the start of the run (cause not recorded), so `--asr-limit` does not "
            "regenerate the set exactly.",
        },
        "edacc": {
            "repo": EDACC[0],
            "revision": EDACC[1],
            "licence": "Public Domain, Creative Commons Attribution-ShareAlike International Public License (CC-BY-SA)",
            "licence_source": f"dataset card, 'Licensing Information', read {CHECKED}; it names both without saying which part "
            "each covers. Only per-utterance counts are committed, no audio or text.",
            "utterances_sampled": len(edacc),
            "utterances_scored": len(edacc_used),
            "utterances_per_speaker": dict(Counter(r["speaker"] for r in edacc_used).most_common()),
        },
        "models": {
            "smart_turn": {
                "url": SMART_TURN_URL,
                "licence": "bsd-2-clause (model card metadata)",
                "parameters": "about 8 M: model card 'Params: 8M'; GitHub README 'approximately 8M parameters' "
                "(Whisper Tiny encoder with a linear classifier)",
            },
            "silero_vad": {"url": SILERO_URL, "licence": "MIT"},
            "faster_whisper": {f"Systran/faster-whisper-{k}": v for k, v in WHISPER_REVISIONS.items()},
            "piper_voices": {
                "repo": "rhasspy/piper-voices",
                "revision": VOICE_REV,
                "repo_licence": "mit",
                "voices": {
                    "ljspeech": {
                        "file": VOICES["ljspeech"][0],
                        "dataset_licence": "public domain (MODEL_CARD: 'License: public domain', LJ Speech)",
                        "used_for": "serve and the Docker image",
                    },
                    "lessac": {
                        "file": VOICES["lessac"][0],
                        "dataset_licence": "Blizzard 2013 Lessac research licence (MODEL_CARD links "
                        "cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html): research purposes only, "
                        "no commercial use, no distribution of the materials",
                        "used_for": "the committed live replay and barge-in results; not baked into the image",
                    },
                },
            },
        },
        "serve_model_downloads_bytes": {"files": sizes, "total": sum(sizes.values())},
    }
    Path("results/data_provenance.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("smart_turn_data", "asr_pass")}, indent=1)[:2000])


if __name__ == "__main__":
    main()
