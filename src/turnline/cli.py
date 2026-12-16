"""turnline command line: serve, bench, train-endpoint, and the data steps they need."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .tts import DEFAULT_VOICE, VOICES

RESULTS = Path("results")


def _data_root(args) -> Path:
    return Path(args.data)


def cmd_prepare(args) -> None:
    from .data import prepare_edacc, prepare_smart_turn

    root = _data_root(args)
    prepare_smart_turn(root, args.train_shards, args.test_shards, args.seed)
    prepare_edacc(root, args.edacc, args.seed)


def cmd_features(args) -> None:
    from .endpoint.dataset import build_acoustic, build_asr

    root = _data_root(args)
    if args.which in ("acoustic", "all"):
        build_acoustic(root, root / "features")
    if args.which in ("asr", "all"):
        build_asr(root, root / "features", model=args.asr_model, limit=args.asr_limit)


def cmd_train(args) -> None:
    """Train the endpointer, pick its policy on validation, benchmark on test, and save the model."""
    from .endpoint.bench import run
    from .server import MODEL_DIR

    root = _data_root(args)
    res = run(
        root,
        root / "features",
        RESULTS / "endpointing.json",
        b=args.bootstrap,
        seed=args.seed,
        model_dir=None if args.no_save else MODEL_DIR,
    )
    from .report import endpointing_table

    print(endpointing_table(res))


def cmd_bench(args) -> None:
    root = _data_root(args)
    if args.suite == "endpoint":
        from .endpoint.bench import run
        from .report import endpointing_table

        res = run(root, root / "features", RESULTS / "endpointing.json", b=args.bootstrap, seed=args.seed)
        print(endpointing_table(res))
    elif args.suite == "replay":
        from .bench_live import replay_bench

        res = asyncio.run(replay_bench(root, args.policy, args.episodes, args.seed, args.llm_mode, pace=args.pace))
        print(json.dumps(res["summary"], indent=1))
    elif args.suite == "barge-in":
        from .bench_live import barge_in_bench

        res = asyncio.run(barge_in_bench(root, args.episodes, args.seed, args.llm_mode))
        print(json.dumps(res["summary"], indent=1))
    elif args.suite == "wer":
        from .bench_live import wer_bench

        print(json.dumps(wer_bench(root, args.asr_model, threads=args.threads)["summary"], indent=1))


def cmd_fetch_models(args) -> None:
    """Download every model `serve` needs, so a container starts without network access."""
    from .endpoint.smartturn import URL as ST_URL
    from .paths import fetch, whisper_dir
    from .tts import PiperTTS
    from .vad import SileroVAD

    SileroVAD()
    fetch(ST_URL, "smart-turn-v3.2-cpu.onnx")
    for size in args.whisper:
        whisper_dir(size)
    PiperTTS(voice=args.voice)
    print("models ready")


def cmd_serve(args) -> None:
    import uvicorn

    from .server import ServeConfig, create_app

    cfg = ServeConfig(
        policy=args.policy,
        llm_mode=args.llm_mode,
        llm_cache=args.llm_cache,
        asr=args.asr,
        tts=args.tts,
        voice=args.voice,
        traces=args.traces,
        log_text=args.log_text,
        trust_proxy=args.trust_proxy,
    )
    uvicorn.run(create_app(cfg, preload=True), host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="turnline", description=__doc__)
    p.add_argument("--data", default="data", help="where downloaded data and features live (default: ./data)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="download the seeded Smart Turn shards and EdAcc clips")
    s.add_argument("--train-shards", type=int, default=4)
    s.add_argument("--test-shards", type=int, default=3)
    s.add_argument("--edacc", type=int, default=200)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser("features", help="precompute VAD, prosody, Smart Turn scores and Whisper transcripts")
    s.add_argument("which", choices=["acoustic", "asr", "all"], nargs="?", default="all")
    s.add_argument("--asr-model", default="base")
    s.add_argument("--asr-limit", type=int, default=2400, help="English clips to transcribe (see data_provenance.json)")
    s.set_defaults(fn=cmd_features)

    s = sub.add_parser("train-endpoint", help="train the endpointer, choose its policy, write results and the model")
    s.add_argument("--bootstrap", type=int, default=1000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--no-save", action="store_true", help="do not overwrite the shipped model")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("bench", help="run a benchmark suite")
    s.add_argument("suite", choices=["endpoint", "replay", "barge-in", "wer"])
    s.add_argument("--policy", default="learned", help="replay: learned | smart-turn | fixed-<ms>")
    s.add_argument("--episodes", type=int, default=40)
    s.add_argument("--pace", type=float, default=1.0, help="replay: 1 = real time, 0 = as fast as possible")
    s.add_argument("--llm-mode", default="demo", choices=["auto", "replay", "live", "demo"])
    s.add_argument("--asr-model", default="base")
    s.add_argument("--threads", type=int, default=2, help="wer: ASR threads")
    s.add_argument("--bootstrap", type=int, default=1000)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("fetch-models", help="download the VAD, ASR, TTS and Smart Turn models")
    s.add_argument("--whisper", nargs="+", default=["base"])
    s.add_argument("--voice", default=DEFAULT_VOICE, choices=sorted(VOICES), help="Piper voice (see tts.py for licences)")
    s.set_defaults(fn=cmd_fetch_models)

    s = sub.add_parser("serve", help="run the voice agent (web client + WebSocket)")
    s.add_argument("--policy", default="learned")
    s.add_argument("--llm-mode", default="auto", choices=["auto", "replay", "live", "demo"])
    s.add_argument("--llm-cache", default="recordings/llm")
    s.add_argument("--asr", default="base", help="faster-whisper size (tiny, base) or 'groq'")
    s.add_argument("--tts", default="piper", choices=["piper", "tone"])
    s.add_argument("--voice", default=DEFAULT_VOICE, choices=sorted(VOICES), help="Piper voice (see tts.py for licences)")
    s.add_argument("--traces", default="traces/turns.jsonl")
    s.add_argument("--log-text", action="store_true", help="also log transcripts and replies (off by default)")
    s.add_argument("--trust-proxy", action="store_true", help="client IP = last X-Forwarded-For hop (proxy-appended)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
