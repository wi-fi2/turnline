# turnline

**A streaming voice agent that learns when you have finished talking.** The browser streams 16 kHz
audio over a WebSocket; the server runs VAD → end-of-turn detection → ASR → LLM → TTS, tracks a
latency budget for every stage, and stops talking the moment you talk over it.

The part under test is the endpointer: the decision that the user's turn is over. Most voice
agents wait for a fixed stretch of silence. Wait too little and the agent cuts people off when they
pause mid-sentence; wait too long and every reply starts late. turnline scores each pause with a
small gradient-boosted model over prosody (pitch and energy at the end of speech, speaking rate,
earlier pauses) and transcript cues (a trailing "and", "um", or no final punctuation), and waits
only as long as that score says it should. The benchmark asks whether that beats a fixed timer at
the same rate of cutting people off, and compares Pipecat's Smart Turn v3.2 under the same rules.

**It does not.** On held-out Smart Turn v3.2 English clips, with every policy tuned on validation
to cut people off no more often than a 700 ms timer (the comparison fixed before any test result
was seen; one method fix made after the first run is described under Method):

| endpointer | cut-off rate [95% CI] | Δ vs fixed 700 ms, pp | turn-over decision p50 / p95 | Δ p50 vs fixed [95% CI] |
|---|---|---|---|---|
| fixed 700 ms timer | 10.3% [8.7, 11.9] | | 704 / 704 ms | |
| Smart Turn v3.2 (audio, ~8 M params) | 11.1% [9.4, 12.5] | +0.7 [−1.2, +2.6] | 436 / 735 ms | **−268 ms [−275, −259]** |
| turnline GBM, prosody only | 9.7% [8.1, 11.4] | −0.6 [−2.4, +1.3] | 1024 / 1024 ms | +320 ms [−288, +320] |
| turnline GBM, prosody + transcript | 6.2% [5.0, 7.5] | −4.1 [−5.2, −3.1] | 1901 / 3735 ms | +1197 ms [+1157, +1238] |

478 finished and 548 unfinished test turns; intervals are 1000 paired bootstrap resamples. The
decision time is from the last speech frame to "the turn is over", measured model compute included.

- **Smart Turn beats the timer**: 268 ms sooner at the median for a cut-off rate the data cannot
  tell apart from the timer's. Its p95 is no better (+31 ms [−6, +80]).
- **turnline's own model loses.** Prosody alone separates finished from unfinished turns poorly
  (test AUC 0.773 against Smart Turn's 0.978), so to stay under the cut-off target it mostly waits
  out a 1 s fallback. Adding the transcript lifts AUC to 0.906 and cuts people off less (6.2%), but
  the model has to wait for the transcript, and Whisper-base on this CPU takes 1.7 s (p50).
- **On this machine none of it reaches the user.** Every policy starts ASR at the 224 ms VAD check,
  and the transcript is ready later than any of them decides: end of speech to "turn over and
  transcript in hand" is 1901 / 3735 ms (p50 / p95) for all four, a difference of exactly 0. The
  endpointer only matters once ASR is faster than the timer (streaming or hosted ASR).

```mermaid
flowchart LR
    MIC([Browser mic<br/>AudioWorklet 16 kHz]) -- PCM over WebSocket --> VAD[Silero VAD<br/>32 ms frames]
    VAD -- speech start while agent talks --> BI{{barge-in:<br/>cancel LLM + TTS,<br/>flush playback}}
    VAD -- 224 ms of silence --> EP{Endpointer<br/>fixed timer / learned / Smart Turn}
    VAD -- 224 ms of silence, speculative --> ASR[ASR<br/>faster-whisper base]
    ASR -. transcript, for the text model .-> EP
    EP -- turn over --> LLM[LLM, streamed<br/>Groq, or recorded replies]
    ASR -- transcript --> LLM
    LLM -- sentence chunks --> TTS[Piper TTS<br/>CPU]
    TTS -- PCM + turn id --> PLAY([Browser playback<br/>AudioWorklet])
    EP & ASR & LLM & TTS -. spans .-> B[(Budget + JSONL traces<br/>p50 / p95 per stage)]
```

## Try it in a minute (no API key)

```bash
pip install -e ".[speech]"
(cd web && npm ci && npm run build)   # builds the client into the Python package
turnline fetch-models                 # Silero VAD, Whisper base, Piper voice, Smart Turn (~220 MB)
turnline serve --llm-mode demo        # open http://127.0.0.1:7860 and press Talk
```

Demo mode answers from replies recorded once from the LLM and replays them at their recorded token
timing; the page says so. Set `GROQ_API_KEY` and drop `--llm-mode demo` for live replies (each new
reply is recorded under `recordings/llm/`). The test suite needs neither models nor a key:

```bash
pip install -e ".[dev]" && pytest -q        # Python: session, endpointing, barge-in, replay, protocol
cd web && npm ci && npm test && npm run build
```

## Method

**Data.** [Smart Turn v3.2](https://huggingface.co/pipecat-ai) train and test sets (CC-BY 4.0),
pinned revisions, English and Hindi. Seed 0 picks 4 of the 83 train shards and 3 of the 10 test
shards (6,495 clips). Clips from train shards go 80/20 to train/validation by a hash of the clip id;
test shards are only ever scored. Whisper transcripts were run on 2,412 English clips in a fixed,
seeded order across all splits (the pass was capped for time at 2,400 and stopped just past it), so the benchmark uses 1,099 train,
287 validation and 1,026 test clips. 30.0% of the English test clips are synthetic (TTS); all
Hindi clips are. Each clip is cut at the last VAD speech frame plus 200 ms, because the trailing
silence in the dataset is a recording artefact: about 800 ms on human clips whatever the label,
64–96 ms on TTS clips.

**Cut-off rate.** The dataset says whether a clip ends a finished turn, not how long a speaker
would have paused. So the pauses come from the data: 1,508 test (1,922 validation) silent gaps of at
least 200 ms inside human-recorded clips, places where someone paused and went on (median 384 ms,
p95 864 ms). A policy that ends an unfinished turn at time t cuts the speaker off with probability
P(pause > t), averaged over the pool. Each policy is judged at its own timer, with model compute
treated as instant, so a slow model gets no credit for being slow.

**Policies.** Fixed timers at 300–1500 ms, quantised to the 32 ms VAD frame (700 ms fires at 704).
A model scores the turn once, at the VAD's end-of-speech event (224 ms of silence), and waits by
score: above `hi`, end now; between `lo` and `hi`, wait to a middle time; below `lo`, wait to a
fallback. For each fixed timer and each model, `hi`, `lo`, the middle time and the fallback are
picked on validation as the fastest setting whose validation cut-off rate is no higher than the
timer's, then run once on test.

**Latency.** Every policy starts ASR when the VAD reports end of speech; a model that reads the
transcript waits for it. *Decision* is the time to "turn over", *ready* the time to "turn over and
transcript in hand". The ASR, acoustic-feature and Smart Turn times are the ones measured for each
clip during feature extraction.

**Models.** turnline: scikit-learn `HistGradientBoostingClassifier` on 17 prosodic features (F0
slope over the last 0.5 and 1 s, final pitch against the clip's median, energy slope over the last
0.3 and 0.6 s, voicing in the last 0.5 s, syllable rate overall and in the last second, length of
the turn and of its earlier pauses) and 10 transcript features (final punctuation, trailing
continuer or filler word, word count, last word length, Whisper log-probability). Smart Turn v3.2 CPU ONNX, run on the same cut audio.

**Hardware.** Apple M1 (8 cores, 16 GB), macOS 27.2, Python 3.12, onnxruntime 1.32, faster-whisper
1.2.1 (base, int8, 2 threads). The machine was shared with other jobs: the 1-minute load average
while the test clips were transcribed had a median of 30 (p10 10.5, p95 141). The endpointing
benchmark itself runs in 38 s with a 0.2 GB peak resident set.

**A change made after the first run.** The first run started ASR only after a fixed timer fired,
but at the 224 ms check for the transcript model. That gave the transcript model a 430 ms "win"
that came from overlapping ASR with the wait, not from endpointing. Commit `c3a1a04` gives every
policy the same early ASR, in the benchmark and in the live session. The pre-registered comparison
and the selection rule are unchanged, except that ties on ready latency are now broken by decision
latency. The first-run numbers are not reported.

## Results

Every number below is generated from `results/*.json` by `scripts/make_tables.py`; the full
endpointing table (all nine fixed timers, with intervals) is in [results/RESULTS.md](results/RESULTS.md).

**Turn-end classification** (held-out test clips; AUC needs no threshold):

| model | all English AUC / acc@0.5 | human | synthetic |
|---|---|---|---|
| turnline GBM, prosody + transcript | 0.906 / 81.5% | 0.906 / 81.9% | 0.906 / 80.5% |
| turnline GBM, transcript only | 0.862 / 76.4% | 0.859 / 76.3% | 0.867 / 76.6% |
| turnline GBM, prosody only | 0.773 / 69.7% | 0.762 / 68.7% | 0.798 / 72.1% |
| Smart Turn v3.2 | 0.978 / 91.8% | 0.983 / 92.3% | 0.968 / 90.6% |
| clips | 1026 | 718 | 308 |

Hindi (377 test clips, all TTS, no transcripts): prosody-only GBM trained on English + Hindi AUC
0.792, Smart Turn 0.972. The most useful features (permutation importance on validation AUC) are
final punctuation in the transcript, voicing in the last 500 ms and a trailing continuer word.

**End to end, live.** 30 Indian-English utterances from EdAcc (1–12 s, real speech with real
pauses, seed 0, the same 30 for each endpointer), streamed in real time through the full session:
Silero VAD, the endpointer, faster-whisper base, recorded LLM replies at their recorded token timing,
Piper TTS. Milestones are ms after the last speech frame, over first turns that were answered
(an utterance cut off early has its first reply interrupted by the speaker going on).

| endpointer | cut off early | answered | turn over | + transcript | LLM first token | **first audio** p50 / p95 | load avg |
|---|---|---|---|---|---|---|---|
| fixed 700 ms | 6 / 30 | 24 | 705 / 706 | 1459 / 2257 | 1934 / 2755 | **2390 / 3209** | 3.8 |
| turnline GBM (prosody + transcript) | 1 / 30 | 29 | 1866 / 2272 | 1866 / 2272 | 2271 / 2739 | **2812 / 3214** | 5.6 |
| Smart Turn v3.2 | 8 / 30 | 22 | 417 / 1028 | 1763 / 2397 | 2214 / 2848 | **2698 / 3333** | 5.3 |

These are 30 episodes each, without intervals, and the machine was busier during the two model runs
(median load in the last column), so read them as a check on the offline result rather than as a
second measurement of it. They agree with it: Smart Turn says "done" soonest, but the transcript
arrives later than every decision, so first audio does not improve. The transcript model cuts off
the fewest speakers (1 of 30, against 6 for the timer) and is the slowest to answer.

**Barge-in** (25 seeded fixtures replayed in real time while the agent talks, fixed 700 ms,
median load 4.6): a second utterance interrupted the agent in 4 of 5 clean and 5 of 5 noisy
(5 dB SNR) episodes; non-speech bursts wrongly interrupted it in 2 of 5 white-noise, 0 of 5
pink-noise and 2 of 5 click episodes. Over the 11 interruptions, speech onset to VAD detection
took p50 64.6 / p95 69.4 ms (the VAD needs 3 frames), detection to cancelled LLM stream and
flushed playback p50 0.8 / p95 3.4 ms, onset to cancel p50 65.4 / p95 72.1 / max 77.7 ms. No
audio was sent after any interrupt.

**Indian-English ASR.** faster-whisper base (int8, CPU) on 199 EdAcc Indian-English test
utterances (3,320 words, CC-BY-SA 4.0; FLEURS has no Indian-English split): WER 20.9%, 95% CI
16.7–25.9% (utterance bootstrap), after lower-casing, removing punctuation and fillers and
spelling out digits. One utterance EdAcc marks as not to be scored is excluded.


## Limits

- **A third of the English audio is synthetic.** The Smart Turn v3.2 data mixes TTS and human
  recordings: 30.0% of the English test clips are TTS, and all Hindi clips are. The classification
  table splits human from synthetic clips. The pause pool uses human clips only.
- **Mid-turn pause lengths are borrowed, not observed per clip.** The data says whether a clip ends
  at a finished turn, not how long the speaker would have stayed silent. False-interruption rates use
  the pauses speakers actually made and resumed from inside human-recorded clips, and assume a clip's
  score is independent of how long its pause would have been. A speaker who trails off with "um" probably
  pauses longer than average; that correlation is not modelled.
- **A slow model gets no credit for being slow.** A wrong "done" counts as a cut-off even when the
  model was still waiting for its transcript when the speaker resumed (the live session would have
  dropped it). This makes the transcript model's offline cut-off rate an upper bound.
- **Latencies were measured on a shared, loaded M1.** Other jobs pushed the 1-minute load average
  above the core count during most runs (each result file records it). Load is not the main reason
  ASR is slow, though: a spot check of 15 test clips at a load of about 3.5 still took 1.1–1.8 s each
  with Whisper-base on 2 threads. Every arm of a comparison sees the same per-clip ASR time.
- **The offline latency model runs ASR and the endpointer side by side.** Smart Turn (p50 212 ms per
  call here) and Whisper would compete for the same cores on a 2-vCPU host; the live replays above
  include that contention, the offline table does not.
- **Whisper-base writes Hindi in Urdu script**, so Hindi has no transcript features: the Hindi result is
  acoustic-only and reports classification, not the latency trade-off.
- **The validation clips were in Smart Turn's training set.** Its policy thresholds are picked on
  clips it has seen, which may make its validation scores overconfident; its test clips are held out.
- **The end-to-end replays use recorded LLM replies.** The free-tier daily quota ran out after nine
  recordings, so every replayed turn is answered by the recorded reply closest to its transcript, at
  that reply's recorded token timing. The LLM stage is therefore real provider latency, but not for
  the question asked.
- **The waterfall leaves out the network.** Stage marks are server-side; the client adds the time
  from receiving the first audio to hearing it. Browser-to-server transit is not measured.
- **One decision per pause.** The endpointer scores once, at 224 ms of silence, and then only waits;
  it does not re-score as the pause grows, because the dataset's trailing silence is a recording
  artefact (human clips carry about 800 ms of it whatever the label, TTS clips about 70 ms) and
  cannot teach pause length.

## Related work

- **[Pipecat Smart Turn](https://github.com/pipecat-ai/smart-turn)** (BSD-2-Clause) is an audio-only
  end-of-turn model: a Whisper-tiny encoder with a linear head, about 8 M parameters, trained on the
  datasets this benchmark samples from. turnline runs its v3.2 CPU checkpoint as a baseline under
  the same policy search as its own model.
- **[LiveKit turn detector](https://docs.livekit.io/agents/build/turns/turn-detector/)** reads the
  transcript with a small language model and adjusts the silence timeout from the probability that
  the user is done. turnline's tiered policy is the same idea in miniature, with prosody in the mix
  and a hand-written text feature set instead of a language model.
- **[Silero VAD](https://github.com/snakers4/silero-vad)** (MIT) is the frame-level speech detector
  everything here sits on.
- Research on turn-taking prediction (for example voice activity projection and TurnGPT) predicts
  turn shifts continuously from audio or text; turnline makes one scored decision per pause, which is
  cheap enough for a 2-vCPU box.

## Development

```bash
pip install -e ".[dev,speech,data]"
pytest -q && ruff check .
turnline prepare && turnline features && turnline train-endpoint    # the endpointing benchmark
turnline bench wer && turnline bench barge-in --episodes 25
for p in fixed-700 learned smart-turn; do turnline bench replay --policy $p --episodes 30; done
python scripts/make_tables.py                                       # results/RESULTS.md
```

Deploying to a Hugging Face Space (Docker SDK, CPU basic): the `Dockerfile` builds the web client,
installs the server and bakes the models into the image. Copy `deploy/space-README.md` over the
Space's README for the front matter. Each IP may open 5 conversations per 10 minutes, at most 2 run
at once, and each is capped at 3 minutes and 20 turns.

MIT licence. Smart Turn v3.2 model BSD-2-Clause, its datasets CC-BY 4.0 (pipecat-ai); EdAcc CC-BY-SA 4.0. No audio is redistributed here.
