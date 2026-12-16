# turnline

**Live site:** https://wi-fi2.github.io/turnline/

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
was seen; two method fixes made after the first run are described under Method):

| endpointer | cut-off rate [95% CI] | Δ vs fixed 700 ms, pp | turn-over decision p50 / p95 (mean) | Δ decision p50 vs fixed [95% CI] |
|---|---|---|---|---|
| fixed 700 ms timer | 10.3% [8.7, 11.9] | | 704 / 704 ms | |
| Smart Turn v3.2 (audio, 8 M params) | 12.4% [10.3, 14.4] | +2.1 [−0.5, +4.5] | 436 / 735 ms (498) | **−268 ms [−275, −259]** |
| turnline GBM, prosody only | 10.6% [8.8, 12.2] | +0.2 [−1.6, +2.1] | 416 / 1024 ms (693) | −288 ms [−288, +320]¹ |
| turnline GBM, prosody + transcript | 7.7% [5.9, 9.6] | −2.6 [−4.6, −0.5] | 1901 / 3735 ms (2116) | +1197 ms [+1157, +1238] |

478 finished and 548 unfinished test turns; intervals are 1000 paired bootstrap resamples over
clips and pauses (see Limits). *Decision* is the time from the last speech frame to "the turn is
over", measured model compute included; it is not the time to a reply. Smart Turn's parameter
count is its model card's ("Params: 8M").

¹ The prosody-only policy ends 7% of finished turns at the first check (224 ms), 46% at 416 ms
and 47% at its 1024 ms fallback. With two modes of almost equal weight, the median sits on the
edge of the lower one and a resample can move it to the upper one, so its interval is lopsided:
−288 at one end, +320 at the other. Its mean decision time, 693 ms, describes it better.

- **Smart Turn decides sooner, at a cut-off rate within +4.5 pp of the timer's.** It declares the
  turn over 268 ms sooner at the median; its p95 is no better (+31 ms [−6, +80]). Its cut-off
  rate is 2.1 pp higher, with a 95% interval of −0.5 to +4.5 pp: the data cannot tell it apart
  from the timer's, and rule out more than 4.5 pp worse. That is non-inferiority within 4.5 pp,
  not equality.
- **turnline's own model loses.** Prosody alone separates finished from unfinished turns poorly
  (test AUC 0.773 against Smart Turn's 0.978), so to stay under the cut-off target it sends almost
  half the finished turns to a 1 s fallback. Adding the transcript lifts AUC to 0.906 and cuts
  people off less (7.7%, 2.6 pp under the timer), but the model has to wait for the transcript, and
  Whisper-base on this CPU takes 1.67 s (p50).
- **On this machine none of it reaches the user.** Every policy starts ASR at the 224 ms VAD check,
  and the transcript is ready later than any of them decides: end of speech to "turn over and
  transcript in hand" is 1901 / 3735 ms (p50 / p95) for all four, and the paired difference from
  the timer is exactly 0 ms, interval [0, 0], for every policy (across all nine targets the largest
  difference is +6 ms, the transcript model's p50 at 600 ms). Smart Turn's −268 ms is decision
  latency only. The endpointer only matters once ASR is faster than the timer (streaming or hosted
  ASR).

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

## Try it (no API key)

Needs Python 3.12 or newer: the shipped endpointer is a scikit-learn 1.10 model, pinned because a
pickled scikit-learn model only loads reliably in the version that wrote it (loading checks this).

```bash
pip install -e ".[speech]"
(cd web && npm ci && npm run build)   # builds the client into the Python package
turnline fetch-models                 # Silero VAD, Whisper base, Piper voice, Smart Turn: 222 MB measured
turnline serve --llm-mode demo        # open http://127.0.0.1:7860 and press Talk
```

Demo mode answers from replies recorded once from the LLM and replays them at their recorded token
timing; the page says so. The trace file keeps timings only; pass `--log-text` to log what was said. Set `GROQ_API_KEY` and drop `--llm-mode demo` for live replies (each new
reply is recorded under `recordings/llm/`). The test suite needs neither models nor a key:

```bash
pip install -e ".[dev]" && pytest -q        # Python: session, endpointing, barge-in, replay, protocol
cd web && npm ci && npm test && npm run build
```

## Method

**Data.** [Smart Turn v3.2](https://huggingface.co/pipecat-ai) train and test sets (licence
cc-by-4.0 on both dataset cards), pinned revisions, English and Hindi. Seed 0 picks 4 of the 83
train shards and 3 of the 10 test shards (6,495 clips). Clips from train shards go 80/20 to
train/validation by a hash of the clip id; test shards are only ever scored. Whisper transcripts
exist for 2,412 English clips: the pass ran in a fixed hash order across all splits and was stopped
for time (2,384 of the 2,412 are among the first 2,412 clips of that order), so the benchmark uses
1,099 train, 287 validation and 1,026 test clips. 30.0% of the English test clips are synthetic
(TTS); all Hindi clips are. Each clip is cut at the last VAD speech frame plus 200 ms, because the
trailing silence in the dataset is a recording artefact: a median of 800 ms on finished and 832 ms
on unfinished human clips, 64 ms on TTS clips (p25 0, p75 192). Where the recording stops sooner,
the 200 ms is zero-padded (see Limits). Shards, revisions, counts and licences are in
[results/data_provenance.json](results/data_provenance.json).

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
timer's, then run once on test. "Fastest" is ordered by ready latency (p50, then p95), then
decision latency (p50, p95), then the policy's own timer on finished turns (p50, p95, mean). On
this machine ASR is slower than every timer, so ready latency ties for every setting and the rule
is in effect a decision-latency rule. For the transcript model decision latency ties as well
(every verdict waits for ASR), so the last key decides: the most eager setting that stays within
the cut-off target, which brings its validation cut-off rate close to the timer's (8.98% against
9.26% for the 700 ms target).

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
1.2.1 (base, int8, 2 threads), scikit-learn 1.10.0. The machine was shared with other jobs. The
1-minute load average, sampled after each test clip, had a median of 7.75 (p10 5.3, p95 118.9)
during the Whisper pass that timed ASR, and 30 (p10 10.5, p95 141.3) during the pass that timed
the prosodic features and Smart Turn. The endpointing benchmark itself runs from those cached
features in 9.8 s with a 196 MiB peak resident set (both recorded in the result file).

**Changes made after the first run.** (1) The first run started ASR only after a fixed timer
fired, but at the 224 ms check for the transcript model. That gave the transcript model a
"win" that came from overlapping ASR with the wait, not from endpointing. Commit `90d21b8` gives
every policy the same early ASR, in the benchmark and in the live session, and ties on ready
latency began to be broken by decision latency. The first-run numbers are not reported. (2) A
review then found that the transcript model tied on decision latency too, so selection fell back
to grid order and picked the same setting (`hi` = `lo` = 0.985, 800 ms fallback) for every target:
a 6.2% cut-off rate against the 700 ms timer's 10.3%, not matched to it. Ties are now broken by the
policy's own timer as described above, and every policy was re-picked on validation from the same
cached features; the same rule also moved Smart Turn from 11.1% to 12.4% and the prosody-only
model from 9.7% to 10.6% at the 700 ms target (the earlier figures are in the result file as
committed in `c300cbc`). The models and the classification results did not
change. The shipped thresholds (`src/turnline/models/*.json`) are the re-picked ones.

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

Without the human test clips whose turn audio was zero-padded (117 of 718), the human-clip AUCs
move from 0.906 to 0.895 (prosody + transcript), 0.762 to 0.754 (prosody only) and 0.983 to 0.985
(Smart Turn); see Limits and the sensitivity table in [results/RESULTS.md](results/RESULTS.md).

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

The table above is over each endpointer's own answered first turns, so the three columns cover
different episodes. Paired by episode (generated in RESULTS.md from the same files):

| endpointer | all 30 episodes: first audio p50 / p95 | median paired Δ vs timer | 21 episodes all three answered first time: p50 / p95 | median paired Δ vs timer |
|---|---|---|---|---|
| fixed 700 ms | 2404 / 3281 | | 2376 / 2736 | |
| turnline GBM (prosody + transcript) | 2788 / 3212 | +318 | 2702 / 3176 | +316 |
| Smart Turn v3.2 | 2721 / 4715 | +399 | 2687 / 3336 | +345 |

"All 30" times each episode from the end of the utterance to the first audio of the reply to its
last turn: for an episode cut off early, that is the reply to the tail of the utterance. These
are 30 episodes each, without intervals, and the runs did not see the same machine load (median
1-minute load 3.8 for the timer, 5.6 and 5.3 for the two models), which may account for part of
the models' extra time; read them as a check on the offline result rather than as a second
measurement of it. They agree with it: Smart Turn says "done" soonest, but the transcript arrives
later than every decision, so first audio does not improve. The transcript model cuts off the
fewest speakers (1 of 30, against 6 for the timer) and is the slowest to answer.

The replays ran before the tie-break fix and the onset fix described above: the learned endpointer
used the earlier thresholds (`hi` = `lo` = 0.985, 800 ms fallback) and Smart Turn its earlier ones
(`hi` 0.9897, 1000 ms fallback), and the session gave every pre-roll frame before the
speech-start frame a VAD probability of 0, so a live turn's first speech region began two frames
late. They were not re-run.

**Barge-in** (25 seeded fixtures replayed in real time while the agent talks, fixed 700 ms,
median load 4.6): a second utterance interrupted the agent in 4 of 5 clean and 5 of 5 noisy
(5 dB SNR) episodes; non-speech bursts wrongly interrupted it in 2 of 5 white-noise, 0 of 5
pink-noise and 2 of 5 click episodes. The 9 interrupted speech episodes produced 11 interruptions
(an episode can interrupt more than one reply). Timed server-side over those 11: speech onset to
VAD detection p50 64.6 / p95 69.4 ms (the VAD needs 3 frames), detection to the LLM stream
cancelled and the interrupt message sent p50 0.8 / p95 3.4 ms, onset to that point p50 65.4 /
p95 72.1 / max 77.7 ms. These stop at the server: the browser's playback flush and any cancel on
the LLM provider's side carry no timestamps here. No audio was sent after any interrupt.

**Indian-English ASR.** faster-whisper base (int8, CPU) on 199 EdAcc Indian-English test
utterances (3,320 words; FLEURS has no Indian-English split): WER 20.9%, 95% CI 16.7–25.9%
(utterance bootstrap), after lower-casing, removing punctuation and fillers and spelling out
digits. One utterance EdAcc marks as not to be scored is excluded. The 199 utterances come from
3 speakers (110, 86 and 3 utterances), so this is mostly two people, and the interval, which
resamples utterances, is narrower than speaker-level variation would give. Only per-utterance
counts are committed, not EdAcc's text.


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
- **Unfinished human clips are zero-padded far more often.** When a recording stops less than
  200 ms after the last speech frame, the turn audio is padded with digital silence. That happens
  to 26.6% of unfinished but 5.4% of finished human test clips, and the trailing silence inside the
  200 ms window alone separates the labels with AUC 0.613 (0.542 over the whole recording). Leaving
  the padded clips out moves the human-clip AUCs only a little (0.906 → 0.895, 0.762 → 0.754,
  0.983 → 0.985), but the models could be reading the padding, and the padding does not occur live.
- **The intervals treat clips and pauses as independent.** The bootstrap resamples individual
  clips and individual pauses; several pauses come from one clip and several clips may come from
  one speaker, so the intervals are likely too narrow. The same holds for the EdAcc WER interval
  (3 speakers).
- **Latencies were measured on a shared, loaded M1.** Other jobs raised the 1-minute load average
  during most runs (each result file records it; the ASR pass ran at a median of 7.75). Every arm of
  a comparison sees the same per-clip ASR time, so load moves all arms together offline, but not in
  the live replays, which ran one after another.
- **The offline latency model runs ASR and the endpointer side by side.** Smart Turn (p50 212 ms per
  call here) and Whisper would compete for the same cores on a 2-vCPU host; the live replays above
  include that contention, the offline table does not.
- **Whisper-base writes Hindi in Urdu script**, so Hindi has no transcript features: the Hindi result is
  acoustic-only and reports classification, not the latency trade-off.
- **The validation clips were in Smart Turn's training set.** Its policy thresholds are picked on
  clips it has seen, which may make its validation scores overconfident; its test clips are held out.
- **The live results are for earlier settings and another voice.** The replays used the endpointer
  thresholds from before the tie-break fix, and they and the barge-in runs used the Piper lessac
  voice. The served demo and the Docker image use the LJ Speech voice instead, because lessac's
  training data is under a research-only licence that forbids redistribution.
- **The end-to-end replays use recorded LLM replies.** The free-tier daily quota ran out after nine
  recordings, so every replayed turn is answered by the recorded reply closest to its transcript, at
  that reply's recorded token timing. The LLM stage is therefore real provider latency, but not for
  the question asked.
- **The waterfall leaves out the network.** Stage marks are server-side; the client adds the time
  from receiving the first audio to hearing it. Browser-to-server transit is not measured.
- **One decision per pause.** The endpointer scores once, at 224 ms of silence, and then only waits;
  it does not re-score as the pause grows, because the dataset's trailing silence is a recording
  artefact (a median of 800 ms on finished and 832 ms on unfinished human clips, 64 ms on TTS
  clips) and cannot teach pause length.

## Related work

- **[Pipecat Smart Turn](https://github.com/pipecat-ai/smart-turn)** (BSD-2-Clause) is an audio-only
  end-of-turn model: a Whisper-tiny encoder with a linear head, 8 M parameters by its model card
  ("approximately 8M parameters" in its GitHub README), trained on the datasets this benchmark
  samples from. turnline runs its v3.2 CPU checkpoint as a baseline under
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
python scripts/provenance.py                                        # results/data_provenance.json
```

The project page in `site/` (Vite, no framework) is built only from committed files: `results/` and
the pre-fix `results/endpointing.json` at `c300cbc`, so it needs the full git history. The replayer's
stage spans come from `results/replay_spans.json`, which `scripts/export_site.py` writes from the local
`traces/` without the Whisper transcripts. `cd site && npm ci && npm run build`. It ships timings and
the recorded replies, no audio or EdAcc text.

Deploying to a Hugging Face Space (Docker SDK, CPU basic): the `Dockerfile` builds the web client,
installs the server and bakes the models into the image, with the LJ Speech Piper voice (public
domain data). Visitors' words are not logged. Behind the Space's proxy the per-IP limit reads the
last `X-Forwarded-For` hop, the one the proxy appended. Copy `deploy/space-README.md` over the
Space's README for the front matter. Each IP may open 5 conversations per 10 minutes, at most 2 run
at once, and each is capped at 3 minutes and 20 turns.

MIT licence. Smart Turn v3.2 model BSD-2-Clause, its datasets cc-by-4.0 (pipecat-ai); EdAcc's card
names "Public Domain, Creative Commons Attribution-ShareAlike International Public License
(CC-BY-SA)" without saying which covers what; Piper voices MIT, with the lessac voice's training
data under a research-only licence (details in results/data_provenance.json). No audio or EdAcc
text is redistributed here.
