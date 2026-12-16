"""Pipecat Smart Turn v3.2 (BSD-2-Clause) as a comparison endpointer.

The model takes Whisper log-mel features of the last 8 s of audio. The feature extractor is
re-implemented here in numpy (it matches transformers' WhisperFeatureExtractor to float precision,
see tests) so the comparison does not pull in transformers.
"""

from __future__ import annotations

import numpy as np

SR = 16_000
N_FFT, HOP, N_MELS, SECONDS = 400, 160, 80, 8
URL = "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx"


def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    log_region = f >= 1000.0
    return np.where(log_region, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    return np.where(m >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (m - 15.0)), f)


def mel_filters(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Slaney-scale, Slaney-normalised triangular filters, shape (n_freqs, n_mels)."""
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2)
    hz = _mel_to_hz(mel_pts)
    diff = np.diff(hz)
    slopes = hz[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0, np.minimum(down, up))
    return fb * (2.0 / (hz[2 : n_mels + 2] - hz[:n_mels]))[None, :]


_FILTERS = mel_filters()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float64)  # periodic Hann


def last_seconds(audio: np.ndarray, seconds: int = SECONDS) -> np.ndarray:
    n = seconds * SR
    return audio[-n:] if len(audio) >= n else np.pad(audio, (n - len(audio), 0))


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Whisper features (80, frames) for an already padded/truncated, normalised waveform."""
    x = np.pad(audio.astype(np.float64), N_FFT // 2, mode="reflect")
    n_frames = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * _WINDOW, axis=1)) ** 2
    mel = spec @ _FILTERS
    logm = np.log10(np.maximum(mel, 1e-10)).T[:, :-1]
    logm = np.maximum(logm, logm.max() - 8.0)
    return ((logm + 4.0) / 4.0).astype(np.float32)


def features(audio: np.ndarray) -> np.ndarray:
    x = last_seconds(audio.astype(np.float32))
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    return log_mel(x)[None]


class SmartTurn:
    def __init__(self, path: str | None = None, threads: int = 1):
        import onnxruntime as ort

        from ..paths import fetch

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        model = path or str(fetch(URL, "smart-turn-v3.2-cpu.onnx"))
        self._sess = ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])

    def __call__(self, audio: np.ndarray) -> float:
        """Probability that the turn is complete, given audio up to now (16 kHz float)."""
        out = self._sess.run(None, {"input_features": features(audio)})
        return float(np.asarray(out[0]).reshape(-1)[0])
