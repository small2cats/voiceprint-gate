"""Core ONNX models, Kaldi Fbank, F0 pitch estimation, and POSIX shm IPC for Voiceprint Gate."""

import ctypes
import gc
import json
import mmap
import os
import time
import numpy as np
import onnxruntime as ort

SHM_PATH = "/dev/shm/voiceprint_gate_v1"
VP_MAGIC = 0x56504754
VP_VERSION = 1
VP_RING_SIZE = 131072
VP_RING_MASK = VP_RING_SIZE - 1

MODELS_DIR = os.path.expanduser("~/.local/share/voiceprint-gate/models")
VAD_MODEL_PATH = os.path.join(MODELS_DIR, "silero_vad.onnx")
SV_MODEL_PATH = os.path.join(MODELS_DIR, "campplus.onnx")

CONFIG_DIR = os.path.expanduser("~/.config/voiceprint-gate")
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.json")
VOICEPRINT_PATH = os.path.join(CONFIG_DIR, "voiceprint.npz")

DEFAULT_CONFIG = {
    "enabled": True,
    "open_threshold": 0.48,
    "close_threshold": 0.38,
    "vad_threshold": 0.45,
    "hold_ms": 650,
    "pitch_guard": True,
    "internal_source": "",
}


def detect_internal_source(cfg: dict | None = None) -> str:
    """Resolve the physical analog microphone source from config or PipeWire."""
    import subprocess

    configured = (cfg or {}).get("internal_source", "").strip()
    if configured:
        return configured

    try:
        res = subprocess.run(["pactl", "-f", "json", "list", "sources"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            sources = json.loads(res.stdout)
            for s in sources:
                name = s.get("name", "")
                if name.startswith("alsa_input.") and not name.endswith(".monitor"):
                    return name
            for s in sources:
                name = s.get("name", "")
                if name and not name.endswith(".monitor") and not name.startswith(("bluez_input.", "input.", "source.")):
                    return name
    except Exception:
        pass
    return "@DEFAULT_AUDIO_SOURCE@"


class VPShm(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("sample_rate", ctypes.c_uint32),
        ("ring_size", ctypes.c_uint32),
        ("write_pos", ctypes.c_uint64),
        ("daemon_heartbeat_ms", ctypes.c_uint64),
        ("gate_mode", ctypes.c_uint32),
        ("gate_open", ctypes.c_uint32),
        ("last_vad", ctypes.c_float),
        ("last_sim", ctypes.c_float),
        ("last_f0", ctypes.c_float),
        ("reserved", ctypes.c_uint32 * 5),
        ("ring", ctypes.c_float * VP_RING_SIZE),
    ]


def monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


def ensure_config() -> dict:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    if not os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
            f.write("\n")
        return dict(DEFAULT_CONFIG)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    merged = dict(DEFAULT_CONFIG)
    merged.update(data)
    return merged


def save_config(cfg: dict) -> None:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tmp = CONFIG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(tmp, CONFIG_PATH)


class ShmHandle:
    def __init__(self, fd: int, mm: mmap.mmap):
        self.fd = fd
        self.mm = mm
        self.shm = VPShm.from_buffer(mm)
        self.ring = np.frombuffer(mm, dtype=np.float32, count=VP_RING_SIZE, offset=VPShm.ring.offset)

    def close(self):
        self.ring = None
        self.shm = None
        gc.collect()
        if self.mm is not None:
            self.mm.close()
            self.mm = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def open_shm() -> ShmHandle | None:
    if not os.path.exists(SHM_PATH):
        return None
    fd = os.open(SHM_PATH, os.O_RDWR)
    try:
        size = os.fstat(fd).st_size
        if size < ctypes.sizeof(VPShm):
            os.close(fd)
            return None
        mm = mmap.mmap(fd, ctypes.sizeof(VPShm), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        handle = ShmHandle(fd, mm)
        if handle.shm.magic != VP_MAGIC or handle.shm.version != VP_VERSION:
            handle.close()
            return None
        return handle
    except Exception:
        os.close(fd)
        raise


def _mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 80, low_freq: float = 20.0, high_freq: float = 7600.0) -> np.ndarray:
    hz_to_mel = lambda f: 1127.0 * np.log(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (np.exp(m / 1127.0) - 1.0)
    mel_pts = np.linspace(hz_to_mel(low_freq), hz_to_mel(high_freq), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_fft // 2 + 1, n_mels), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_left) / max(f_center - f_left, 1e-9)
        down = (f_right - fft_freqs) / max(f_right - f_center, 1e-9)
        fb[:, m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_POVEY_WIN = (np.hanning(400) ** 0.85).astype(np.float32)
_MEL_FB = _mel_filterbank()


def compute_kaldi_fbank(audio_16k: np.ndarray) -> np.ndarray:
    """Compute Kaldi-compatible 80-dim log-mel filterbank features with utterance CMVN."""
    if len(audio_16k) < 400:
        return np.zeros((0, 80), dtype=np.float32)
    x = audio_16k.astype(np.float32, copy=False) * 32768.0
    frame_len, hop, n_fft = 400, 160, 512
    n_frames = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x[idx].copy()
    frames -= frames.mean(axis=1, keepdims=True)
    # Pre-emphasis 0.97 per frame (Kaldi style)
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - 0.97 * prev
    frames *= _POVEY_WIN[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.maximum(power @ _MEL_FB, 1e-10)
    feats = np.log(mel).astype(np.float32)
    feats -= feats.mean(axis=0, keepdims=True)
    return feats


def estimate_f0_hz(audio_16k: np.ndarray) -> float:
    """Estimate median voiced fundamental frequency (Hz) via normalized autocorrelation."""
    sr = 16000
    win = 480
    hop = 160
    if len(audio_16k) < win:
        return 0.0
    min_lag = int(sr / 550.0)  # 29
    max_lag = int(sr / 65.0)   # 246
    hann = np.hanning(win).astype(np.float32)
    f0s = []
    for start in range(0, len(audio_16k) - win + 1, hop):
        seg = audio_16k[start : start + win]
        if float(np.sqrt(np.mean(seg * seg))) < 0.005:
            continue
        seg = (seg - np.mean(seg)) * hann
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        if ac[0] <= 1e-9:
            continue
        sub = ac[min_lag : max_lag + 1] / ac[0]
        best_i = int(np.argmax(sub))
        if sub[best_i] >= 0.55:
            f0s.append(sr / float(min_lag + best_i))
    if len(f0s) < 2:
        return 0.0
    return float(np.median(f0s))


class SileroVAD:
    def __init__(self, model_path: str = VAD_MODEL_PATH):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.state_name = self.sess.get_inputs()[1].name
        self.sr_name = self.sess.get_inputs()[2].name
        self.sr_arr = np.array([16000], dtype=np.int64)
        self.reset()

    def reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)

    def __call__(self, chunk_512: np.ndarray) -> float:
        x = chunk_512.reshape(1, 512).astype(np.float32, copy=False)
        inp = np.concatenate([self._context, x], axis=1)
        out, self._state = self.sess.run(
            None, {self.input_name: inp, self.state_name: self._state, self.sr_name: self.sr_arr}
        )
        self._context = inp[:, -64:]
        return float(out.item())


class SpeakerVerifier:
    def __init__(self, model_path: str = SV_MODEL_PATH):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.embeddings = None
        self.centroid = None
        self.f0_p10 = 0.0
        self.f0_p50 = 0.0
        self.f0_p95 = 0.0

    def extract_embedding(self, audio_16k: np.ndarray) -> np.ndarray:
        feats = compute_kaldi_fbank(audio_16k)
        if feats.shape[0] < 10:
            raise ValueError("Audio too short for embedding extraction")
        inp = feats[None, :, :]
        emb = self.sess.run(None, {self.input_name: inp})[0].reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-9:
            emb /= norm
        return emb

    def load_voiceprint(self, path: str = VOICEPRINT_PATH) -> bool:
        if not os.path.exists(path):
            self.embeddings = None
            self.centroid = None
            return False
        data = np.load(path)
        self.embeddings = data["embeddings"].astype(np.float32)
        self.centroid = data["centroid"].astype(np.float32)
        self.f0_p10 = float(data["f0_p10"])
        self.f0_p50 = float(data["f0_p50"])
        self.f0_p95 = float(data["f0_p95"])
        return True

    def score(self, emb: np.ndarray) -> float:
        if self.embeddings is None or self.centroid is None:
            return 0.0
        c_sim = float(np.dot(self.centroid, emb))
        sims = self.embeddings @ emb
        k = min(3, len(sims))
        top_sim = float(np.mean(np.sort(sims)[-k:]))
        return 0.5 * c_sim + 0.5 * top_sim
