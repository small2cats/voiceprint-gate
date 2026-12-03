#!/usr/bin/env python3
"""Real-time Voiceprint Gate daemon reading PipeWire shm ring and driving LADSPA gate."""

import os
import signal
import sys
import time
import numpy as np
from scipy.signal import resample_poly

from vp_core import (
    CONFIG_PATH,
    SHM_PATH,
    VOICEPRINT_PATH,
    VP_RING_MASK,
    SileroVAD,
    SpeakerVerifier,
    ensure_config,
    estimate_f0_hz,
    monotonic_ms,
    open_shm,
)

CHUNK_48K = 1536  # 32 ms @ 48 kHz -> 512 samples @ 16 kHz
MAX_SPEECH_16K = 16000  # 1.0 s sliding window for CAM++
PRE_BUF_FRAMES = 3  # 96 ms pre-speech context
VERIFY_MIN_FRAMES = 6  # 192 ms -> decides inside 240 ms lookahead
VERIFY_HOP_FRAMES = 5  # re-verify every 160 ms while speaking
BUFFER_RESET_SILENCE_MS = 1500

_running = True


def _stop_handler(_signum, _frame):
    global _running
    _running = False


def read_ring_48k(ring: np.ndarray, start_pos: int, count: int) -> np.ndarray:
    idx = start_pos & VP_RING_MASK
    if idx + count <= len(ring):
        return ring[idx : idx + count].copy()
    first = len(ring) - idx
    return np.concatenate((ring[idx:], ring[: count - first]))


def main():
    signal.signal(signal.SIGTERM, _stop_handler)
    signal.signal(signal.SIGINT, _stop_handler)

    vad = SileroVAD()
    verifier = SpeakerVerifier()
    cfg = ensure_config()
    enrolled = verifier.load_voiceprint()

    cfg_mtime = os.path.getmtime(CONFIG_PATH) if os.path.exists(CONFIG_PATH) else 0.0
    vp_mtime = os.path.getmtime(VOICEPRINT_PATH) if os.path.exists(VOICEPRINT_PATH) else 0.0
    last_reload_check = 0

    shm_handle = None
    read_pos = 0
    last_audio_ms = monotonic_ms()
    last_speech_ms = 0
    gate_open = False

    pre_frames = []
    speech_chunks = []
    speech_len = 0
    voiced_frames = 0

    print("[voiceprint-gate] Started. Enrolled:", enrolled, flush=True)

    while _running:
        now = monotonic_ms()

        # Periodically hot-reload config and voiceprint
        if now - last_reload_check >= 250:
            last_reload_check = now
            try:
                if os.path.exists(CONFIG_PATH):
                    mt = os.path.getmtime(CONFIG_PATH)
                    if mt != cfg_mtime:
                        cfg_mtime = mt
                        cfg = ensure_config()
                        print("[voiceprint-gate] Reloaded config:", cfg, flush=True)
                vp_exists = os.path.exists(VOICEPRINT_PATH)
                mt_vp = os.path.getmtime(VOICEPRINT_PATH) if vp_exists else 0.0
                if mt_vp != vp_mtime:
                    vp_mtime = mt_vp
                    enrolled = verifier.load_voiceprint()
                    print("[voiceprint-gate] Reloaded voiceprint. Enrolled:", enrolled, flush=True)
            except Exception as e:
                print(f"[voiceprint-gate] Config reload warning: {e}", file=sys.stderr, flush=True)

        # Ensure shared memory is mapped
        if shm_handle is None:
            shm_handle = open_shm()
            if shm_handle is None:
                time.sleep(0.25)
                continue
            read_pos = int(shm_handle.shm.write_pos)
            last_audio_ms = now
            print(f"[voiceprint-gate] Attached to {SHM_PATH} (sr={shm_handle.shm.sample_rate})", flush=True)

        shm, ring = shm_handle.shm, shm_handle.ring
        shm.daemon_heartbeat_ms = now

        if not enrolled or not cfg.get("enabled", True):
            shm.gate_mode = 0
            shm.gate_open = 1
            shm.last_vad = 0.0
            shm.last_sim = 0.0
            shm.last_f0 = 0.0
            gate_open = False
            speech_chunks.clear()
            speech_len = 0
            voiced_frames = 0
            read_pos = int(shm.write_pos)
            time.sleep(0.15)
            continue

        shm.gate_mode = 1
        wp = int(shm.write_pos)

        # Catch up if reader lagged behind ring size
        if wp - read_pos > len(ring) - CHUNK_48K:
            read_pos = wp - CHUNK_48K

        if wp - read_pos < CHUNK_48K:
            if now - last_audio_ms > 200:
                # PipeWire stream suspended/idle -> zero CPU wait
                if voiced_frames > 0 or gate_open:
                    vad.reset()
                    pre_frames.clear()
                    speech_chunks.clear()
                    speech_len = 0
                    voiced_frames = 0
                    gate_open = False
                    shm.gate_open = 0
                    shm.last_vad = 0.0
                time.sleep(0.05)
            else:
                time.sleep(0.008)
            continue

        last_audio_ms = now
        open_th = float(cfg.get("open_threshold", 0.48))
        close_th = float(cfg.get("close_threshold", 0.38))
        vad_th = float(cfg.get("vad_threshold", 0.45))
        hold_ms = int(cfg.get("hold_ms", 650))
        pitch_guard = bool(cfg.get("pitch_guard", True))

        while wp - read_pos >= CHUNK_48K and _running:
            chunk48 = read_ring_48k(ring, read_pos, CHUNK_48K)
            read_pos += CHUNK_48K
            chunk16 = resample_poly(chunk48, 1, 3).astype(np.float32, copy=False)
            if len(chunk16) != 512:
                continue

            vad_prob = vad(chunk16)
            shm.last_vad = vad_prob
            now = monotonic_ms()
            shm.daemon_heartbeat_ms = now

            if vad_prob >= vad_th:
                if voiced_frames == 0 and pre_frames:
                    for pf in pre_frames:
                        speech_chunks.append(pf)
                        speech_len += len(pf)
                    pre_frames.clear()

                speech_chunks.append(chunk16)
                speech_len += len(chunk16)
                while speech_len > MAX_SPEECH_16K and len(speech_chunks) > 1:
                    removed = speech_chunks.pop(0)
                    speech_len -= len(removed)

                voiced_frames += 1
                last_speech_ms = now

                should_verify = (
                    (voiced_frames == VERIFY_MIN_FRAMES)
                    or (voiced_frames > VERIFY_MIN_FRAMES and (voiced_frames - VERIFY_MIN_FRAMES) % VERIFY_HOP_FRAMES == 0)
                )
                if should_verify and speech_len >= 512 * 5:
                    win_audio = np.concatenate(speech_chunks)
                    try:
                        emb = verifier.extract_embedding(win_audio)
                        sim = verifier.score(emb)
                    except Exception:
                        sim = 0.0
                    f0 = estimate_f0_hz(win_audio[-8000:])
                    shm.last_sim = float(sim)
                    shm.last_f0 = float(f0)

                    pitch_rejected = (
                        pitch_guard
                        and verifier.f0_p95 > 0.0
                        and f0 > max(260.0, verifier.f0_p95 * 1.45)
                        and sim < (open_th + 0.10)
                    )

                    if pitch_rejected:
                        gate_open = False
                    elif not gate_open:
                        if sim >= open_th:
                            gate_open = True
                    else:
                        if sim < (close_th - 0.08):
                            gate_open = False
                        elif sim < close_th:
                            gate_open = False
                    shm.gate_open = 1 if gate_open else 0
            else:
                pre_frames.append(chunk16)
                if len(pre_frames) > PRE_BUF_FRAMES:
                    pre_frames.pop(0)

                if gate_open and (now - last_speech_ms) >= hold_ms:
                    gate_open = False
                    shm.gate_open = 0

                if (now - last_speech_ms) >= BUFFER_RESET_SILENCE_MS and speech_len > 0:
                    speech_chunks.clear()
                    speech_len = 0
                    voiced_frames = 0
                    vad.reset()

    if shm_handle is not None:
        shm_handle.shm.gate_mode = 0
        shm_handle.shm.gate_open = 1
        shm = None
        ring = None
        shm_handle.close()


if __name__ == "__main__":
    main()
