<div align="center">

# Voiceprint Gate

**Real-time speaker-verified PipeWire microphone firewall: DeepFilterNet3 strips background noise, while a lock-free C LADSPA plugin + Silero VAD + 3D-Speaker CAM++ daemon ensures your mic opens *only* for your voice.**

[![Build & Syntax Check](https://github.com/small2cats/voiceprint-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/small2cats/voiceprint-gate/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Stack](https://img.shields.io/badge/C%20%2F%20LADSPA%20%2B%20ONNX-PipeWire-00599C.svg)](ladspa/vp_gate_ladspa.c)
[![Release](https://img.shields.io/github/v/release/small2cats/voiceprint-gate?label=Download%20Release&color=2EA44F)](https://github.com/small2cats/voiceprint-gate/releases/latest)

[**Download Prebuilt Binary & Tarball**](https://github.com/small2cats/voiceprint-gate/releases/latest) · [**Architecture**](docs/ARCHITECTURE.md) · [**Build & Tuning Guide**](docs/BUILDING.md)

</div>

---

## Why This Exists

AI noise suppressors like DeepFilterNet3 and RNNoise are brilliant at erasing fans, traffic, and mechanical keyboards — **but they treat someone else talking in your room as valid speech**, letting coworkers, family members, or TV dialogue straight through your call microphone.

**Voiceprint Gate** solves that by inserting a zero-allocation **C LADSPA lookahead gate** right behind DeepFilterNet3 inside PipeWire, paired with an out-of-process **Silero VAD + 3D-Speaker CAM++ speaker verification daemon** and **F0 pitch guard**:

- Non-enrolled speakers stay suppressed by **-80 dB**.
- Your own words arrive intact because the LADSPA plugin buffers audio in a **240 ms circular lookahead delay line** while CAM++ evaluates the speech window.
- If the daemon is stopped, disabled, or no voiceprint is enrolled yet, the plugin fails open safely to **zero-latency passthrough**.

---

## Architecture & DSP Pipeline

```mermaid
flowchart LR
    MIC["Physical Mic<br/>(48 kHz Mono)"] --> HPF["PipeWire Biquad HPF<br/>(90 Hz)"]
    HPF --> DF["DeepFilterNet3 LADSPA<br/>(Noise Suppression)"]
    DF --> VPG["vp_gate_ladspa.so (C11)<br/>240 ms Lookahead Delay + Lock-Free Shm"]

    VPG -- "POSIX /dev/shm Ring<br/>(131,072 f32 samples)" --> DAEMON["voiceprint_daemon.py<br/>48k→16k Polyphase Resample"]
    DAEMON --> VAD["Silero VAD<br/>(ONNX)"]
    VAD -- "Voiced Frames" --> SV["3D-Speaker CAM++<br/>Kaldi 80-dim Fbank + Cosine Sim"]
    VAD -- "Voiced Frames" --> F0["Normalized Autocorrelation<br/>F0 Pitch Guard"]
    SV --> DECIDE["Hysteresis + Hold Gate"]
    F0 --> DECIDE
    DECIDE -- "Atomic gate_open + Heartbeat" --> VPG

    VPG --> LSP["LSP Gate → Compressor → Limiter"]
    LSP --> VIRT["source.deepfilter<br/>(Virtual Call Mic)"]
```

---

## Components

| Component | Path | Purpose |
| :--- | :--- | :--- |
| **Real-Time LADSPA Plugin** | [`ladspa/vp_gate_ladspa.c`](ladspa/vp_gate_ladspa.c) | Lock-free C plugin sharing a `/dev/shm/voiceprint_gate_v1` ring buffer (`VP_RING_SIZE=131072`) with 240 ms lookahead, click-free 12 ms fade-in / 35 ms fade-out, and 1.5 s daemon heartbeat watchdog. |
| **Speaker Verification Daemon** | [`daemon/voiceprint_daemon.py`](daemon/voiceprint_daemon.py) | Streams 32 ms chunks from shared memory, resamples 48 kHz → 16 kHz, gates through Silero VAD + Kaldi Fbank + CAM++ embeddings + F0 pitch guard, and hot-reloads `config.json`. |
| **Calibration & Enrollment CLI** | [`bin/mic-tune`](bin/mic-tune) | Interactive 20-second `mic-enroll` voiceprint capture, 8-second room-noise `calibrate`, live 10 Hz `monitor`, and Bluetooth HFP/A2DP profile switcher. |
| **KDE / GTK Tray Applet** | [`bin/mic-switcher-indicator`](bin/mic-switcher-indicator) | System tray indicator toggling Internal Mic vs. Bluetooth Headset (`16 kHz mSBC` vs. high-quality `A2DP`), Voiceprint on/off, and strictness presets (`0.42` / `0.48` / `0.54`). |

---

## Under the Hood: Real-Time Audio Safety

- **Zero Allocations or Mutexes on the Audio Thread:** `vp_run()` never touches locks, sockets, Python, or disk I/O. It writes samples directly into the shared ring buffer, updates an `_Atomic uint64_t` write cursor (`memory_order_release`), reads `gate_open`, and applies sample-accurate gain ramping.
- **240 ms Lookahead Conceals Neural Inference Latency:** Because `vp_gate` delays its audio output by 240 ms (`VP_DELAY_SIZE`), CAM++ gets ~192 ms (6 × 32 ms frames) of speech context to decide whether it is your voice *before* your first syllable leaves the delay buffer.
- **Dual-Metric Similarity + Pitch Guard:** Combines centroid cosine similarity with top-3 exemplar similarity, plus a normalized autocorrelation F0 guard that rejects false positives from higher-pitched voices.

---

## Quick Start

```bash
git clone https://github.com/small2cats/voiceprint-gate.git
cd voiceprint-gate
./scripts/install.sh            # builds LADSPA .so, installs services, fetches Silero + CAM++ ONNX
systemctl --user restart pipewire wireplumber
mic-enroll                      # 20-second guided enrollment of your voice
mic-tune monitor                # live 10 Hz readout of VAD, cosine similarity, F0 & gate state
```

*(Note: Pre-enrolled biometric files `voiceprint.npz` and large `.onnx` weights are not committed to Git; `scripts/download-models.sh` fetches the upstream ONNX models cleanly during setup.)*

---

## License

Released under the **GNU General Public License v3.0** — see [`LICENSE`](LICENSE).
