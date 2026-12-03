# Architecture & Internals — Voiceprint Gate

## 1. Shared-Memory Lock-Free IPC (`/dev/shm/voiceprint_gate_v1`)

Both `ladspa/vp_gate_ladspa.c` (running inside PipeWire's real-time audio graph) and `daemon/voiceprint_daemon.py` map a fixed `struct vp_shm_t` (`magic = 0x56504754`, `version = 1`):

- **Audio → Daemon:** `vp_run()` copies incoming 48 kHz mono floats into a power-of-two `131,072`-sample circular ring (`VP_RING_MASK`) and publishes `write_pos` via C11 `atomic_store_explicit(..., memory_order_release)`.
- **Daemon → Audio:** The Python daemon publishes `daemon_heartbeat_ms`, `gate_mode` (`1` = gating active, `0` = passthrough), `gate_open` (`1` / `0`), plus telemetry diagnostics (`last_vad`, `last_sim`, `last_f0`) read by `mic-tune monitor`.
- **Fail-Open Safety:** If `daemon_heartbeat_ms` falls behind monotonic time by `>= 1500 ms` (`VP_HEARTBEAT_TIMEOUT_MS`), or `gate_mode == 0`, `vp_run()` immediately switches to zero-delay passthrough so your mic never silently dies if the daemon restarts.

## 2. Verification & Hysteresis Pipeline

1. **Polyphase Resample:** `1,536` samples at 48 kHz (`32 ms`) → `512` samples at 16 kHz.
2. **Silero VAD (`silero_vad.onnx`):** Runs every 32 ms with persistent RNN context (`64` samples). Non-speech buffers rotate through a 3-frame (`96 ms`) pre-speech ring so plosives aren't clipped.
3. **Kaldi 80-dim Log-Mel Fbank + CAM++ (`campplus.onnx`):** Uses a `0.85`-power Povey window (`400` samples / `160` hop / `512` FFT), `0.97` pre-emphasis, `20..7600 Hz` triangular mel filters, and utterance-level CMVN over a sliding speech window (up to `1.0 s`). Verified initially at frame `6` (`192 ms`, fitting comfortably inside the `240 ms` LADSPA lookahead) and re-evaluated every `5` frames (`160 ms`).
4. **F0 Pitch Guard:** Normalized autocorrelation (`65..550 Hz`) guards against voices whose pitch exceeds `max(260 Hz, 1.45 * enrolled_f0_p95)` unless similarity clears `open_threshold + 0.10`.
