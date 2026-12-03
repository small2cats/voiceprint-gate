# Building & Tuning Guide — Voiceprint Gate

## System Dependencies

- **Build:** `gcc`, `make`, `ladspa-sdk` (`ladspa.h`)
- **PipeWire Audio Graph:** `pipewire`, `wireplumber`, `deepfilternet-ladspa` (`libdeep_filter_ladspa.so`), `lsp-plugins` (LV2 gate/compressor/limiter)
- **Daemon & Tray CLI:** `python3`, `numpy`, `scipy`, `onnxruntime`, `python-gobject` (`GTK3` + `AppIndicator3`/`AyatanaAppIndicator3`), `pulseaudio-utils` (`pactl`)

## Manual Build

```bash
make          # builds libvp_gate_ladspa.so
make install  # installs into ~/.local/lib/ladspa/libvp_gate_ladspa.so
```

## Common CLI Commands

```bash
mic-tune status                    # Inspect active PipeWire graph, LADSPA shm telemetry & ALSA gain
mic-tune enroll                    # Enroll your voiceprint (20s capture)
mic-tune enroll --append           # Add another microphone / headset profile to your existing voiceprint
mic-tune voiceprint threshold 0.50 # Adjust cosine similarity gate (0.42 lenient .. 0.54 strict)
mic-tune monitor                   # Live 10 Hz VAD / Similarity / F0 / Gate telemetry
mic-tune calibrate                 # Measure room noise floor vs. voice RMS and set LSP gate thresholds
```
