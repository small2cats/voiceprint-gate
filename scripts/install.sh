#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "[*] Compiling LADSPA plugin..."
make -C "${ROOT_DIR}" install

echo "[*] Installing daemon, CLI tools, icons, and systemd user services..."
mkdir -p "${HOME}/.local/share/voiceprint-gate" \
         "${HOME}/.local/bin" \
         "${HOME}/.local/share/icons/mic-switcher" \
         "${HOME}/.config/pipewire/pipewire.conf.d" \
         "${HOME}/.config/systemd/user"

install -m 644 "${ROOT_DIR}/daemon/vp_core.py" "${HOME}/.local/share/voiceprint-gate/vp_core.py"
install -m 644 "${ROOT_DIR}/daemon/voiceprint_daemon.py" "${HOME}/.local/share/voiceprint-gate/voiceprint_daemon.py"
install -m 755 "${ROOT_DIR}/bin/mic-tune" "${HOME}/.local/bin/mic-tune"
install -m 755 "${ROOT_DIR}/bin/mic-enroll" "${HOME}/.local/bin/mic-enroll"
install -m 755 "${ROOT_DIR}/bin/mic-switcher-indicator" "${HOME}/.local/bin/mic-switcher-indicator"
install -m 644 "${ROOT_DIR}/assets/icons/"*.svg "${HOME}/.local/share/icons/mic-switcher/"

sed "s|__HOME__|${HOME}|g" "${ROOT_DIR}/config/70-deepfilter-voiceprint.conf.example" \
  > "${HOME}/.config/pipewire/pipewire.conf.d/70-deepfilter.conf"

install -m 644 "${ROOT_DIR}/systemd/voiceprint-gate.service" "${HOME}/.config/systemd/user/voiceprint-gate.service"
install -m 644 "${ROOT_DIR}/systemd/mic-switcher-indicator.service" "${HOME}/.config/systemd/user/mic-switcher-indicator.service"

if [ ! -f "${HOME}/.local/share/voiceprint-gate/models/silero_vad.onnx" ] || [ ! -f "${HOME}/.local/share/voiceprint-gate/models/campplus.onnx" ]; then
  "${ROOT_DIR}/scripts/download-models.sh"
fi

systemctl --user daemon-reload
systemctl --user enable --now voiceprint-gate.service
echo "[+] Installed! Restart PipeWire ('systemctl --user restart pipewire wireplumber') and run 'mic-enroll' to enroll your voice."
