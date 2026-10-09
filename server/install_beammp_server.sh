#!/usr/bin/env bash
# Installs a private BeamMP server for the fly to train on (Debian 12/13, Ubuntu 22.04/24.04).
# Usage:  bash install_beammp_server.sh [AuthKey from https://keymaster.beammp.com]
set -euo pipefail

# AuthKey is optional for a private server: any non-empty placeholder works (empty is rejected)
AUTHKEY="${1:-private-no-key}"
# works as root (e.g. in a Proxmox container without sudo) or as a normal user with sudo
if [ "$(id -u)" -eq 0 ]; then SUDO=""; else SUDO="sudo"; fi
# run the server as a normal user when one exists (beammp), never as root if avoidable
RUN_USER="${RUN_USER:-$( [ "$(id -u)" -eq 0 ] && id -u beammp >/dev/null 2>&1 && echo beammp || id -un )}"
RUN_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
DIR="$RUN_HOME/beammp"

. /etc/os-release
case "$(uname -m)" in x86_64) ARCH=x86_64 ;; aarch64) ARCH=arm64 ;; *) echo "unsupported CPU $(uname -m)"; exit 1 ;; esac
case "$ID-$VERSION_ID" in
  debian-12) DISTRO=debian.12 ;;
  debian-13) DISTRO=debian.13 ;;
  ubuntu-22.04) DISTRO=ubuntu.22.04 ;;
  ubuntu-24.04) DISTRO=ubuntu.24.04 ;;
  *) echo "unsupported OS: $ID $VERSION_ID (need Debian 12/13 or Ubuntu 22.04/24.04)"; exit 1 ;;
esac

$SUDO apt-get update
$SUDO apt-get install -y curl liblua5.3-0

mkdir -p "$DIR"
cd "$DIR"
curl -fL -o BeamMP-Server \
  "https://github.com/BeamMP/BeamMP-Server/releases/latest/download/BeamMP-Server.$DISTRO.$ARCH"
chmod +x BeamMP-Server

cat > ServerConfig.toml <<EOF
[General]
Name = "Fly Brain Training"
Description = "A fruit fly brain (138,639 neurons) learning to drive"
Port = 30814
AuthKey = "$AUTHKEY"
Private = true
# the fly's car + its AI traffic (+ yours)
MaxCars = 12
MaxPlayers = 8
Map = "/levels/west_coast_usa/info.json"
Tags = "Freeroam"
ResourceFolder = "Resources"
LogChat = true
Debug = false

[Misc]
ImScaredOfUpdates = false
SendErrors = true
SendErrorsShowMessage = true
EOF

$SUDO chown -R "$RUN_USER:" "$DIR"

# run as a service: starts on boot, restarts if it crashes
$SUDO tee /etc/systemd/system/beammp.service >/dev/null <<EOF
[Unit]
Description=BeamMP server (fly brain training)
After=network-online.target
Wants=network-online.target

[Service]
User=$RUN_USER
WorkingDirectory=$DIR
ExecStart=$DIR/BeamMP-Server
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
$SUDO systemctl daemon-reload
$SUDO systemctl enable --now beammp

# open the game port if a firewall is active
if command -v ufw >/dev/null && $SUDO ufw status | grep -q active; then
  $SUDO ufw allow 30814/tcp
  $SUDO ufw allow 30814/udp
fi

sleep 3
$SUDO systemctl --no-pager status beammp | head -12
echo
echo "BeamMP server running on $(hostname -I | awk '{print $1}'):30814"
echo "Logs:    journalctl -u beammp -f"
echo "Config:  $DIR/ServerConfig.toml   (then: $SUDO systemctl restart beammp)"
