#!/usr/bin/env bash
# =============================================================================
# Raspberry Pi Project Setup Script
# Run from inside the cloned repo on a fresh Raspberry Pi OS install.
#
# Usage:
#   git clone <your-repo-url>
#   cd <repo-folder>
#   chmod +x setup.sh && ./setup.sh
#
# Notes:
#   - AnyDesk supports Pi 2/3/4/400 only (not Pi 5)
#   - AnyDesk requires a desktop environment (Xorg) for incoming connections
#   - For 1080p VLC on Pi 3B: always use --codec=mmal or --codec=v4l2 to enable
#     hardware decoding, otherwise the CPU will struggle
# =============================================================================

set -euo pipefail

# --- Config ------------------------------------------------------------------
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # wherever this script lives
VENV_DIR="$REPO_DIR/.venv"
USER="${SUDO_USER:-$(whoami)}"
HOME_DIR="/home/$USER"
# -----------------------------------------------------------------------------

echo "============================================="
echo " Raspberry Pi Project Setup"
echo " Repo: $REPO_DIR"
echo "============================================="

# --- 0. Sudo + AnyDesk password prompt ----------------------------------------
# Refresh sudo credentials up-front so later sudo calls don't re-prompt.
sudo -v

# If AnyDesk is not yet installed, ask for the unattended-access password now
# so the rest of the script can run unattended.
ANYDESK_PWD=""
if ! command -v anydesk &>/dev/null; then
    echo ""
    read -rsp "Enter password to set for AnyDesk unattended access: " ANYDESK_PWD
    echo ""
    if [ -z "$ANYDESK_PWD" ]; then
        echo "  ⚠️  No password provided — AnyDesk password will NOT be set automatically."
    fi
fi

# --- 1. System packages -------------------------------------------------------
echo ""
echo "[1/4] Installing system packages..."

sudo apt-get update -y
sudo apt-get install -y \
    python3 \
    python3-venv \
    python3-pip \
    tmux \
    unclutter \
    python3-picamera2 \
    python3-opencv \
    python3-numpy \
    python3-yaml
# The app's Python packages come from apt, not pip: picamera2 is only packaged for apt,
# and mixing it with pip's numpy/opencv breaks on numpy ABI mismatches.

echo "  ✓ System packages installed"

# --- 2. AnyDesk ---------------------------------------------------------------
echo ""
echo "[2/4] Installing AnyDesk..."

if command -v anydesk &>/dev/null; then
    echo "  AnyDesk already installed, skipping"
else
    sudo apt-get install -y wget gnupg
    sudo mkdir -p /etc/apt/keyrings
    wget -qO - https://keys.anydesk.com/repos/DEB-GPG-KEY | sudo gpg --dearmor -o /etc/apt/keyrings/anydesk.gpg
    echo "deb [signed-by=/etc/apt/keyrings/anydesk.gpg] http://deb.anydesk.com/ all main" | sudo tee /etc/apt/sources.list.d/anydesk-stable.list
    sudo apt-get update -y
    sudo apt-get install -y anydesk

    sudo systemctl enable anydesk
    sudo systemctl start anydesk

    echo "  ✓ AnyDesk installed and service enabled"

    # Set unattended access password if one was provided at the start
    if [ -n "$ANYDESK_PWD" ]; then
        echo "$ANYDESK_PWD" | sudo anydesk --set-password
        echo "  ✓ AnyDesk unattended access password set"
    else
        echo "  ⚠️  No password was provided — set one manually in AnyDesk settings"
    fi
fi

# --- 3. Python venv + dependencies --------------------------------------------
echo ""
echo "[3/4] Setting up Python virtual environment..."

# The venv must see the apt packages (picamera2, opencv, numpy, yaml): --system-site-packages.
# An older venv made without it can't import picamera2, so it is rebuilt.
if [ -d "$VENV_DIR" ] && ! grep -q "include-system-site-packages = true" "$VENV_DIR/pyvenv.cfg" 2>/dev/null; then
    echo "  Venv exists without system site packages, recreating it"
    rm -rf "$VENV_DIR"
fi
if [ -d "$VENV_DIR" ]; then
    echo "  Venv already exists, skipping creation"
else
    python3 -m venv --system-site-packages "$VENV_DIR"
fi
# No pip install here: requirements.txt is for the Windows dev machine (pip's opencv-python
# would shadow apt's python3-opencv and clash with picamera2's numpy).
"$VENV_DIR/bin/python" -c "import picamera2, cv2, numpy, yaml; print('  picamera2 OK, OpenCV', cv2.__version__)"

echo "  ✓ Venv ready at $VENV_DIR"

# --- 4. GUI auto-login + autostart app ----------------------------------------
echo ""
echo "[4/4] Configuring GUI auto-login and app autostart..."

# # Force X11 (Xorg) instead of Wayland. RPi OS Bookworm defaults to Wayland,
# # but AnyDesk requires X11 for incoming connections.
# sudo raspi-config nonint do_wayland W1
# echo "  ✓ Display server set to X11"

# Boot to desktop GUI with auto-login (B4 = desktop autologin)
# Required so the .desktop autostart entry below actually fires on boot.
sudo raspi-config nonint do_boot_behaviour B4

# remove screen blanking so the screen never goes off.
sudo raspi-config nonint do_blanking 1

# Suppress on-screen warnings/notifications (e.g. low-voltage / under-voltage).
# 1) Firmware: hide the warning overlay (config.txt is in /boot/firmware on Bookworm).
BOOT_CONFIG="/boot/firmware/config.txt"
[ -f "$BOOT_CONFIG" ] || BOOT_CONFIG="/boot/config.txt"
if ! grep -q '^avoid_warnings=' "$BOOT_CONFIG"; then
    echo "avoid_warnings=1" | sudo tee -a "$BOOT_CONFIG" > /dev/null
else
    sudo sed -i 's/^avoid_warnings=.*/avoid_warnings=1/' "$BOOT_CONFIG"
fi
# 2) Desktop: remove the panel plugin that pops up the under-voltage notification.
sudo apt-get remove -y lxplug-ospd 2>/dev/null || true
# 3) Popups: override the notification service so no daemon ever shows them.
#    (User-level D-Bus services take priority over the system one.)
DBUS_SVC_DIR="$HOME_DIR/.local/share/dbus-1/services"
mkdir -p "$DBUS_SVC_DIR"
cat > "$DBUS_SVC_DIR/org.freedesktop.Notifications.service" << EOF
[D-BUS Service]
Name=org.freedesktop.Notifications
Exec=/bin/false
EOF
pkill -f notification-daemon || true
echo "  ✓ On-screen warnings/notifications disabled"

# Create autostart directory if it doesn't exist
AUTOSTART_DIR="$HOME_DIR/.config/autostart"
mkdir -p "$AUTOSTART_DIR"

# Drop a .desktop entry to launch run.sh when the desktop session starts
AUTOSTART_FILE="$AUTOSTART_DIR/kiosk.desktop"
cat > "$AUTOSTART_FILE" << EOF
[Desktop Entry]
Type=Application
Name=Kiosk App
Exec=lxterminal -e bash -c '"$REPO_DIR/run.sh"; read'
X-GNOME-Autostart-enabled=tru
EOF

echo "  ✓ Autostart entry created at $AUTOSTART_FILE"

# Ensure run.sh is executable
if [ -f "$REPO_DIR/run.sh" ]; then
    chmod +x "$REPO_DIR/run.sh"
    echo "  ✓ run.sh is executable"
else
    echo "  ⚠️  No run.sh found — create one to define how your app starts"
fi

# --- Done ---------------------------------------------------------------------
ANYDESK_ID=$(anydesk --get-id 2>/dev/null || echo "(not available yet)")

echo ""
echo "============================================="
echo " Setup complete!"
echo ""
echo " AnyDesk ID: $ANYDESK_ID"
echo ""
echo " Next steps:"
echo "   1. Write down the AnyDesk ID above!"
echo "   2. Reboot to apply autologin + autostart: sudo reboot"
echo "   3. First time on this scanner: capture the Pi camera's templates (assets/pi/):"
echo "      .venv/bin/python main.py --capture-template   (keys 3, 1, 2; 3 also records the crop)"
echo "      .venv/bin/python main.py --align"
echo "============================================="
e