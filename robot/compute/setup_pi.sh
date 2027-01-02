#!/usr/bin/env bash
# Gets a Raspberry Pi 4 or 5 ready for sim/compute/speed_test.py and robot/vision/oak_cat.py. Made for a fresh 64-bit Raspberry Pi OS (Trixie, Python 3.13),
# with or without desktop. Takes 5 to 15 minutes, mostly downloads (about 300 MB). Safe to run again: it only adds what is missing.
#
#   curl -fsSLO https://raw.githubusercontent.com/tom-f-oconnell/home-robotics/main/robot/compute/setup_pi.sh
#   bash setup_pi.sh            # --yes: don't ask first. --check: change nothing, only say what works
#
# The code goes to ~/home-robotics and the Python packages to ~/hr. HR_CODE and HR_ENV change that.
set -u
CODE=${HR_CODE:-$HOME/home-robotics} ENV=${HR_ENV:-$HOME/hr}
URL=https://github.com/tom-f-oconnell/home-robotics
RULE=/etc/udev/rules.d/80-movidius.rules
RULE_TEXT='SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"'
PACKAGES=(git curl python3-venv libegl1 libgles2 libopengl0 libgl1 libgl1-mesa-dri libusb-1.0-0 usbutils)
bad=0
ok() { echo "  OK       $*"; }
no() { echo "  PROBLEM  $*"; bad=$((bad + 1)); }
note() { echo "  NOTE     $*"; }
stop() { echo; echo "Stopped: $*" >&2; exit 1; }

system() {
    echo "This computer"
    [ "$(uname -m)" = aarch64 ] && [ "$(getconf LONG_BIT)" = 64 ] && ok "64-bit system" || no "not a 64-bit ARM system ($(uname -m), $(getconf LONG_BIT)-bit). Flash the 64-bit Raspberry Pi OS"
    local v; v=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
    [ "$v" = 3.13 ] && ok "Python $v" || no "Python ${v:-missing}, but the packages are chosen for 3.13, which Raspberry Pi OS based on Debian Trixie has"
    local mb; mb=$(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
    [ "$mb" -ge 3500 ] && ok "$mb MB of memory" || note "only $mb MB of memory: parts of the speed test may be stopped for lack of it"
    mb=$(df -Pm "$HOME" | awk 'NR == 2 {print $4}')
    [ "$mb" -ge 2500 ] || [ -x "$ENV/bin/python" ] && ok "$mb MB free on the card" || no "only $mb MB free on the card, and this needs about 2500"
}

install() {
    [ "$(id -u)" -ne 0 ] || [ "${HR_ROOT:-}" = 1 ] || stop "run this as your normal user, without sudo. It asks for the password itself."
    [ "$bad" -eq 0 ] || [ "${HR_ANYWAY:-}" = 1 ] || stop "see PROBLEM above. To try all the same: HR_ANYWAY=1 bash $0"
    cat <<END

This will
  with sudo: install these system packages: ${PACKAGES[*]}
  with sudo: write $RULE, so that the OAK-D works without being root
  without:   copy or update the code in $CODE
  without:   install Python packages into $ENV, apart from the system's own
END
    if [ "$ASK" = 1 ]; then read -rp "Enter to go on, Ctrl+C to stop. " || stop "no answer. Use --yes to run it without asking."; fi

    local missing=() p
    for p in "${PACKAGES[@]}"; do dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "ok installed" || missing+=("$p"); done
    if [ ${#missing[@]} -gt 0 ]; then
        echo; echo "System packages: ${missing[*]}"
        sudo apt-get update && sudo apt-get install -y "${missing[@]}" || stop "the system packages could not be installed"
    fi
    if [ "$(cat $RULE 2>/dev/null)" != "$RULE_TEXT" ]; then
        sudo mkdir -p /etc/udev/rules.d; echo "$RULE_TEXT" | sudo tee $RULE >/dev/null || stop "could not write $RULE"
        sudo udevadm control --reload-rules && sudo udevadm trigger || echo "The USB rule counts after a restart."
        echo "If the OAK-D is plugged in, unplug it and plug it in again."
    fi
    echo; echo "Code"
    if [ -d "$CODE/.git" ]; then
        git -C "$CODE" pull --ff-only || echo "Could not update $CODE, so it stays as it is."
    else
        git clone --depth 1 "$URL" "$CODE" || stop "could not copy the code"
    fi
    echo; echo "Python packages"
    [ -x "$ENV/bin/pip" ] || python3 -m venv "$ENV" || stop "could not make $ENV"
    "$ENV/bin/pip" install --disable-pip-version-check --only-binary=:all: -r "$CODE/robot/compute/requirements-pi.txt" || stop "the Python packages could not be installed"
    echo
}

check() {
    local py=$ENV/bin/python m out before=$bad
    echo "Python packages"
    [ -x "$py" ] || { no "$ENV is missing. Run this without --check"; return; }
    [ -f "$CODE/sim/compute/speed_test.py" ] || { no "the code is not in $CODE. Run this without --check"; return; }
    for m in mujoco numpy scipy cv2 PIL ompl onnxruntime tokenizers huggingface_hub cloudpickle yaml depthai aiohttp cryptography segno zeroconf; do
        out=$("$py" -c "import $m" 2>&1) || no "$m: $(echo "$out" | tail -n 1)"
    done
    [ "$bad" -eq "$before" ] && ok "all there"
    echo "Speed test (a small part of it, 1 to 3 minutes)"
    out=$(cd "$CODE" && "$py" sim/compute/speed_test.py --part pictures 2>/dev/null | tail -n 1)
    case $out in
        *cat_error*) no "pictures of the scene can't be drawn: $out" ;;
        *cat_head_ms*) ok "draws and looks for a cat: $out" ;;
        *) no "the small part ended without a result. For the reason: cd $CODE && $py sim/compute/speed_test.py --part pictures" ;;
    esac
    echo "Camera"
    [ "$(cat $RULE 2>/dev/null)" = "$RULE_TEXT" ] && ok "USB rule for the OAK-D" || no "the USB rule for the OAK-D is missing"
    if out=$("$py" -c "import depthai as d; n = len(d.Device.getAllAvailableDevices()); raise SystemExit(0 if n else 3)" 2>&1); then
        ok "OAK-D found"
    else
        note "no OAK-D found. Only oak_cat.py needs it: plug it into a blue USB port and its own power supply"
    fi
    if command -v vcgencmd >/dev/null; then
        out=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)
        [ "$out" = 0x0 ] && ok "power and temperature" || note "since it started it was too hot or short of power ($out), which slows it down. Use a 5 V, 3 A supply and a heatsink"
    fi
    echo
    if [ "$bad" -eq 0 ]; then
        cat <<END
Ready. The tests, each ending in one line to send back:
  cd $CODE && $py sim/compute/speed_test.py
  cd $CODE && $py robot/vision/oak_cat.py        # with the OAK-D plugged in
The phone app's hub with a made-up robot, to try the network with a phone and a helper (homebot/app/README.md):
  cd $CODE && $py -m homebot.app --pretend --lan
END
    else
        echo "$bad problem(s), see above. Running this script again is safe."
    fi
}

ASK=1 ONLY=0
for a in "$@"; do
    case $a in
        --yes) ASK=0 ;;
        --check) ONLY=1 ;;
        *) stop "unknown option $a. There are --yes and --check" ;;
    esac
done
system
[ "$ONLY" = 1 ] || install
check
[ "$bad" -eq 0 ]
