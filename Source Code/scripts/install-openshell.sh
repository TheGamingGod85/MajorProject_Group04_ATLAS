#!/usr/bin/env bash
# Bootstrap the OpenShell gateway that ATLAS's Linux terminal agent talks to.
#
#   scripts/install-openshell.sh            # check only, changes nothing
#   scripts/install-openshell.sh --install  # install/repair, then verify
#
# The Python `openshell` package is an SDK: it reaches a gateway, it never
# installs one. This script is the host side it needs. Idempotent: a healthy
# install exits 0 without touching anything, and the downloaded installer is
# never piped straight into a shell.
set -euo pipefail

INSTALL_URL="https://raw.githubusercontent.com/NVIDIA/OpenShell/main/install.sh"
MODE=check
ASSUME_YES=0

usage() {
  cat <<'EOF'
Usage: scripts/install-openshell.sh [--check] [--install [--yes]]

  --check     Report CLI, gateway and container-runtime status (default).
  --install   Download the official installer and set up the gateway.
  --yes       Skip the confirmation prompt for --install.
  -h, --help  Show this help.

Environment:
  OPENSHELL_VERSION  Gateway release to install. Default: the version of the
                     `openshell` SDK already in .venv, so client and gateway
                     match.
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --install) MODE=install ;;
    --yes|-y) ASSUME_YES=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [ "$(uname -s)" != "Linux" ]; then
  printf 'OpenShell sandboxing needs Linux; this host is %s.\n' "$(uname -s)"
  printf 'ATLAS keeps the terminal agent disabled here (the browser agent works).\n'
  exit 2
fi

# Prefer the version the project already resolved, so the Python client and the
# gateway speak the same release. Explicit OPENSHELL_VERSION always wins.
resolve_version() {
  if [ -n "${OPENSHELL_VERSION:-}" ]; then
    printf '%s' "$OPENSHELL_VERSION"
    return 0
  fi
  local py=""
  for candidate in .venv/bin/python python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      py="$candidate"
      break
    fi
  done
  [ -n "$py" ] || return 0
  "$py" -c 'import importlib.metadata as m; print(m.version("openshell"))' 2>/dev/null || true
}

# The gateway is only a control plane: without a runtime the first sandbox
# fails, so refuse to look successful.
runtime=""
if command -v docker >/dev/null 2>&1 && timeout 10 docker info >/dev/null 2>&1; then
  runtime=docker
elif command -v podman >/dev/null 2>&1 && timeout 10 podman info >/dev/null 2>&1; then
  runtime=podman
elif [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
  runtime=kvm
fi

cli=0
gateway=0
if command -v openshell >/dev/null 2>&1; then
  cli=1
  if timeout 10 openshell status >/dev/null 2>&1; then
    gateway=1
  fi
fi

printf 'OpenShell CLI   : %s\n' \
  "$([ "$cli" = 1 ] && printf 'found (%s)' "$(command -v openshell)" || printf 'missing')"
printf 'Gateway         : %s\n' "$([ "$gateway" = 1 ] && printf 'reachable' || printf 'unreachable')"
printf 'Sandbox runtime : %s\n' "${runtime:-none (need Docker 28+, Podman 5.x, or KVM)}"

if [ "$cli" = 1 ] && [ "$gateway" = 1 ] && [ -n "$runtime" ]; then
  printf 'OpenShell is ready; ATLAS can run the terminal agent.\n'
  exit 0
fi

if [ "$MODE" = "check" ]; then
  cat <<'EOF'

Next steps:
  uv run atlas-setup --install      # or: scripts/install-openshell.sh --install

Without a runtime:
  Docker Engine 28+ (sudo usermod -aG docker "$USER", then log out and in) or
  Podman 5.x with cgroups v2 and an active user socket, or KVM for the microVM
  driver.

Without a gateway:
  The official installer adds the CLI and starts the systemd user service
  (https://127.0.0.1:17670). Check it with:
    systemctl --user status openshell-gateway
    journalctl --user -u openshell-gateway -n 50

Skipping OpenShell disables the terminal agent only. The browser agent does
not need it, and "Allow local shell fallback" runs commands on the host as you
with no sandbox.
EOF
  exit 1
fi

if [ -z "$runtime" ]; then
  printf '\nNo sandbox runtime found; install Docker 28+/Podman 5.x (or enable KVM) first.\n' >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  printf 'curl is required to download the installer.\n' >&2
  exit 1
fi

version="$(resolve_version)"
label="${version:-latest}"

if [ "$ASSUME_YES" = 0 ]; then
  if [ ! -t 0 ]; then
    printf 'Refusing to install without confirmation; re-run with --yes.\n' >&2
    exit 1
  fi
  printf '\nInstall OpenShell %s and start its user gateway? [y/N] ' "$label"
  read -r answer
  case "$answer" in
    y|Y|yes|YES) ;;
    *) printf 'Cancelled.\n'; exit 1 ;;
  esac
fi

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
printf 'Downloading %s\n' "$INSTALL_URL"
curl -fsSL -o "$tmp" "$INSTALL_URL"
printf 'Running the OpenShell installer (it may ask for sudo)...\n'
if [ -n "$version" ]; then
  OPENSHELL_VERSION="$version" sh "$tmp"
else
  sh "$tmp"
fi

# The installer starts the gateway, but a re-run after a crash may need this.
if systemctl --user cat openshell-gateway.service >/dev/null 2>&1; then
  systemctl --user enable --now openshell-gateway.service 2>/dev/null || true
fi

if timeout 15 openshell status >/dev/null 2>&1; then
  printf 'OpenShell is ready; ATLAS can run the terminal agent.\n'
  printf 'Tip: sudo loginctl enable-linger "$USER" keeps the gateway alive after logout.\n'
  exit 0
fi

cat >&2 <<'EOF'
Installed, but the gateway is not answering yet. Check:
  systemctl --user status openshell-gateway
  journalctl --user -u openshell-gateway -n 50
Then re-run: scripts/install-openshell.sh --check
EOF
exit 1
