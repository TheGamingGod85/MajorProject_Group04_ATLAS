# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Reads what the host actually is, so nobody has to be told.

Every Linux flavour publishes `/etc/os-release`, so that one file settles the
distribution family, the package manager and the init system without a single
per-distro table in our code. `ID_LIKE` is the important field: it is what makes
Kubuntu classify as `debian` and Mint as `debian`, so inherited derivatives do
not each need their own case.

The point is not that we know the flavour. It is that the *agent* does, before
it runs `apt install` on a Fedora box.
"""

from __future__ import annotations

import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path

OS_RELEASE = Path("/etc/os-release")

# Which package manager a family uses. Keyed by the normalised family, derived
# from ID and ID_LIKE, so a derivative inherits its parent's manager.
PACKAGE_MANAGER: dict[str, str] = {
    "debian": "apt-get",
    "ubuntu": "apt-get",
    "fedora": "dnf",
    "rhel": "dnf",
    "centos": "dnf",
    "arch": "pacman",
    "alpine": "apk",
    "suse": "zypper",
    "opensuse": "zypper",
    "gentoo": "emerge",
    "void": "xbps-install",
}

INSTALL_HINT: dict[str, str] = {
    "apt-get": "apt-get install <pkg>",
    "dnf": "dnf install <pkg>",
    "pacman": "pacman -S <pkg>",
    "apk": "apk add <pkg>",
    "zypper": "zypper install <pkg>",
    "emerge": "emerge <pkg>",
    "xbps-install": "xbps-install <pkg>",
}


@dataclass(frozen=True)
class SystemProfile:
    """What we know about the host, as far as /etc/os-release tells us."""

    flavour: str = "unknown"
    family: str = "unknown"
    version_id: str = ""
    pretty_name: str = ""
    package_manager: str = ""
    install_hint: str = ""
    init_system: str = ""
    kernel: str = ""
    architecture: str = ""
    #: Extra ID/ID_LIKE entries we did not have a mapping for. Surfaced so the
    #: agent knows to probe rather than assume.
    unmapped_families: tuple[str, ...] = field(default_factory=tuple)

    def as_text(self) -> str:
        """Plain-text brief for a prompt.

        Reports the facts and stops. Any decision about which commands are
        correct for this host belongs to the agent that reads it, not here.
        """
        lines = [
            f"Distribution: {self.pretty_name or self.flavour} ({self.flavour})",
            f"Family: {self.family}",
        ]
        if self.version_id:
            lines.append(f"Version: {self.version_id}")
        if self.package_manager:
            lines.append(
                f"Package manager: {self.package_manager} "
                f"(install with: {self.install_hint or self.package_manager})"
            )
        else:
            lines.append(
                "Package manager: unknown - detect it before installing anything"
            )
        lines.append(f"Init system: {self.init_system or 'unknown'}")
        lines.append(f"Kernel: {self.kernel}")
        lines.append(f"Architecture: {self.architecture}")
        if self.unmapped_families:
            lines.append(
                "Unrecognised families (verify commands yourself): "
                + ", ".join(self.unmapped_families)
            )
        return "\n".join(lines)


def _read_os_release(path: Path = OS_RELEASE) -> dict[str, str]:
    """Parse os-release. Unreadable or malformed -> empty, never raises."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def _init_system() -> str:
    """systemd if PID 1 is systemd, else whatever PID 1 is named."""
    try:
        raw = Path("/proc/1/comm").read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return raw or ""


def detect(path: Path = OS_RELEASE) -> SystemProfile:
    """Build a SystemProfile from the host's own files.

    Every field degrades to `unknown` rather than raising: a partial answer is
    useful to the agent, an exception is not.
    """
    data = _read_os_release(path)
    flavour = (data.get("ID") or "").lower()
    like = (data.get("ID_LIKE") or "").lower().split()

    # ID first, then ID_LIKE, so the distro's own name wins over its lineage.
    candidates = [flavour, *like] if flavour else list(like)
    family = ""
    unmapped: list[str] = []
    for name in candidates:
        if not name:
            continue
        if name in PACKAGE_MANAGER:
            family = name
            break
        unmapped.append(name)

    manager = PACKAGE_MANAGER.get(family, "")
    if manager == "apt-get":
        manager = shutil.which("apt-get") or "apt-get"

    return SystemProfile(
        flavour=flavour or "unknown",
        family=family or "unknown",
        version_id=data.get("VERSION_ID", ""),
        pretty_name=data.get("PRETTY_NAME", ""),
        package_manager=manager,
        install_hint=INSTALL_HINT.get(manager, ""),
        init_system=_init_system(),
        kernel=platform.release(),
        architecture=platform.machine(),
        unmapped_families=tuple(unmapped),
    )


def is_linux() -> bool:
    """True when we are on a Linux kernel, whatever the distribution."""
    return platform.system().lower() == "linux"
