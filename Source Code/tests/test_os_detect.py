"""Tests for host detection: /etc/os-release parsing and family mapping."""

from __future__ import annotations

from pathlib import Path

import pytest

from major_browser_agent.os_detect import detect

UBUNTU = """PRETTY_NAME="Ubuntu 24.04.1 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
ID=ubuntu
ID_LIKE=debian
"""


def _profile(tmp_path: Path, contents: str):
    path = tmp_path / "os-release"
    path.write_text(contents, encoding="utf-8")
    return detect(path)


def test_ubuntu_maps_to_apt_get(tmp_path):
    profile = _profile(tmp_path, UBUNTU)
    assert profile.flavour == "ubuntu"
    assert profile.family == "ubuntu"
    assert profile.package_manager.startswith("apt-get")
    assert profile.install_hint == "apt-get install <pkg>"


def test_derivative_inherits_the_parents_package_manager(tmp_path):
    # Kubuntu/Mint declare ID_LIKE=debian but are their own ID. That is the
    # whole reason ID_LIKE exists and the reason we need no per-distro table.
    kubuntu = 'PRETTY_NAME="Kubuntu 24.04"\nID=kubuntu\nID_LIKE=ubuntu debian\n'
    profile = _profile(tmp_path, kubuntu)
    assert profile.flavour == "kubuntu"
    assert profile.family == "ubuntu"
    assert profile.package_manager.startswith("apt-get")


def test_fedora_maps_to_dnf(tmp_path):
    profile = _profile(tmp_path, 'NAME="Fedora Linux"\nID=fedora\nVERSION_ID=41\n')
    assert profile.family == "fedora"
    assert profile.package_manager == "dnf"
    assert profile.install_hint == "dnf install <pkg>"


@pytest.mark.parametrize(
    ("os_release", "manager"),
    [
        ("ID=arch\n", "pacman"),
        ("ID=alpine\n", "apk"),
        ('ID=opensuse-tumbleweed\nID_LIKE="suse opensuse"\n', "zypper"),
        ("ID=gentoo\n", "emerge"),
        ("ID=void\n", "xbps-install"),
    ],
)
def test_other_flavours_map_to_their_own_manager(tmp_path, os_release, manager):
    assert _profile(tmp_path, os_release).package_manager == manager


def test_id_like_wins_when_id_is_unmapped(tmp_path):
    # An unknown distro built on Debian still installs with apt-get.
    profile = _profile(tmp_path, "ID=nebulalinux\nID_LIKE=debian\n")
    assert profile.family == "debian"
    assert profile.package_manager.startswith("apt-get")


def test_quotes_comments_and_blank_lines_are_tolerated(tmp_path):
    raw = (
        "# a comment\n"
        "\n"
        'PRETTY_NAME="Weird Distro"\n'
        "ID=weird\n"
        "  VERSION_ID = 1.0  \n"
        "not_a_pair\n"
    )
    profile = _profile(tmp_path, raw)
    assert profile.flavour == "weird"
    assert profile.version_id == "1.0"


def test_missing_file_degrades_to_unknown_rather_than_raising(tmp_path):
    profile = detect(tmp_path / "does-not-exist")
    assert profile.flavour == "unknown"
    assert profile.package_manager == ""
    # PID 1 is probed independently of os-release, so on a real Linux host this
    # is the actual init (systemd here); the contract is "never a crash".
    assert isinstance(profile.init_system, str)


def test_unmapped_families_are_reported_not_hidden(tmp_path):
    profile = _profile(tmp_path, 'ID=plan9ish\nID_LIKE="somethingunknown"\n')
    assert profile.package_manager == ""
    assert "plan9ish" in profile.unmapped_families
    assert "verify commands yourself" in profile.as_text()


def test_as_text_always_states_the_package_manager(tmp_path):
    profile = _profile(tmp_path, "ID=fedora\n")
    text = profile.as_text()
    assert "Package manager: dnf" in text
    assert "install with: dnf install <pkg>" in text
    assert "Init system:" in text  # present even when empty


def test_as_text_admits_an_unknown_package_manager(tmp_path):
    profile = _profile(tmp_path, "ID=mysteryos\n")
    assert "unknown" in profile.as_text()


def test_empty_os_release_does_not_crash(tmp_path):
    profile = _profile(tmp_path, "")
    assert profile.flavour == "unknown"
