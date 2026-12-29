"""Reading what a side wrote without following anything it planted."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from pyquivalent.raw import drop_links, launch_from, launch_json, read_side_text
from pyquivalent.worker import Launch

posix = pytest.mark.skipif(sys.platform == "win32", reason="symlinks and FIFOs: POSIX")


@posix
def test_drop_links_removes_links_and_keeps_files(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("RUNNER-SECRET", encoding="utf-8")
    side = tmp_path / "out"
    (side / "first").mkdir(parents=True)
    (side / "first" / "outputs.json").write_text("{}", encoding="utf-8")
    (side / "first" / "link.json").symlink_to(outside)
    (side / "dirlink").symlink_to(tmp_path)
    os.mkfifo(side / "first" / "fifo")
    assert drop_links(side) == 3
    assert (side / "first" / "outputs.json").read_text(encoding="utf-8") == "{}"
    assert sorted(p.name for p in side.rglob("*")) == ["first", "outputs.json"]
    assert outside.read_text(encoding="utf-8") == "RUNNER-SECRET"


def test_drop_links_on_a_missing_directory(tmp_path: Path) -> None:
    assert drop_links(tmp_path / "none") == 0


@posix
def test_read_side_text_refuses_a_link(tmp_path: Path) -> None:
    target = tmp_path / "secret.txt"
    target.write_text("RUNNER-SECRET", encoding="utf-8")
    link = tmp_path / "describe.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        read_side_text(link)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(OSError):
        read_side_text(fifo)


def test_read_side_text_reads_a_file(tmp_path: Path) -> None:
    path = tmp_path / "describe.json"
    path.write_text('{"x": "ü"}', encoding="utf-8")
    assert read_side_text(path) == '{"x": "ü"}'


def test_a_launch_is_stored_as_its_difference_from_the_environment() -> None:
    launch = Launch("python", Path(sys.executable), dict(os.environ, X_PYQ="1"))
    j = launch_json(launch)
    assert j["env_set"] == {"X_PYQ": "1"} and launch_from(j) == launch
