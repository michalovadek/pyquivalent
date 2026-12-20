"""Test helper: drive a harness process directly over its JSON-lines protocol.

Commands go to the R harness as R literals (as the worker sends them), else as JSON.
Protocol lines on the child's stdout start with ``@@PYQ@@ `` and are queued as events;
every other stdout line and all of stderr are collected for assertions. Reader threads
keep both pipes drained, and ``read_event`` has a timeout, so a hung harness fails the
test instead of hanging the suite.
"""

from __future__ import annotations

import contextlib
import json
import queue
import subprocess
import threading
from typing import Any

from pyquivalent.frame import r_literal

PREFIX = "@@PYQ@@ "
_EOF = object()


class Proc:
    def __init__(self, popen: subprocess.Popen[str], r: bool = False) -> None:
        self.popen = popen
        self.r = r
        self.events: queue.Queue[Any] = queue.Queue()
        self.stdout_other: list[str] = []
        self.stderr_lines: list[str] = []
        self._threads = [
            threading.Thread(target=self._read_stdout, daemon=True),
            threading.Thread(target=self._read_stderr, daemon=True),
        ]
        for t in self._threads:
            t.start()

    def _read_stdout(self) -> None:
        assert self.popen.stdout is not None
        for line in self.popen.stdout:
            if line.startswith(PREFIX):
                try:
                    self.events.put(json.loads(line[len(PREFIX) :]))
                except ValueError as exc:
                    self.events.put(ValueError(f"bad protocol line {line!r}: {exc}"))
            else:
                self.stdout_other.append(line)
        self.events.put(_EOF)

    def _read_stderr(self) -> None:
        assert self.popen.stderr is not None
        for line in self.popen.stderr:
            self.stderr_lines.append(line)

    @property
    def stderr(self) -> str:
        return "".join(self.stderr_lines)

    def _tail(self) -> str:
        return "".join(self.stderr_lines[-20:])

    def send(self, obj: Any) -> None:
        assert self.popen.stdin is not None
        self.popen.stdin.write((r_literal(obj) if self.r else json.dumps(obj)) + "\n")
        self.popen.stdin.flush()

    def read_event(self, timeout: float = 60) -> dict:
        try:
            item = self.events.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(
                f"no protocol event within {timeout} s; stderr tail:\n{self._tail()}"
            ) from None
        if item is _EOF:
            self.events.put(_EOF)  # stay at EOF for later reads
            raise EOFError(
                f"harness closed stdout (exit {self.popen.poll()}); stderr tail:\n{self._tail()}"
            )
        if isinstance(item, Exception):
            raise item
        return item

    def wait(self, timeout: float = 60) -> int:
        code = self.popen.wait(timeout)
        for t in self._threads:
            t.join(10)
        return code

    def close(self) -> None:
        if self.popen.poll() is None:
            with contextlib.suppress(OSError, ValueError):
                self.send({"cmd": "exit"})
            try:
                self.popen.wait(10)
            except subprocess.TimeoutExpired:
                self.popen.kill()
                self.popen.wait(10)
        for t in self._threads:
            t.join(10)
        for stream in (self.popen.stdin, self.popen.stdout, self.popen.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


def start(cmd: list[str], env: dict | None = None) -> Proc:
    popen = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    return Proc(popen, r=any(str(c).endswith(".R") for c in cmd))
