from pathlib import Path

from pyquivalent import config


def test_cache_dir_honours_env(monkeypatch, tmp_path):
    monkeypatch.setenv("PYQ_CACHE", str(tmp_path / "c"))
    assert config.cache_dir() == Path(tmp_path / "c")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYQ_CACHE", "relative")  # the sides run in other directories
    assert config.cache_dir() == tmp_path / "relative"


def _default_cache(monkeypatch, tmp_path, platform: str) -> Path:
    monkeypatch.delenv("PYQ_CACHE", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(config.sys, "platform", platform)
    monkeypatch.setattr(config.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    return config.cache_dir()


def test_cache_dir_windows_default(monkeypatch, tmp_path):
    # Not %LOCALAPPDATA%: managed Windows machines may refuse to start programs there.
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    got = _default_cache(monkeypatch, tmp_path, "win32")
    assert got == tmp_path / "home" / ".local" / "share" / "pyquivalent" / "cache"


def test_cache_dir_macos_and_linux_defaults(monkeypatch, tmp_path):
    home = tmp_path / "home"
    assert _default_cache(monkeypatch, tmp_path, "darwin") == (
        home / "Library" / "Caches" / "pyquivalent"
    )
    assert _default_cache(monkeypatch, tmp_path, "linux") == home / ".cache" / "pyquivalent"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(config.sys, "platform", "linux")
    assert config.cache_dir() == tmp_path / "xdg" / "pyquivalent"
