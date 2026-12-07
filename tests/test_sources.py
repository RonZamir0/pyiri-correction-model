"""The download layer: curl config escaping, which must survive Windows
paths, and clear errors when curl is missing or too old."""
import subprocess

import pytest

from iricoeff import sources


def test_curl_config_values_are_escaped():
    # curl reads backslash as an escape inside double quotes: unescaped, this
    # path loses its separators and "\t" turns into a tab
    path = r"C:\Users\me\AppData\Local\Temp\tmpab\070.dat"
    assert sources._quote(path) == path.replace("\\", "\\\\")
    assert sources._quote('a"b') == 'a\\"b'
    assert sources._quote("https://example.org/x/070.dat") == "https://example.org/x/070.dat"


def test_old_curl_is_refused_before_any_download(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_curl_version", (7, 55))
    with pytest.raises(RuntimeError, match="too old"):
        sources.get_many({"https://example.org/a": str(tmp_path / "a")})


def test_missing_curl_is_reported(monkeypatch):
    def no_curl(*args, **kwargs):
        raise FileNotFoundError("curl")
    monkeypatch.setattr(sources, "_curl_version", None)
    monkeypatch.setattr(subprocess, "run", no_curl)
    with pytest.raises(RuntimeError, match="not found on the PATH"):
        sources.get("https://example.org/a")
