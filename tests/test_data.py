import hashlib
import re
import socket
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from pyquivalent import data
from pyquivalent.data import DataSpec, load_csv, materialize
from pyquivalent.envs import InfraError
from pyquivalent.execute import _data_error
from pyquivalent.frame import fingerprint, value_fingerprint


def test_materialize_generator(tmp_path):
    spec = DataSpec(kind="generator", source="cross_section/v1", seed=3)
    m = materialize(spec, 200, cache=tmp_path, max_rows=1000)
    assert m.frame.nrows == 200
    assert m.info["fingerprint"] == fingerprint(m.frame)
    assert m.info["value_fingerprint"] == value_fingerprint(m.frame)
    assert m.info["kind"] == "generator" and m.info["id"] == "cross_section/v1"
    assert m.info["seed"] == 3
    assert m.info["nrows"] == 200 and m.info["ncols"] == len(m.frame.columns)
    assert m.certified is None  # only a dataset has certified values


def test_longley_certified(tmp_path):
    m = materialize(
        DataSpec(kind="dataset", source="nist/longley"), 5, cache=tmp_path, max_rows=100
    )
    assert m.frame.nrows == 16
    assert len(m.frame.columns) == 7
    cert = m.certified
    assert cert is not None
    terms = cert.column("term")
    assert terms.labels is not None
    names = [terms.labels[c] for c in terms.values]
    assert names == ["intercept"] + [f"x{i}" for i in range(1, 7)]
    assert cert.column("value").values[0] == -3482258.63459582
    assert cert.column("std_error").values[0] == 890420.383607373


def test_filip_loads(tmp_path):
    m = materialize(DataSpec(kind="dataset", source="nist/filip"), 1, cache=tmp_path, max_rows=100)
    assert m.frame.nrows == 82
    assert [c.name for c in m.frame.columns] == ["y", "x"]
    assert m.certified is not None and m.certified.nrows == 11


def test_unknown_dataset(tmp_path):
    with pytest.raises(ValueError, match="unknown dataset"):
        materialize(DataSpec(kind="dataset", source="nist/nope"), 1, cache=tmp_path, max_rows=10)


def test_csv_type_inference():
    f = load_csv("i,big,f,b,s\n1,3000000000,1.5,true,a\n2,4,2,false,b\n")
    assert f.column("i").type == "int32"
    assert f.column("big").type == "float64"
    assert f.column("f").type == "float64"
    assert f.column("b").type == "bool"
    assert f.column("b").values.tolist() == [1, 0]
    s = f.column("s")
    assert s.type == "string" and s.labels == ("a", "b")


def test_csv_missing_values():
    f = load_csv("a,b,c\n1,x,1.5\n,NA,NA\nNA,y,\n")
    a, b, c = f.column("a"), f.column("b"), f.column("c")
    assert a.type == "int32" and a.mask is not None and a.mask.tolist() == [False, True, True]
    assert b.mask is not None and b.mask.tolist() == [False, True, False]
    assert c.mask is not None and c.mask.tolist() == [False, True, True]
    assert np.isclose(c.values[0], 1.5)


def test_max_rows_enforced(tmp_path):
    spec = DataSpec(kind="generator", source="cross_section/v1")
    with pytest.raises(ValueError, match="max_rows"):
        materialize(spec, 500, cache=tmp_path, max_rows=100)
    csv = tmp_path / "d.csv"
    csv.write_text("a\n1\n2\n3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_rows"):
        materialize(DataSpec(kind="csv", source=str(csv)), 1, cache=tmp_path, max_rows=2)


@pytest.fixture
def loopback_allowed(monkeypatch):
    """The test servers listen on 127.0.0.1, which fetching otherwise refuses."""
    refused = data._refused
    monkeypatch.setattr(data, "_refused", lambda ip: not ip.is_loopback and refused(ip))


def test_url_cached(status_server, tmp_path, loopback_allowed):
    url, root = status_server + "/d.csv", tmp_path / "www"
    cache = tmp_path / "cache"
    spec = DataSpec(kind="csv", source=url)
    m1 = materialize(spec, 1, cache=cache, max_rows=10)
    assert m1.frame.nrows == 2
    assert m1.info["cache_hit"] is False and m1.info["id"] == url
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", m1.info["fetched_at"])
    body = (root / "d.csv").read_bytes()
    assert m1.info["file_sha256"] == "sha256:" + hashlib.sha256(body).hexdigest()
    (root / "d.csv").unlink()  # a second fetch would now 404
    m2 = materialize(spec, 1, cache=cache, max_rows=10)
    assert m2.info["fingerprint"] == m1.info["fingerprint"]
    assert m2.info["cache_hit"] is True and m2.info["fetched_at"] == m1.info["fetched_at"]
    assert len(list((cache / "data").iterdir())) == 1


def test_url_too_large(status_server, tmp_path, monkeypatch, loopback_allowed):
    monkeypatch.setattr(data, "MAX_DOWNLOAD_BYTES", 5)
    with pytest.raises(ValueError, match="too large"):
        _fetch(status_server + "/d.csv", tmp_path)


def test_csv_one_column_missing_row():
    f = load_csv("a\n1\n\n3\n")
    a = f.column("a")
    assert f.nrows == 3
    assert a.mask is not None and a.mask.tolist() == [False, True, False]


def test_csv_blank_line_multi_column_raises():
    with pytest.raises(ValueError, match="line 3"):
        load_csv("a,b\n1,2\n\n3,4\n")
    assert load_csv("a,b\n1,2\n\n\n").nrows == 1  # trailing blanks are dropped


# ---------------------------------------------------------------- fetching URLs


class _Status(SimpleHTTPRequestHandler):
    """Answers /500, /404, /slow, /redirect?to=URL, or serves the directory."""

    def do_GET(self):  # noqa: N802 - the http.server API
        if self.path == "/slow":
            time.sleep(1)
        if self.path.startswith("/redirect"):
            self.send_response(302)
            target = self.path.split("to=", 1)[1].replace("\r", "").replace("\n", "")
            self.send_header("Location", target)
            self.end_headers()
            return
        code = {"/500": 500, "/503": 503, "/404": 404, "/403": 403}.get(self.path)
        if code is None:
            return super().do_GET()
        self.send_error(code)

    def log_message(self, *args):
        pass


@pytest.fixture
def status_server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    (root / "d.csv").write_text("a,b\n1,2.5\n3,4.5\n", encoding="utf-8")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Status, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _fetch(url, tmp_path):
    return materialize(DataSpec(kind="csv", source=url), 1, cache=tmp_path, max_rows=10)


def test_url_server_errors_are_outages(status_server, tmp_path, loopback_allowed):
    for path in ("/500", "/503"):
        with pytest.raises(InfraError, match="5"):
            _fetch(status_server + path, tmp_path)


def test_url_client_errors_cannot_be_fetched(status_server, tmp_path, loopback_allowed):
    for path in ("/404", "/403"):
        with pytest.raises(OSError) as ei:
            _fetch(status_server + path, tmp_path)
        assert not isinstance(ei.value, InfraError)
        assert _data_error(ei.value)["kind"] == "could_not_fetch_source"


def test_url_timeout_is_an_outage(status_server, tmp_path, loopback_allowed, monkeypatch):
    monkeypatch.setattr(data, "FETCH_TIMEOUT_S", 0.1)
    with pytest.raises(InfraError, match="timed out"):
        _fetch(status_server + "/slow", tmp_path)


def test_url_dns_failure_is_an_outage(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")

    monkeypatch.setattr(data.socket, "getaddrinfo", fail)
    with pytest.raises(InfraError, match="resolve"):
        _fetch("https://data.example.org/d.csv", tmp_path)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:9/d.csv",
        "http://localhost:9/d.csv",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/d.csv",
        "http://192.168.1.1/d.csv",
        "http://[::1]:9/d.csv",
        "http://[::ffff:127.0.0.1]:9/d.csv",
        "http://224.0.0.1/d.csv",
        "http://0.0.0.0/d.csv",
    ],
)
def test_url_to_a_private_address_is_refused(url, tmp_path):
    with pytest.raises(ValueError, match="non-public address") as ei:
        _fetch(url, tmp_path)
    assert _data_error(ei.value)["kind"] == "data_invalid"


def test_url_redirect_to_a_private_address_is_refused(status_server, tmp_path, loopback_allowed):
    target = "http://169.254.169.254/latest/meta-data/"
    with pytest.raises(ValueError, match="non-public address"):
        _fetch(f"{status_server}/redirect?to={target}", tmp_path)
    # a redirect to an allowed address still works
    ok = _fetch(f"{status_server}/redirect?to={status_server}/d.csv", tmp_path)
    assert ok.frame.nrows == 2


def test_url_with_credentials_is_refused_without_showing_them(tmp_path):
    with pytest.raises(ValueError, match="credentials") as ei:
        _fetch("http://user:secret@data.example.org/d.csv", tmp_path)
    assert "secret" not in str(ei.value) and "***@" in str(ei.value)


# ---------------------------------------------------------------- local CSV files


def test_csv_info_keeps_only_the_basename(tmp_path):
    csv = tmp_path / "deep" / "d.csv"
    csv.parent.mkdir()
    csv.write_bytes(b"a,b\n1,x\n2,y\n")
    m = materialize(DataSpec(kind="csv", source=str(csv)), 999, cache=tmp_path, max_rows=10)
    assert m.frame.nrows == 2 and m.certified is None and m.info["kind"] == "csv"
    assert m.info["id"] == "d.csv"
    assert m.info["file_sha256"] == "sha256:" + hashlib.sha256(csv.read_bytes()).hexdigest()
    assert str(tmp_path) not in str(m.info) and tmp_path.as_posix() not in str(m.info)
