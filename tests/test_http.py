"""Exercise real loopback requests and verify answers cannot cross versions."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from threading import Thread, Event

import pytest
import torch

from mlcodec_http import LocalInferenceServer
from mlcodec_versions import VersionStore


@contextmanager
def serving(**kwargs):
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16).eval()
    model.weight.data.fill_(1)
    store = VersionStore(model)
    for name, value in [("a", 2), ("b", 3)]:
        store.add(name, {"weight": torch.full_like(model.weight, value)})
    store.add_pair("a", "b")

    def validate(x):
        if type(x) is not int:
            raise ValueError()
        return x

    def infer(m, xs):
        if -1 in xs:
            raise RuntimeError("private details")
        return [m.weight.item() * x for x in xs]

    try:
        server = LocalInferenceServer(store, kwargs.pop("infer", infer), validate=validate, **kwargs)
    except PermissionError:
        pytest.skip("loopback sockets unavailable")
    assert server.server_address[0] == "127.0.0.1"
    with server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join(timeout=2)
    assert server.worker.stats()["closed"]


def request(port, body=None, path="/infer", content_type="application/json"):
    c = HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        if body is None:
            c.request("GET", path)
        else:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            c.request("POST", path, raw, {"Content-Type": content_type})
        r = c.getresponse()
        return r.status, json.loads(r.read())
    finally:
        c.close()


def test_http_versions_and_parallel_requests():
    with serving() as port:
        assert request(port, path="/health") == (200, {"ok": True})
        assert request(port, path="/versions")[1]["versions"] == ["a", "b"]
        names = ["a", "b", None] * 8
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda item: request(port, {"version": item[1], "input": item[0]}),
                                    enumerate(names)))
        for i, (name, result) in enumerate(zip(names, results)):
            assert result == (200, {"version": name, "output": i * {"a": 2, "b": 3, None: 1}[name]})
        assert request(port, path="/stats")[1]["completed"] == len(names)


def test_bad_requests_and_recovery():
    with serving(max_body_bytes=128) as port:
        for data in [b"bad", {}, {"version": "x", "input": 1}, {"version": "a", "input": "bad"},
                     {"version": "b", "input": 1, "priority": False}, {"version": True, "input": 2}]:
            assert request(port, data)[0] == 400
        assert request(port, b"x"*129)[0] == 413
        assert request(port, b"x", content_type="text/plain")[0] == 415
        assert request(port, path="/bad")[0] == 404
        assert request(port, {"version": "a", "input": -1}) == (500, {"error": "inference failed"})
        assert request(port, {"version": "b", "input": 7})[1]["output"] == 21


def test_timeout():
    finish = Event()
    def slow(model, xs):
        finish.wait(2)
        return xs
    with serving(infer=slow, max_wait_ms=0, result_timeout=0.05) as port:
        try:
            assert request(port, {"version": "a", "input": 3})[0] == 504
        finally:
            finish.set()


def test_callback_timeout_is_distinct_from_http_wait_timeout():
    def fail(model, xs):
        from concurrent.futures import TimeoutError
        raise TimeoutError("private error")
    with serving(infer=fail) as port:
        assert request(port, {"version": "a", "input": 1}) == (500, {"error": "inference failed"})


def test_connection_limit_returns_json():
    active, release = Event(), Event()
    def hold(model, xs):
        active.set()
        release.wait(3)
        return xs
    with serving(infer=hold, max_wait_ms=0, max_clients=1) as port:
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(request, port, {"version": "b", "input": 2})
            try:
                assert active.wait(2)
                assert request(port, path="/health") == (503, {"error": "too many clients"})
            finally:
                release.set()
            assert first.result()[0] == 200
