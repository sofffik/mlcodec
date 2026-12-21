"""Local JSON inference endpoint backed by a single online version worker.
Copyright (c) 2026 Sofia Budman. PolyForm Noncommercial 1.0.0.
Commercial use requires a separate written licence. See LICENSE.md.
"""
from concurrent.futures import TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from queue import Full
from threading import BoundedSemaphore

if __package__:
    from .mlcodec_online import OnlineBatcher
else:
    from mlcodec_online import OnlineBatcher

__all__ = ["LocalInferenceServer"]


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Avoid logging user data in URLs.

    def _send(self, status, data):
        self.close_connection = True
        try:
            raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        except (ValueError, TypeError, RecursionError):
            status, raw = 500, b'{"error":"invalid model output"}'
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except (ConnectionError, TimeoutError, OSError):
            pass

    def _error(self, code, message):
        self._send(code, {"error": message})

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True})
        if self.path == "/stats":
            return self._send(200, self.server.worker.stats())
        if self.path == "/versions":
            return self._send(200, {"versions": self.server.versions, "base": None})
        self._error(404, "unknown endpoint")

    def do_POST(self):
        if self.path != "/infer":
            return self._error(404, "unknown endpoint")
        if self.headers.get_content_type() != "application/json":
            return self._error(415, "send application/json")
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            return self._error(400, "expected one content length")
        if len(lengths[0]) > 12 or int(lengths[0]) > self.server.max_body_bytes:
            return self._error(413, "request too large")
        try:
            raw = self.rfile.read(int(lengths[0]))
            if len(raw) != int(lengths[0]):
                raise ValueError()
            data = json.loads(raw.decode("utf-8"), parse_float=_number, parse_constant=_number)
            if (not isinstance(data, dict) or not {"version", "input"} <= data.keys()
                    or data.keys() - {"version", "input", "priority"}
                    or type(data["version"]) not in (type(None), str, int, float)
                    or type(data.get("priority", 0)) is not int):
                raise ValueError()
            payload = self.server.validate(data["input"])
            future = self.server.worker.submit(data["version"], payload, priority=data.get("priority", 0))
        except Full:
            return self._error(429, "queue full")
        except (ValueError, TypeError, RecursionError, OverflowError):
            return self._error(400, "invalid request, input or version")
        except OSError:
            return self._error(408, "request read failed")
        except Exception:
            return self._error(503, "worker unavailable")
        try:
            output = future.result(timeout=self.server.result_timeout)
        except TimeoutError as exc:
            if future.done() and not future.cancelled() and future.exception() is exc:
                return self._error(500, "inference failed")
            future.cancel()
            return self._error(504, "inference timeout")
        except Exception:
            return self._error(500, "inference failed")
        self._send(200, {"version": data["version"], "output": output})


class LocalInferenceServer(ThreadingHTTPServer):
    """Loopback only. Run serve_forever() and call shutdown() from another thread."""
    daemon_threads = False
    request_queue_size = 32

    def __init__(self, store, infer, *, port=0, validate=lambda value: value,
                 max_wait_ms=5, max_batch_size=8, max_pending=64, max_clients=32,
                 max_body_bytes=1 << 20, result_timeout=30):
        if (not callable(validate) or any(type(k) is not int or k <= 0 for k in (max_clients, max_body_bytes))
                or type(result_timeout) not in (float, int) or not 0 < result_timeout <= 86400):
            raise ValueError("invalid validator, capacity or timeout")
        self.versions = list(store.versions)
        self.validate = validate
        self.max_body_bytes = max_body_bytes
        self.result_timeout = result_timeout
        self._slots = BoundedSemaphore(max_clients)
        self.worker = None
        super().__init__(("127.0.0.1", port), _Handler)
        try:
            self.worker = OnlineBatcher(store, infer, max_wait_ms=max_wait_ms,
                                        max_batch_size=max_batch_size, max_pending=max_pending)
        except BaseException:
            super().server_close()
            raise

    def process_request(self, request, client_address):
        request.settimeout(10)
        if not self._slots.acquire(blocking=False):
            try:
                body = b'{"error":"too many clients"}'
                head = ("HTTP/1.0 503 Busy\r\nConnection: close\r\nContent-Type: application/json\r\n"
                        f"Content-Length: {len(body)}\r\n\r\n")
                request.sendall(head.encode("ascii") + body)
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def server_close(self):
        if self.worker is not None:
            self.worker.close()
        super().server_close()
