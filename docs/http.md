# Run a local inference service

The [example](../examples/serve_local.py) uses one CPU model with two
versions. Run it from the repository root after installation.

```sh
python examples/serve_local.py
```

From another terminal, send the same input to two shops.

```sh
curl -s -H 'Content-Type: application/json' -d '{"version":"shop","input":7}' http://127.0.0.1:8765/infer
curl -s -H 'Content-Type: application/json' -d '{"version":"returns","input":7}' http://127.0.0.1:8765/infer
curl -s http://127.0.0.1:8765/stats
```

The first request returns `{"version":"shop","output":14.0}` and the
second returns `{"version":"returns","output":21.0}`. The original model
returns 7 for the same input. Select it with `"version":null`. Press Ctrl+C
in the server terminal to stop accepting requests and drain the worker.

| Endpoint | Behavior |
|---|---|
| `GET /health` | Confirms that the HTTP process responds. |
| `GET /versions` | Lists registered version names and the base selector. |
| `GET /stats` | Returns [queue counters and wait times](online.md). |
| `POST /infer` | Accepts a JSON object with `version`, `input` and an optional integer `priority` (default 0). Higher priorities dispatch first among unexpired jobs. |

For your own model, pass a prepared store, an inference function and a
validator to `mlcodec_http.LocalInferenceServer`. Validation runs in client
threads and must leave the model untouched. Return one JSON-compatible
result per input in order from `infer(model, inputs)`. The single worker
serializes inference and switching. The default host is fixed to
`127.0.0.1` and port 0 lets the OS assign an available port.

By default the server allows 32 concurrent client handlers, 64 queued jobs
and a 1 MiB body per request. The worker groups up to eight inputs with a
5 ms batching timer. A full queue returns 429, too many clients return
503, and a 30 s result timeout returns 504. Timeout cancels queued work
when possible. Active inference can still finish. Inference errors return
500 without sending Python tracebacks.

Use this example on a trusted local machine. It has no authentication,
encryption or tenant isolation. Keep it off public networks.
