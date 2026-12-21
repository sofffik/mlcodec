"""Run a toy CPU service at http://127.0.0.1:8765. Stop with Ctrl+C."""
import torch
from mlcodec_versions import VersionStore
from mlcodec_http import LocalInferenceServer


def validate(value):
    if type(value) not in (int, float) or not -1000 <= value <= 1000:
        raise ValueError("expected a number between -1000 and 1000")
    return value


def infer(model, inputs):
    x = torch.tensor(inputs, dtype=model.weight.dtype, device=model.weight.device)
    return model(x.reshape(-1, 1)).flatten().tolist()


def main():
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16).eval()
    model.weight.data.fill_(1)
    store = VersionStore(model)
    for name, multiplier in [("shop", 2), ("returns", 3)]:
        store.add(name, {"weight": torch.full_like(model.weight, multiplier)})
    store.add_pair("shop", "returns")
    with LocalInferenceServer(store, infer, validate=validate, port=8765) as httpd:
        print("Listening on http://127.0.0.1:8765", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
