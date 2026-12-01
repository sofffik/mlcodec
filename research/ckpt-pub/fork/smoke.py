"""Local smoke test of the two server scripts without downloads: the counting table on made-up Zipf token ids, and the
training script with a tiny stand-in model."""
import ast, os, sys, types, numpy as np, py_compile
here = os.path.dirname(os.path.abspath(__file__)); pay = os.path.join(here, "payload")
for f in ("vocab_coverage.py", "untouched_big.py"): py_compile.compile(os.path.join(pay, f), doraise=True)
src = open(os.path.join(pay, "vocab_coverage.py"), encoding="utf-8").read()
fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "table"][0]
ns = {"np": np}; exec(compile(ast.Module([fn], []), "table", "exec"), ns)
r = np.random.default_rng(0); ids = np.minimum(r.zipf(1.15, 6_000_000) - 1, 50303).astype(np.int32)
ns["table"]("made-up Zipf ids", 50304, ids)

# training script with a stand-in for transformers
import torch
os.chdir(here); np.save("train_ids_pythia.npy", np.minimum(r.zipf(1.15, 300_000) - 1, 4999).astype(np.int32))
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.embed_in = torch.nn.Embedding(5000, 32); s.mid = torch.nn.Linear(32, 32); s.embed_out = torch.nn.Linear(32, 5000, bias=False)
    def get_input_embeddings(s): return s.embed_in
    def get_output_embeddings(s): return s.embed_out
    def float(s): return s
    def forward(s, x, labels=None):
        o = s.embed_out(torch.tanh(s.mid(s.embed_in(x)))); R = types.SimpleNamespace()
        R.loss = torch.nn.functional.cross_entropy(o[:, :-1].reshape(-1, 5000), labels[:, 1:].reshape(-1)); return R
fake = types.ModuleType("transformers"); fake.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda name: M()); sys.modules["transformers"] = fake
sys.argv = ["untouched_big.py", "stand-in", "4", "32", "12", "1,10,30", "600"]
exec(compile(open(os.path.join(pay, "untouched_big.py"), encoding="utf-8").read(), "untouched_big.py", "exec"), {"__name__": "__main__"})
os.remove("train_ids_pythia.npy")
