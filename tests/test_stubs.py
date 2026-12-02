"""The stubs in typing/mlcodec/ must describe the installed package: every stubbed function, class and method exists,
with the same parameter names, kinds and defaults. Run after any API change.

    python -m pytest tests/test_stubs.py -q
"""
import ast, importlib, inspect, os
import pytest

mlcodec = pytest.importorskip("mlcodec")
STUBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "typing", "mlcodec")
MODULES = {"__init__": "mlcodec", "st": "mlcodec.st", "torch_ckpt": "mlcodec.torch_ckpt",
           "integrations": "mlcodec.integrations", "hooks": "mlcodec.hooks"}


def stub_defs():
    for stem, modname in MODULES.items():
        tree = ast.parse(open(os.path.join(STUBS, stem + ".pyi"), encoding="utf-8").read())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                yield modname, node.name, None, node
            elif isinstance(node, ast.ClassDef):
                yield modname, node.name, None, None
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        yield modname, node.name, sub.name, sub


def stub_params(fn):
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + [ast.literal_eval(d) for d in a.defaults]
    out = [(p.arg, d) for p, d in zip(pos, defaults)]
    if a.vararg: out.append(("*" + a.vararg.arg, None))
    out += [(p.arg, ast.literal_eval(d) if d is not None else None) for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg: out.append(("**" + a.kwarg.arg, None))
    return out


def real_params(obj):
    out = []
    for p in inspect.signature(obj).parameters.values():
        name = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "") + p.name
        out.append((name, None if p.default is p.empty else p.default))
    return out


@pytest.mark.parametrize("modname,name,method,fn", list(stub_defs()),
                         ids=lambda v: v if isinstance(v, str) else "")
def test_stub_matches_package(modname, name, method, fn):
    obj = getattr(importlib.import_module(modname), name)
    if method:
        obj = getattr(obj, method)
    if fn is not None:
        assert stub_params(fn) == real_params(obj)


def test_every_public_name_is_stubbed():
    tree = ast.parse(open(os.path.join(STUBS, "__init__.pyi"), encoding="utf-8").read())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)): names.add(node.name)
        elif isinstance(node, ast.alias): names.add(node.asname or node.name)
        elif isinstance(node, ast.AnnAssign): names.add(node.target.id)
    public = {n for n in dir(mlcodec) if not n.startswith("_") and not inspect.ismodule(getattr(mlcodec, n))}
    public -= {"ThreadPoolExecutor", "threading"}            # imported helpers, not API
    assert sorted(public - names) == []
