"""pytest tests/  (or: python tests/test_versions.py)
mlcodec.versions: many versions of one base held next to it and switched in place. Runs on the CPU (torch fallback);
where CUDA and Triton exist, the GPU kernel is checked against the same expectations and against the fallback."""
import os, sys, tempfile
from unittest import SkipTest
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
try:
    import torch
except ImportError:
    torch = None

def model(dtype, device, seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Embedding(3000, 64), torch.nn.Linear(64, 257), torch.nn.LayerNorm(257), torch.nn.Linear(257, 33, bias=False))
    m[2].float()                                                     # a float32 parameter, kept outside the flat buffer
    for i in (0, 1, 3): m[i].to(dtype)
    return m.to(device)

def bits(t): return t.detach().reshape(-1).contiguous().view(torch.int16).cpu().numpy().copy()

def fine_tune(m, kind, seed):
    """a version of m's weights: light (few values, 1-2 ordered steps), heavy (most values moved), mixed (some far)"""
    r = np.random.default_rng(seed); out = {}
    for name, p in m.named_parameters():
        if p.dtype not in (torch.bfloat16, torch.float16):
            out[name] = p.detach().cpu().clone() + (0.01 if kind == "heavy" else 0.0); continue
        u = bits(p).view(np.uint16).astype(np.int32)
        o = u ^ np.where(u >> 15, 0x7FFF, 0)
        share = {"light": 0.05, "heavy": 0.9, "mixed": 0.3, "same": 0.0}[kind]
        k = r.random(o.size) < share
        steps = r.choice(np.array([-1, 1, -2, 2, 9, -40, 300, -5000]), int(k.sum()), p=[.3, .3, .15, .15, .04, .03, .02, .01])
        o[k] = (o[k] + steps) & 0xFFFF
        v = (o ^ np.where(o >> 15, 0x7FFF, 0)).astype(np.uint16)
        out[name] = torch.from_numpy(v.view(np.int16).copy()).view(p.dtype).reshape(p.shape)
    return out

def same_as(m, sd):
    for name, p in m.named_parameters():
        if not np.array_equal(bits(p.to(sd[name].dtype)) if p.dtype != sd[name].dtype else bits(p), bits(sd[name])): return False
    return True

def devices():
    d = ["cpu"]
    if torch is not None and torch.cuda.is_available(): d.append("cuda")
    return d

def test_round_trip_every_kind():
    if torch is None: raise SkipTest("requires PyTorch")
    from mlcodec.versions import VersionStore
    for dev in devices():
        for dt in (torch.bfloat16, torch.float16):
            m = model(dt, dev); base = {k: p.detach().cpu().clone() for k, p in m.named_parameters()}
            st = VersionStore(m)
            vers = {kind: fine_tune(m, kind, i) for i, kind in enumerate(("light", "heavy", "mixed", "same"))}
            for kind, sd in vers.items(): st.add(kind, sd)
            for kind in ("mixed", "light", "same", "heavy", "light"):       # any order, through the base and directly
                st.use(kind, verify=True)
                assert same_as(m, vers[kind]), "%s %s %s: weights are not the version bit for bit" % (dev, dt, kind)
            st.use(None, verify=True)
            assert same_as(m, base), "%s %s: base not restored" % (dev, dt)
            sh = {k: st.info(k)["share_of_copy"] for k in vers}
            assert sh["same"] < 0.07 and sh["light"] < sh["mixed"] < sh["heavy"], sh

def test_save_load_and_wrong_base():
    if torch is None: raise SkipTest("requires PyTorch")
    from mlcodec.versions import VersionStore, VersionError
    m = model(torch.bfloat16, "cpu"); st = VersionStore(m)
    v = fine_tune(m, "mixed", 7); st.add("v", v)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.mlcv"); st.save(path)
        m2 = model(torch.bfloat16, "cpu"); st2 = VersionStore.load(m2, path)
        st2.use("v"); assert same_as(m2, v)
        m3 = model(torch.bfloat16, "cpu", seed=1)                       # a DIFFERENT base must be refused
        try:
            VersionStore.load(m3, path); assert False, "a different base was accepted"
        except VersionError: pass

def test_damaged_file_never_wrong():
    if torch is None: raise SkipTest("requires PyTorch")
    from mlcodec.versions import VersionStore, VersionError
    m = model(torch.bfloat16, "cpu"); st = VersionStore(m); v = fine_tune(m, "mixed", 3); st.add("v", v)
    rng = np.random.default_rng(5); rejected = harmless = wrong = 0
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.mlcv"); st.save(path); good = open(path, "rb").read()
        for t in range(120):
            b = bytearray(good)
            if t % 10 == 9: b = b[:int(rng.integers(0, len(b)))]
            else:
                for _ in range(int(rng.integers(1, 4))): i = int(rng.integers(0, len(b))); b[i] ^= 1 << int(rng.integers(0, 8))
            open(path, "wb").write(bytes(b))
            m2 = model(torch.bfloat16, "cpu")
            try:
                s2 = VersionStore.load(m2, path); s2.use("v")
            except (VersionError, ValueError, KeyError):
                rejected += 1; continue
            if same_as(m2, v): harmless += 1
            else: wrong += 1
    print("   damaged versions files: %d trials, %d rejected, %d harmless, %d WRONG" % (rejected + harmless + wrong, rejected, harmless, wrong))
    assert wrong == 0 and rejected > 0

def test_from_safetensors_file():
    if torch is None: raise SkipTest("requires PyTorch")
    try: from safetensors.torch import save_file
    except ImportError: raise SkipTest("requires safetensors")
    from mlcodec.versions import VersionStore
    m = model(torch.bfloat16, "cpu"); st = VersionStore(m); v = fine_tune(m, "light", 9)
    v32 = {k: t.float() for k, t in v.items()}                       # published in float32: cast to the base type
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "model.safetensors"); save_file({k: t.contiguous() for k, t in v32.items()}, p)
        st.add("ft", p); st.use("ft"); assert same_as(m, v)

BOUNDARY = np.array(sorted(set(range(-130, 131)) | {-32768, 32767, -255, 255, -1000, 1000, -128, 128}), np.int64)

def every_ladder(dev):
    """every ladder, forced, on differences that hit every stream's limits (+-1, +-2, +-7, +-8, +-127, +-128, 16-bit ends)"""
    from mlcodec.versions_lib import mlcodec_versions as V
    r = np.random.default_rng(11); n = 3 * V.BLK + 517                # several blocks plus a ragged tail
    base = r.integers(0, 65536, n).astype(np.uint16)
    d = np.zeros(n, np.int64); k = r.random(n) < 0.6; d[k] = r.choice(BOUNDARY, int(k.sum()))
    d[:BOUNDARY.size] = BOUNDARY                                        # every boundary value at least once
    o = V._ordn(base).astype(np.int64); want = (o + d) & 0xFFFF
    want_bits = (want ^ np.where(want >> 15, 0x7FFF, 0)).astype(np.uint16)
    d16 = ((want - o + 32768) % 65536 - 32768).astype(np.int16)      # the difference the store computes (mod 2^16)
    bad = []
    for ws in V.LADDERS:
        levels, cur = [], d16
        for w in ws:
            c, of, rest = V._pack_level(cur, w); levels.append((w, cur.size, c, of)); cur = rest
        rec = {"levels": levels, "top": cur}
        rec["dev"] = ([(w, nn, torch.from_numpy(c).to(dev), torch.from_numpy(of).to(dev)) for w, nn, c, of in levels], torch.from_numpy(cur).to(dev))
        flat = torch.from_numpy(base.view(np.int16).copy()).to(dev)
        V._switch(flat, None, rec)
        if not np.array_equal(flat.cpu().numpy().view(np.uint16), want_bits): bad.append(("in", ws)); continue
        V._switch(flat, rec, None)
        if not np.array_equal(flat.cpu().numpy().view(np.uint16), base): bad.append(("back", ws))
    return bad

def test_every_ladder_at_the_limits():
    if torch is None: raise SkipTest("requires PyTorch")
    for dev in devices():
        bad = every_ladder(dev)
        assert not bad, "%s: ladders that did not rebuild bit for bit: %s" % (dev, bad)

def test_structure_checks_catch_resigned_damage():
    """damage AFTER which the checksums are recomputed, so only the structure validation can catch it - it is what keeps
    the GPU kernel from reading out of range"""
    if torch is None: raise SkipTest("requires PyTorch")
    import hashlib, json, struct
    from mlcodec.versions import VersionStore, VersionError
    m = model(torch.bfloat16, "cpu"); st = VersionStore(m); st.add("v", fine_tune(m, "mixed", 3))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.mlcv"); st.save(path); good = open(path, "rb").read()
        hl = struct.unpack("<I", good[8:12])[0]; head = json.loads(good[12:12 + hl]); payload = bytearray(good[20 + hl:])
        lv = head["versions"][0]["levels"]; nc0, no0 = lv[0][2], lv[0][3]
        def resign(h, p):
            h = json.loads(json.dumps(h)); h["versions"][0]["digest"] = hashlib.blake2b(bytes(p), digest_size=16).hexdigest(); h["versions"][0]["bytes"] = len(p)
            hb = json.dumps(h, separators=(",", ":")).encode()
            return b"MLCVERS1" + struct.pack("<I", len(hb)) + hb + hashlib.blake2b(hb, digest_size=8).digest() + bytes(p)
        cases = []                                                          # (what, header, payload, load with verify)
        p = bytearray(payload); off = nc0 + 4 * (no0 - 1); p[off:off + 4] = struct.pack("<i", 10 ** 9); cases.append(("huge block offset", head, p, False))
        p = bytearray(payload); p[nc0 + 4:nc0 + 8] = struct.pack("<i", -5); cases.append(("negative block offset", head, p, False))
        h = json.loads(json.dumps(head)); h["versions"][0]["top"] += 1; cases.append(("top size off by one", h, payload + b"\x00\x00", False))
        h = json.loads(json.dumps(head)); h["versions"][0]["ladder"] = [8]; cases.append(("ladder changed", h, payload, False))
        h = json.loads(json.dumps(head)); h["versions"][0]["levels"][0][1] += 1; cases.append(("level size changed", h, payload, False))
        # changed CODES may keep every escape count (then the kernel stays in range); the version checksum must catch them
        for k in range(8):
            p = bytearray(payload); p[k * 97] ^= 1 << (k % 8); cases.append(("codes changed, byte %d" % (k * 97), head, p, True))
        missed = []
        for what, h, p, ver in cases:
            open(path, "wb").write(resign(h, p))
            try:
                VersionStore.load(model(torch.bfloat16, "cpu"), path, verify=ver); missed.append(what)
            except VersionError: pass
        assert not missed, "damage NOT caught: %s" % missed

def test_foreign_weights_never_cost_more_than_a_copy():
    """a 'version' that is not a fine-tune of the base (independent weights, like Qwen2.5-Math next to Qwen2.5) must be
    kept whole: <= a full copy (the ladder alone gave 106% on the real pair), exact, and through save / load"""
    if torch is None: raise SkipTest("requires PyTorch")
    from mlcodec.versions import VersionStore
    for dev in devices():
        m = model(torch.bfloat16, dev); st = VersionStore(m)
        other = model(torch.bfloat16, "cpu", seed=5); foreign = {k: p.detach().clone() for k, p in other.named_parameters()}
        info = st.add("foreign", foreign); st.add("light", fine_tune(m, "light", 2))
        assert info["ladder"] == "whole" and info["share_of_copy"] <= 1.0 + 1e-9, info
        st.use("foreign", verify=True); assert same_as(m, foreign)
        st.use("light", verify=True); st.use(None, verify=True)
        if dev == "cpu":
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "x.mlcv"); st.save(path)
                m2 = model(torch.bfloat16, "cpu"); s2 = VersionStore.load(m2, path); s2.use("foreign"); assert same_as(m2, foreign)

def test_more_than_2_31_values_on_the_gpu():
    """the kernel indexed values in 32 bits and wrote out of range on Qwen2.5-3B (3.09 G values, 2026-11-30); a model
    above 2^31 values with changes BEYOND that boundary must switch exactly. GPU + Triton + ~10 GB free; opt in with
    MLCODEC_BIG_TEST=1 (skipped otherwise)."""
    if torch is None or not torch.cuda.is_available() or os.environ.get("MLCODEC_BIG_TEST") != "1":
        raise SkipTest("requires CUDA and MLCODEC_BIG_TEST=1")
    from mlcodec.versions_lib import mlcodec_versions as V
    if not V._kernels(): raise SkipTest("requires Triton")
    n = (1 << 31) + 5000
    class Big(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.w = torch.nn.Parameter(torch.empty(n, dtype=torch.bfloat16, device="cuda").normal_(0, 0.02))
    m = Big(); st = V.VersionStore(m)
    host = m.w.detach().cpu(); ver = host.clone(); u = ver.view(torch.int16)
    pos = torch.tensor([0, 1000, (1 << 31) - 1, 1 << 31, (1 << 31) + 1, n - 1])   # both sides of the 2^31 boundary
    u[pos] = u[pos] + torch.tensor([1, -2, 3, 1, -1, 7], dtype=torch.int16)
    st.add("v", {"w": ver}, verify=True)                              # checksums both ways: raises if anything is off
    st.use("v"); got = m.w.detach()[pos].cpu().view(torch.int16); st.use(None, verify=True)
    assert torch.equal(got, u[pos]), "values beyond 2^31 were not switched exactly"

def test_kernel_matches_fallback():
    if torch is None or not torch.cuda.is_available():
        raise SkipTest("requires CUDA")
    from mlcodec.versions_lib import mlcodec_versions as V
    if not V._kernels(): raise SkipTest("requires Triton")
    m = model(torch.bfloat16, "cuda"); st = V.VersionStore(m); v = fine_tune(m, "mixed", 4); st.add("v", v, verify=False)
    other = model(torch.bfloat16, "cpu", seed=5)                      # a whole version goes through its own kernel
    st.add("w", {k: p.detach().clone() for k, p in other.named_parameters()}, verify=False)
    assert st.info("w")["ladder"] == "whole"
    k = V._kern
    for name in ("v", "w"):
        st.use(name); a = st.flat.clone(); st.use(None); base1 = st.flat.clone()
        V._kern = False                                                # force the torch path on the same data
        try:
            st.use(name); b = st.flat.clone(); st.use(None); base2 = st.flat.clone()
        finally: V._kern = k
        assert torch.equal(a, b), "GPU kernel and torch fallback disagree on version %s" % name
        assert torch.equal(base1, base2), "switching back from %s differs between kernel and fallback" % name

if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f()
            except SkipTest as exc:
                print("[SKIP]", k, exc)
            else:
                print("[PASS]", k)
