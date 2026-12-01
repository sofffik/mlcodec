"""torch_save: bring tensors to the CPU one at a time (not all of them before the first is coded); trim() also drops the
calling thread's output buffer."""
p = "C:/tmp/mlcodec-pkg/mlcodec/torch_ckpt.py"; s = open(p, encoding="utf-8").read()
old = '''        plan = [(k,) + _plan_tensor(val, prev_tensors.get(k)) for k, val in tensors.items()]

        def jobs():                                     # lazily, so a predicted reference lives only while it is being used
            for k, m, raw, job in plan:
                if job is None:
                    continue
                cands = list(decay.get(k) or ())
'''
new = '''        pending = collections.deque()                   # entries in tensor order: (key, footer entry, raw bytes or None)

        def jobs():
            # Lazily, one tensor at a time: a tensor on a GPU is brought to the CPU only when its turn comes, and a
            # predicted reference lives only while it is being used. Nothing of the checkpoint's size is held here.
            for k, val in tensors.items():
                m, raw, job = _plan_tensor(val, prev_tensors.get(k))
                pending.append((k, m, raw))
                if job is None:
                    continue
                cands = list(decay.get(k) or ())
'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''        payloads = _encode_stream(jobs(), threads, level)
        try:
            for k, m, raw, job in plan:
                m["id"] = k
                m["off"] = f.tell()
                if job is not None:
                    blob = next(payloads)
                    m["len"] = len(blob)
                    f.write(blob)
                else:
                    f.write(raw)
                meta["tensors"].append(m)
                raw_total += m["raw"]
        finally:
            trim()
'''
new = '''        def put(blob):                                  # writes the entries that are stored as they are, then one coded payload
            nonlocal raw_total
            while pending:
                k, m, raw = pending.popleft()
                m["id"] = k
                m["off"] = f.tell()
                meta["tensors"].append(m)
                raw_total += m["raw"]
                if raw is not None:
                    f.write(raw)
                    continue
                if blob is None:
                    raise RuntimeError("mlcodec: a coded tensor has no payload")
                m["len"] = len(blob)
                f.write(blob)
                return
            if blob is not None:
                raise RuntimeError("mlcodec: a payload has no tensor")

        try:
            for blob in _encode_stream(jobs(), threads, level):
                put(blob)
            put(None)                                   # entries stored as they are after the last coded tensor
        finally:
            trim()
'''
assert s.count(old) == 1; s = s.replace(old, new)
old = "import copy\nimport ctypes\n"
assert s.count(old) == 1; s = s.replace(old, "import collections\nimport copy\nimport ctypes\n")
open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "C:/tmp/mlcodec-pkg/mlcodec/__init__.py"; s = open(p, encoding="utf-8").read()
old = '''    """Release the working memory the codec keeps between calls (done automatically after every save_* / load_*)."""
    _lib.fdl4_trim()
'''
new = '''    """Release the working memory the codec keeps between calls (done automatically after every save_* / load_*):
    the library's per-thread scratch and this thread's output buffer (as large as the largest tensor coded)."""
    _lib.fdl4_trim()
    _tls.buf = None
'''
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
