p = "C:/tmp/mlcodec-pkg/src_c/fdl4_tpl.h"; s = open(p, encoding="utf-8").read()
old = "((r ^ ft[sv2]) & ~(uint32_t)MAGMASK & (FD_W == 16 ? 0xFFFFu : 0xFFFFFFFFu))"
assert s.count(old) == 1; s = s.replace(old, "((r ^ ft[sv2]) & (MAGMASK + 1u))"); open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "C:/tmp/mlcodec-pkg/mlcodec/torch_ckpt.py"; s = open(p, encoding="utf-8").read()
old = '''    """Keeps the last checkpoint in memory; each save is coded against it."""
'''
new = '''    """Keeps the last checkpoint in memory; each save is coded against it.

    Memory: one copy of the checkpoint is held between saves (the reference for the next save). The old reference is
    released before the new copy is taken, so a save does not hold two copies at once. If taking the copy fails, the
    next save is a full one."""
'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''                       fsync=fsync, allow_pickle=self.allow_pickle)
        self.prev = _clone(obj)
        return r
'''
new = '''                       fsync=fsync, allow_pickle=self.allow_pickle)
        self.prev = None                         # release the old reference first: never two copies at once
        self.prev = _clone(obj)
        return r
'''
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w", encoding="utf-8", newline="\n").write(s)

p = "C:/tmp/mlcodec-pkg/mlcodec/hooks.py"; s = open(p, encoding="utf-8").read()
old = '''        self.last_prev = self.prev
        self.last_path = out
        self.last_result = torch_ckpt.torch_save(
            out, checkpoint, prev=self.last_prev, threads=self.threads,
            level=self.level, fsync=self.fsync, allow_pickle=self.allow_pickle)
        self.prev = torch_ckpt._clone(checkpoint)
        return self.last_result
'''
new = '''        ref = self.prev
        self.last_path = out
        self.last_result = torch_ckpt.torch_save(
            out, checkpoint, prev=ref, threads=self.threads,
            level=self.level, fsync=self.fsync, allow_pickle=self.allow_pickle)
        # The reference of the file just written is needed again only to read that file back (restore=True).
        # Without restore it is released before the new copy is taken: one copy held, never two.
        self.last_prev = ref if self.restore else None
        self.prev = ref = None
        self.prev = torch_ckpt._clone(checkpoint)
        return self.last_result
'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''    read. The reference and path used by the most recent save are kept
    separately for ``on_load_checkpoint``, which optionally merges the
    compressed copy back into the dict Lightning supplies.
'''
new = '''    read. With ``restore=True`` the reference and path used by the most recent
    save are kept separately for ``on_load_checkpoint``, which merges the
    compressed copy back into the dict Lightning supplies. Memory held between
    saves: one copy of the checkpoint, two with ``restore=True``.
'''
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
