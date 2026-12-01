p = "C:/tmp/mlcodec-pkg/mlcodec/hooks.py"; s = open(p, encoding="utf-8").read()
old = '''        self.last_prev = ref if self.restore else None
'''
new = '''        self.last_prev = ref if self.restore else None
        self._ref_released = ref is not None and not self.restore
'''
assert s.count(old) == 1; s = s.replace(old, new)
old = '''        if not self.restore:
            return checkpoint
        loaded = torch_ckpt.torch_load(
            self.last_path, prev=self.last_prev,'''
new = '''        if not self.restore:
            return checkpoint
        if getattr(self, "_ref_released", False):
            raise ValueError("LightningMLCodecCallback: restore=True must be set before the checkpoint is saved; "
                             "without it the reference of the last save is released to save memory")
        loaded = torch_ckpt.torch_load(
            self.last_path, prev=self.last_prev,'''
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w", encoding="utf-8", newline="\n").write(s)
p = "C:/tmp/mlcodec-pkg/tests/test_hooks.py"; s = open(p, encoding="utf-8").read()
old = '''        cb2.restore = True
        restored = {}
        cb2.on_load_checkpoint(None, None, restored)
        _assert_state(restored, new)
'''
new = '''        cb2.restore = True                 # too late: the reference of the last save was released to save memory
        try:
            cb2.on_load_checkpoint(None, None, {})
            raise AssertionError("restore switched on after a delta save must be refused")
        except ValueError as e:
            assert "restore=True must be set before" in str(e)
        assert cb2.last_prev is None and cb2.prev is not None      # one copy held, not two
        cb2r = hooks.LightningMLCodecCallback(p2, restore=True)
        cb2r.on_save_checkpoint(None, None, old)
        cb2r.on_save_checkpoint(None, None, new)
        restored = {}
        cb2r.on_load_checkpoint(None, None, restored)
        _assert_state(restored, new)
'''
assert s.count(old) == 1; s = s.replace(old, new); open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
