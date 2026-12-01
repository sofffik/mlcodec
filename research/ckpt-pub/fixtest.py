p = "C:/tmp/mlcodec-pkg/tests/test_torch_ckpt.py"; s = open(p, encoding="utf-8").read()
a = s.index('if __name__ == "__main__":\n    _run()\n    def test_reference_on_disk():')
head = s[:a]; body = s[a + len('if __name__ == "__main__":\n    _run()\n    '):]
body = body.replace('\n\ntest_reference_on_disk()\nprint("torch checkpoint tests passed")', "")
s = head + body.rstrip("\n") + '\n\n\nif __name__ == "__main__":\n    _run()\n    test_reference_on_disk()\n    print("torch checkpoint tests passed")\n'
open(p, "w", encoding="utf-8", newline="\n").write(s)
