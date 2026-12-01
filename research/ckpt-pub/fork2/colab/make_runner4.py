s = open("runner3.py", encoding="utf-8").read()
a = '''jobs = [l.rstrip("\\n").split("|", 1) for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
say("=== %d jobs" % len(jobs))
for name, cmd in jobs:
    if name in done_jobs(): say("skip (done)", name); continue
'''
assert a in s, "loop head not found"
b = '''def read_jobs(): return [l.rstrip("\\n").split("|", 1) for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
say("=== %d jobs (the list is re-read before every job, so lines can be appended while it runs)" % len(read_jobs())); given_up = set()
while True:
    todo = [(n, c) for n, c in read_jobs() if n not in done_jobs() and n not in given_up]
    if not todo: break
    name, cmd = todo[0]
'''
s = s.replace(a, b)
old = '    else: say("GAVE UP on", name)\n'
assert old in s, "give-up line not found"
s = s.replace(old, '    else: say("GAVE UP on", name); given_up.add(name)\n')
open("runner4.py", "w", encoding="utf-8").write(s)
print("runner4 written")
