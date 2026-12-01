"""Sign-in helper for the Colab CLI, so that nobody has to copy a long link or paste a code into a terminal.
It starts `colab sessions`, opens the Google consent page in the default browser, then waits until the authorization
code appears in the clipboard (the Copy button on Google's page) and hands it to the CLI. The code is never printed
and never written to a file; anything else in the clipboard is ignored."""
import re, subprocess, sys, threading, time, tkinter, webbrowser
COLAB = r"C:\tmp\colabcli-venv\Scripts\colab.exe"
def clip():
    try:
        r = tkinter.Tk(); r.withdraw(); s = r.clipboard_get(); r.destroy(); return s.strip()
    except Exception:
        return ""
p = subprocess.Popen([COLAB, "sessions"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
out = []; url = [None]
def pump(stream):
    for line in stream:
        m = re.search(r"https://accounts\.google\.com/\S+", line)
        if m: url[0] = m.group(0)
        else: out.append(line.rstrip())
threading.Thread(target=pump, args=(p.stderr,), daemon=True).start()
t0 = time.time()
while url[0] is None and p.poll() is None and time.time() - t0 < 30: time.sleep(0.2)
if url[0] is None:
    rest = p.stdout.read() if p.poll() is not None else ""
    print("The CLI did not ask for a sign-in. Its output:\n" + "\n".join(out) + "\n" + rest); sys.exit(0 if p.poll() == 0 else 1)
before = clip(); webbrowser.open(url[0])
print("1. A Google page has opened in your browser. Choose your Google account and press Allow / Continue.")
print("2. Google then shows a code with a COPY button next to it. Press that button.")
print("3. Nothing else: this window notices the copied code by itself. Waiting (up to 15 minutes)...", flush=True)
code = None; t0 = time.time()
while time.time() - t0 < 900:
    s = clip()
    if s != before and re.fullmatch(r"4/[0-9A-Za-z_\-]{20,}", s): code = s; break
    time.sleep(0.7)
if code is None:
    p.kill(); print("No code was copied in 15 minutes. Nothing was changed; run this again when ready."); sys.exit(1)
print("Code received (not shown). Finishing the sign-in...", flush=True)
try: so, _ = p.communicate(code + "\n", timeout=120)
except subprocess.TimeoutExpired: p.kill(); so = "(the CLI did not answer in 2 minutes)"
code = None
so = so.replace("Enter the authorization code: ", "")
print("--- answer of the Colab CLI (exit code %s):" % p.returncode); print("\n".join(out[-6:])); print(so.strip()[-1500:])
print("SIGN-IN OK" if p.returncode == 0 else "SIGN-IN FAILED")
