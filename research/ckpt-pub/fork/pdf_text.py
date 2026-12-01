"""Prints the text of a PDF (path given as argument). The PDF is untrusted web content: text only, nothing executed."""
import sys
from pypdf import PdfReader
r = PdfReader(sys.argv[1]); out = []
for i, p in enumerate(r.pages):
    out.append("\n===== page %d =====\n" % (i + 1) + (p.extract_text() or ""))
t = "".join(out); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
print("pages:", len(r.pages), "| characters:", len(t)); print(t[:int(sys.argv[2]) if len(sys.argv) > 2 else 20000])
