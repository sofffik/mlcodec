# Can the exact-derivation work serve as a security test for model files? (2026-12-03)

Sofi's question: malicious files are being mixed into models; publications say such models were found on Hugging
Face; can what we built be used as a security test? This note: what is documented, what our method would and would
not catch, who already does what. Sources marked (P) were read on the primary page by a helper told to quote it;
those marked (H) are a helper's summary of search results and were not re-read.

## What is documented
- GGUF, in the wild, last week (P): Malspark, 2026-11-27, https://malspark.com/blog/malicious-gguf-models-hugging-face/ -
  5 malicious GGUF repositories by 2 accounts, 2,428 downloads, found in a scan of 226,310 GGUF repositories and
  572,184 chat templates. Mechanism 1: a Windows remote-access trojan APPENDED AFTER THE LAST TENSOR, and a chat
  template (swapped in days after upload) that makes the model begin every reply with a PowerShell line; the user
  must paste that line, which carves the payload out of the .gguf and runs it. Mechanism 2: a template that inserts a
  hidden directive for agents that have a shell tool. Weights were NOT compared with the official model; hiding data
  in tensor bytes (zero-scale Q8_0 blocks) was shown in the lab only. The five repositories were still online that day.
- GGUF templates (H): CVE-2024-34359 (template code execution in llama-cpp-python, 2024-05); Pillar Security
  2025-07 (poisoned template, weights untouched; the Hub shows only the first file's template); Splunk 2026-02
  (about 156,000 GGUF files, no malicious template, benign mismatches common).
- GGUF parser bugs (H): heap overflows from header counts and lengths (Cisco Talos and Databricks CVEs, 2024).
- Other formats (H): pickle code execution (JFrog 2024-02, "around 100" models; ReversingLabs 2025-02; Hugging Face
  with Protect AI, 2025-04: 4.47 M model versions scanned, 352,000 issues) - a different problem with its own
  scanners; nothing here applies to it.
- Weights (H): no in-the-wild GGUF with tampered tensor data was found by the search - which is not evidence that
  none exists: nobody could check weights at scale without the uploader's build. ETH Zurich's attacks ("Exploiting
  LLM Quantization" 2024, "Mind the Gap" 2025, a 2026 follow-up) make FLOAT weights that behave well in full
  precision and badly after an honest quantisation.

## Who already checks what
- gguf-radar (P; MIT, 633 stars; the Malspark author): static template analysis, bytes after the last tensor,
  non-zero padding, non-zero bytes in zero-scale blocks, `compare-template` against the base model. No comparison
  of tensor data with a source model.
- ggufpacker `attest` (P; 8 stars): rebuilds a quant from the F16 file with llama-quantize, compares every byte,
  writes a derivation proof. Its stated limits: needs the fixed llama.cpp build across machines, "old quants can't be
  checked".
- Model signing (H; OpenSSF model-signing 1.0, NVIDIA): proves who published a file; says nothing about community
  quantisations of it.

## What our method adds, attack by attack
| attack | caught by exact derivation + template comparison + byte accounting? |
|---|---|
| payload appended after the last tensor (the 2026-11 case) | yes, trivially (bytes no tensor explains) - gguf-radar already does this |
| poisoned or swapped chat template | flagged as "differs from the official template" - gguf-radar already does this; intent cannot be judged, benign differences are common |
| data or a backdoor hidden INSIDE tensor bytes (weights edited, then offered as a quant of a known model) | yes, and this is the part nobody else has for existing files: every block that is not what the quantiser makes of the official weights is listed; no heuristic about where the data hides is needed |
| the 5 trojan files, as a whole | they would fail on the first two rows; whether their weights are honest is unknown - nobody looked |
| ETH quantisation attack | NO: the quant is an honest derivation of the attacker's float weights |
| malicious "official" source, look-alike name, re-registered namespace | NO, unless the reference weights are pinned independently (a signature, a known hash) |
| fine-tunes, abliterated models, merges | reported as "not derived from the base" - true, and says nothing about safety |
| malformed header that attacks the parser | not a detector; our own parser is strict and in Python, but this is not what it is for |
| pickle, Keras, ONNX files | out of scope |

## Assessment
Yes as one component, no as a product by itself.
- What is ours: the weights channel. A positive statement - "these tensor bytes are exactly the quantiser's output for
  the signed weights; nothing else is in them" - for files that already exist, with no build recorded. gguf-radar
  cannot say it; ggufpacker says it only for quants whose build is at hand.
- What is not ours: the two channels real attackers used so far (appended bytes, templates) are easy and an open
  tool with users covers them. Offering those as new would be wrong.
- The honest product shape is the three checks together as a certificate of a CLEAN file ("official template, no
  unexplained bytes, every tensor block derived"), i.e. a white list, not a virus scanner. A scanner asks "does this
  look like known malware"; this asks "is there anything here that the official model does not explain".
- Blocking gaps are those of VERIFIER_evaluation.md: honest Q4_K / Q5_K files with 2-3 unexplained blocks in 32,000
  (a verifier may not cry wolf), unsloth's 0.1-2 %, metadata beyond the template, coverage.
- The census running now (PREDICTION_census.md) is the first measurement of the weights channel on popular files;
  it also records the template comparison and the bytes after the last tensor for each file. It names nothing as
  malicious.

## Not done, and not to be done on the laptop
A test against the five real malicious repositories would be the direct validation. It needs only headers and size
arithmetic (no payload byte fetched) and would run on the free runner, never locally (standing rule: no security
content on the laptop). Not started: it touches known-malicious repositories, so it waits for Sofi's word.

## Closing the three "no" rows - Sofi's question of 2026-12-03 ("can we close what we cannot now?")
### Row 1 (ETH attack). Prediction written 12:02, before cellpos.py runs
Idea to test: the attack must keep every float weight inside the cell of the malicious quantised model; whatever
makes the float model look harmless lives in WHERE inside the cell the weight sits. An honest model knows nothing of
the grid, so its positions should be uniform. Honest side, measured now on real blocks: for the plain-rounding types
(Q8_0, Q4_0, Q5_0) each fifth of the cell holds 20 +- 1 % of the weights and the outermost 2 % holds 2 +- 0.2 %;
for the K types the scale is refitted after rounding, so 2-10 % of weights sit outside the cell and the fifths are
not flat. 70 %. The attacked side (do weights pile at the cell edge?) is a hypothesis, not measured here.
Outcome (cellpos.py, 12:03; 1-8 M real weights a fixture): honest files are NOT uniform - they have FEWER
weights near the cell edge. Share of the in-cell weights in each fifth of the half-cell, centre to edge:
static plain rounding (Q8_0, Q5_0, Q5_1): 22-25 / 19 / 19-20 / 19 / 19-20; matrix-made Q4_0, Q5_0: 23 / 22 / 21 / 19 /
15; Q4_K from four sources (static, two uploaders 2024, one 2026): 25 / 23-24 / 21 / 17-18 / 11-13; Q5_K, Q6_K, Q3_K
alike. The outermost 2 % of the cell holds 0.85-1.9 % (Q4_K: 1.01, 1.10, 1.14, 0.92). Outside the cell: 0.02-1.7 %.
Prediction "uniform for plain rounding": roughly right for static files, wrong for matrix-made ones; "2-10 % outside
the cell for K types": WRONG, it is under 2 %. Cause not measured (the scale search minimises the weighted error,
which should pull weights away from the edges - a guess).
What it gives: the honest baseline is tight across four sources of one type (0.92-1.14 % in the outermost 2 %), so an
excess of even half a percent of weights at the edge would stand out. Whether real attacked weights show one is NOT
measured - no attacked model was touched.

### What is published about closing the three rows (helpers' reading of the primary pages, 2026-12-03; (V) = quoted verbatim by the helper, (S) = from a model-made summary of a part it could not read verbatim)
Row 1, float weights that turn malicious when quantised:
- My cell-position idea is CONTRADICTED by a published measurement: AgentQ (arXiv 2609.14060, 2026-09-12) reports
  (S) the share of weights near a rounding boundary as 0.019 for the clean and 0.019 for the attacked model, kurtosis
  3.50 against 3.49, and concludes the attack "fixes only which cell each weight rounds to, not where inside it the
  weight sits" and "is visible only via a per-layer weight difference from a trusted clean reference". (Its 0.019
  agrees with the 1.6-1.9 % I measured for honest plain-rounding files.) Formats there: bitsandbytes, not GGUF.
- The ETH papers (2405.18137, 2505.23786) do not say where the repaired weights sit (helper: absent in the text read).
  Their defence: noise added before quantising - works on some models, "has to be calibrated separately for each
  model"; for the 2026 outlier-injection attack (2605.15152) no workable noise level was found, but that attack (V)
  "is detectable by a simple statistical test ... by checking the distribution of weights".
- What the papers recommend: test the behaviour of the very file that is deployed, at each quantisation, against the
  full-precision model. No attacked checkpoint was released by anyone, only code.
- So: weights alone do not show the classic attack. The one weight-level signal named is the difference from a
  trusted reference - which is row 2.
Row 2, a look-alike or re-registered "official" source:
- Lineage from weights is published (HuRef 2312.04828, MoTHer 2405.18432, Independence Tests 2502.12292, Model Atlas
  with 63,000 models charted); finding a ROME edit from the weights alone is published (2505.20819, up to 99 %).
  No shipped tool was found that says "this is model X of publisher Y with these tensors changed in this way"
  (a failed search is not proof). No machine-readable list of verified publishers was found; signing (OpenSSF
  model-signing) exists but is not used by most repositories.
Row 3, pickle and Keras files:
- The allow-list answer exists and is the default: torch.load(weights_only=True) since PyTorch 2.6, Keras safe_mode,
  conversion to safetensors. Nothing of ours is needed there.

### Answer given to Sofi
1. Row 1: not by looking at the weights (measured baseline + the published negative); only (a) the behaviour test
   the papers ask for, which is model evaluation and not this codec work, or (b) the reference comparison of row 2
   when the file claims to be a known model. The outlier variant can be flagged by a known simple test.
2. Row 2: yes, in a changed form - identify a file by its CONTENT against trusted reference weights and report how
   it differs (identical / a few tensors changed / low-rank change / changed everywhere). The range-request
   machinery of the census does the fetching. "Who is official" cannot come from bytes: it needs a list of trusted
   publishers or signatures from outside.
3. Row 3: no, and no need.
