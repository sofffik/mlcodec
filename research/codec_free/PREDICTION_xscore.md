# Is there a reference elsewhere on the Hub for repositories with no float file? (written 2026-12-02 20:50, before any run)

Survey (300 most-downloaded GGUF repositories, 66.7 TB): 32 repositories hold neither a float file nor a Q8 (group D),
7.3 % of the bytes. They pack to ~95 % today (HauhauCS 96.8 %). One case was measured by hand: with the right file of
ANOTHER repository HauhauCS costs 7-21 %; with the file its model card points to, 72 %.

Sizing first: 75 % of group D's bytes are four repositories of 0.5-1.2 TB (files of 80-300 GB). They cannot be packed on
a free 87 GB machine. So this run is two things:
 (a) a remote score for every case, giants included: headers and 8 sampled tensors are fetched by range requests
     (tens of MB), score = share of the target's codes the candidate predicts exactly;
 (b) the real container + exact rebuild only where target <= 26 GB and reference <= 45 GB.
The size of a giant is then COMPUTED from its score through the measured (score, size) pairs - never called measured.

Discovery is automatic (Hub API): quantisations and fine-tunes of the card's base model and of the base's base, a name
search, and the rule "-i1-GGUF" -> "-GGUF". No hand-picked references.

16 cases: HauhauCS (known answer, tests the discovery) + 15 of group D, the four giants among them.

Predictions
1. Discovery finds a candidate with score >= 0.5 for: HauhauCS yes (75 %: the huihui file must come up through the name
   search); over the 15 others, 6-10 of 15. Gated repositories (Google's QAT) will not list without a token: 1-3 cases lost.
2. Sibling repositories of the same publisher (Sage Q4_K_M <- Sage Q8_0; an imatrix repository <- its static sibling):
   score 0.85-0.99 for static quants, 0.6-0.9 for imatrix quants.
3. The four giants: a reference with score >= 0.5 exists for at least 2 of 4 (they are quantisations of released open
   weights; someone publishes a Q8 or a float GGUF: 60 %).
4. Measured size against score, over the cases that get a full measurement (expected 3-6 cases): monotone - a higher
   score never gives a larger file (Kendall tau >= 0.8). From the HauhauCS pair runs: 7 % at the best reference,
   18-21 % at a quantised base, 72-74 % at the wrong base.
5. Speed: scoring one candidate takes under 60 s and under 150 MB of traffic.

Decision
- 1-3 hold: the weak spot "no float file" is closed in principle for most of group D; the number for the giants is a
  computed one and the next step is one giant measured for real on a machine with enough disk (Colab, with her OK on units).
- discovery fails (score < 0.5 for most): the references exist only outside GGUF (safetensors of the base). Then the
  next step is a reference read straight from safetensors - the float values are the same, only the container differs.
