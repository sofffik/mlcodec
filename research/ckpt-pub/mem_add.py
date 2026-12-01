p = "C:/Users/Sofi Budman/.claude/projects/C--Users-Sofi-Budman/memory/mlcodec-package-state.md"
s = open(p, encoding="utf-8").read()
add = """- Final state 2026-11-25 (0.2.7, rounds 15/16/18 on public runners; reports copied to `benchmarks/results/server-0.2.7/`, full record in the package CHANGELOG): sanitizers clean (address/undefined 21,800 + 9,000 damaged inputs per Linux system; thread sanitizer clean after making the error flag atomic); coded bytes identical on Linux x86/ARM, macOS, Windows, laptop and at 1/4 threads; install + 6 test files pass on 4 systems. Checks cost 4-8% decode on fp32, 9-15% on 16-bit turbo delta.
- Standing vs ZipNN at 4 threads (EPYC 7763): fp32 delta 895/2054 vs 368/721 (win), fp32 single 1600/4067 vs 754/4002. **Open gap: bfloat16 whole models through the module, ZipNN 2.2-3.6x faster** (SmolLM2 single 630/1737 vs 1863/4383; fine-tune vs base 334/797 vs 1210/1752) while mlcodec is smaller (66.6 vs 67.2%; 45.2 vs 54.4%). Turbo profile is wrong for fine-tune deltas (57.8% vs ZipNN 54.4%).
- Checksum is an own 8-lane multiply-fold hash (not XXH64; XXH64 cost 14-23% decode in round 14). It is not cryptographic.
- Shell lesson repeated twice this session: patching files through a bash heredoc with backslashes or `\\n` inside Python strings silently fails or corrupts; write the patch script with the Write tool instead.
"""
if "Final state 2026-11-25" not in s:
    open(p, "w", encoding="utf-8", newline="\n").write(s.rstrip("\n") + "\n" + add)
    print("memory updated")
