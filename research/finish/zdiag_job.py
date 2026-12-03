"""Where do the 0.008 points of raw go by which ZipNN is smaller than our fast profile on a single bfloat16 file?
(results/zn_result_job0.txt: Qwen2.5-0.5B 66.616 % against 66.608 %.) usage: zdiag_job.py   (runner; zipnn installed)

Per tensor: our fast-profile stream, split into stream header + index, and per 16-bit block of form 7 (one coded
plane, one raw plane): the raw plane, the table of code lengths, the eight segment lengths, the code bits; the ideal
cost of the coded plane (its order-0 entropy, per block); and ZipNN's bytes for the same tensor. Totals by tensor size."""
import json, math, mmap, os, struct, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "pkg"))
import mlcodec
from zipnn import ZipNN
W = os.environ.get("WORK", "/mnt/work")


def blocks(c):
    """[(offset, length)] of the blocks of a single fdl4 stream (format version 1: 24-byte header, 20-byte index entries)"""
    nb = struct.unpack_from("<Q", c, 16)[0]; n = struct.unpack_from("<Q", c, 8)[0]; k = (n + nb - 1) // nb
    return [struct.unpack_from("<QI", c, 24 + 20 * i) for i in range(k)], 24 + 20 * k


def main():
    p = os.path.join(W, "q.safetensors")
    subprocess.run(["curl", "-sL", "--fail", "--retry", "3", "-o", p, "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/model.safetensors"], check=True)
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    cls = {}; tot = {"raw": 0, "ours": 0, "zn": 0, "hdr": 0, "f7_raw": 0, "f7_tab": 0, "f7_seg": 0, "f7_code": 0, "f7_ideal": 0.0, "f7_vals": 0, "other": 0}
    forms = {}
    for k, v in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0] if kv[0] != "__metadata__" else -1):
        if k == "__metadata__" or v["dtype"] != "BF16": continue
        a, e = v["data_offsets"]; x = np.frombuffer(mm, np.uint16, (e - a) // 2, 8 + n + a).copy()
        c = mlcodec.compress(mlcodec.as_bf16(x.view(np.int16)), level=0, threads=4)
        z = len(ZipNN(bytearray_dtype="bfloat16", threads=4).compress(bytearray(x.tobytes())))
        sc = "<= 64K values" if x.size <= 65536 else ("<= 1M" if x.size <= 1 << 20 else "> 1M")
        d = cls.setdefault(sc, [0, 0, 0, 0]); d[0] += 1; d[1] += x.nbytes; d[2] += len(c); d[3] += z
        tot["raw"] += x.nbytes; tot["ours"] += len(c); tot["zn"] += z
        bl, h = blocks(c); tot["hdr"] += h; bs = struct.unpack_from("<Q", c, 16)[0]
        for i, (off, ln) in enumerate(bl):
            b = c[off:off + ln]; m = b[0]; forms[m] = forms.get(m, 0) + 1
            if m != 7: tot["other"] += ln; continue
            cnt = min(bs, x.size - i * bs); na = b[1 + cnt + 1] + 1
            tot["f7_vals"] += cnt; tot["f7_raw"] += cnt; tot["f7_tab"] += 3 + na; tot["f7_seg"] += 32; tot["f7_code"] += ln - 1 - cnt - 2 - na - 32
            hi = ((x[i * bs:i * bs + cnt].astype(np.uint32) >> 7) & 255)
            h_ = np.bincount(hi, minlength=256).astype(np.float64); q = h_[h_ > 0] / cnt
            tot["f7_ideal"] += float(-(q * np.log2(q)).sum()) * cnt / 8
    print("ZD file Qwen/Qwen2.5-0.5B bf16: raw %.1f MB | ours fast %.4f %% | ZipNN %.4f %% | difference %+.4f points = %+d bytes" % (tot["raw"] / 1e6, 100 * tot["ours"] / tot["raw"], 100 * tot["zn"] / tot["raw"], 100 * (tot["ours"] - tot["zn"]) / tot["raw"], tot["ours"] - tot["zn"]))
    for sc, (cnt, r, o, z) in sorted(cls.items()):
        print("ZD tensors %-13s %4d tensors %8.1f MB | ours %.4f %% | ZipNN %.4f %% | ours - ZipNN %+d bytes" % (sc, cnt, r / 1e6, 100 * o / r, 100 * z / r, o - z))
    print("ZD our stream headers and indexes %d bytes | blocks by form %s | bytes in blocks of other forms %d" % (tot["hdr"], dict(sorted(forms.items())), tot["other"]))
    v = max(tot["f7_vals"], 1)
    print("ZD form-7 blocks, %d values: raw plane %d bytes (8 bits a value) | code-length tables %d | segment lengths %d | codes %d = %.4f bits a value against the order-0 entropy %.4f (prefix-code loss %+d bytes)"
          % (v, tot["f7_raw"], tot["f7_tab"], tot["f7_seg"], tot["f7_code"], 8 * tot["f7_code"] / v, 8 * tot["f7_ideal"] / v, int(tot["f7_code"] - tot["f7_ideal"])))
    os.remove(p)


if __name__ == "__main__":
    main()
