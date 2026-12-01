import struct
for rev, out in (("stage1-step247000-tokens1036B", "o_r32.bin"), ("stage1-step248000-tokens1041B", "o_t32.bin")):
    f = open("o_%s.st" % rev, "rb"); n = struct.unpack("<Q", f.read(8))[0]; f.seek(8 + n); open(out, "wb").write(f.read(1 << 29))
