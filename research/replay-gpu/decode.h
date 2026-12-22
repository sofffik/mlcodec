NEED(32)
{ u32 k = de[acc & ((1 << LE) - 1)], ex = k & 255; TAKE(k >> 8);
  if (!ex) { u32 f = acc & 1; TAKE(1); if (f) { NEED(32) x = (u32)acc; TAKE(32); } }
  else { u32 s = acc & 1; TAKE(1); k = dt[acc & ((1 << LT) - 1)]; u32 tz = k & 255; TAKE(k >> 8);
         x = s << 31 | ex << 23;
         if (tz != ZM) { int r = 22 - (int)tz; NEED(r) x |= (((u32)acc & ((1u << r) - 1)) << 1 | 1) << tz; TAKE(r); } } }
