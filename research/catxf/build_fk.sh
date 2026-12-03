#!/usr/bin/env bash
# Builds a small library with WCSTools' own FK4 <-> FK5 routines (fk425pv, fk524pv) for the catalogue test.
# wcscon.c is NOT in this repository (it is LGPL, Smithsonian Astrophysical Observatory): it is fetched here from a
# pinned commit of a public mirror and only the two routines with their tables are compiled.
# usage: build_fk.sh <compiler command...>      e.g. build_fk.sh cc      or      build_fk.sh python -m ziglang cc
set -e
SHA=2ef50007077c841cd2d9db57bb72218ee18956f9
[ -s wcscon.c ] || curl -sL --fail --retry 3 -o wcscon.c "https://raw.githubusercontent.com/Caltech-IPAC/Montage/$SHA/lib/src/wcstools-3.8.7/libwcs/wcscon.c"
[ "$(wc -l < wcscon.c)" = "2328" ] || { echo "wcscon.c: not the expected file"; exit 1; }
{ printf '#include <math.h>\n#include <stdlib.h>\n#include <stdio.h>\n#define PI 3.141592653589793238462643\n#define degrad(x) ((x)*PI/180.)\n#define raddeg(x) ((x)*180./PI)\n#ifdef _WIN32\n#define EXP __declspec(dllexport)\n#else\n#define EXP __attribute__((visibility("default")))\n#endif\nvoid fk524pv(); void fk425pv(); void fk524m(); void fk425m(); void fk524(); void fk425(); void fk524e(); void fk425e();\n'
  awk 'NR>=819 && NR<=1405' wcscon.c
  printf '\nEXP void conv425(double *ra, double *dec, double *pr, double *pd, long n) { long i; for (i = 0; i < n; i++) { double p = 0, v = 0; fk425pv(ra + i, dec + i, pr + i, pd + i, &p, &v); } }\nEXP void conv524(double *ra, double *dec, double *pr, double *pd, long n) { long i; for (i = 0; i < n; i++) { double p = 0, v = 0; fk524pv(ra + i, dec + i, pr + i, pd + i, &p, &v); } }\n'; } > fk_build.c
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) OUT=fk.dll; PIC="";; *) OUT=libfk.so; PIC="-fPIC";; esac
"$@" -O2 -std=gnu89 -ffp-contract=off -w -shared $PIC -o $OUT fk_build.c -lm
rm -f fk_build.c; echo "built $OUT"
