#!/usr/bin/env bash
# round 56: cost of the canonical-NaN rule in replay.c - old (none) / float compare / integer compare; digest of the integer variant.
cd "$(dirname "$0")"
PY=python3; command -v python3 > /dev/null 2>&1 || PY=python
echo "system: $(uname -s) $(uname -m)"; $PY -m pip install --quiet numpy ziglang > /dev/null 2>&1
FMA=""; case "$(uname -m)" in x86_64|amd64|AMD64) FMA="-mfma";; esac
SO=so; D=$PWD; [ "$(uname -s)" = "Darwin" ] && SO=dylib; case "$(uname -s)" in MINGW*|MSYS*) SO=dll; D=$(pwd -W);; esac
[ "$(uname -s)" = "Linux" ] && echo "cpu: $(lscpu | grep -m1 'Model name' | sed 's/.*: *//')"
$PY -m ziglang cc -O2 -ffp-contract=off -fno-fast-math $FMA -DREPLAY_SRC='"replay_int.c"' -o rdi replay_san2.c && echo "integer variant: $(./rdi)"
for v in replay_old.c pkg/src_c/replay.c replay_int.c; do $PY -m ziglang cc -shared -O2 -ffp-contract=off -fno-fast-math $FMA -o $(basename $v .c).$SO $v 2> /dev/null; done
for i in 1 2 3 4 5; do echo "  ns/value old / float rule / integer rule: $($PY rspeed.py $D/replay_old.$SO) / $($PY rspeed.py $D/replay.$SO) / $($PY rspeed.py $D/replay_int.$SO)"; done
echo "ALL DONE"
