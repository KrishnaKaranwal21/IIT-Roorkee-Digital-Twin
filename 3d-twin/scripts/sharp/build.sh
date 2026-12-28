#!/bin/zsh
# everything for the sharp viewer, from photos to site/assets/p3d: ./sharp/build.sh [R02A_R]   (default: all three roads; finished photos are skipped; safe to restart)
cd "${0:A:h}/.."; PY=../sheet8_twin/.venv/bin/python; P=${1:-R02A_R,R10A_R,R13A_R}
[ -f work/sharp/index.json ] || { .venv/bin/python sharp/export.py && .venv/bin/python sharp/junction.py; }      # junction.py only once after each export
[ -f sharp/raster.dylib ] || clang -O3 -ffast-math -shared -o sharp/raster.dylib sharp/raster.c
$PY -u sharp/depth.py $P > work/sharp/raw.log 2>&1 &
$PY -u sharp/objects.py $P > work/sharp/obj.log 2>&1 &
wait
$PY -u sharp/plates2.py $P > work/sharp/plates2.log 2>&1
$PY -u sharp/heads.py $P > work/sharp/heads.log 2>&1
.venv/bin/python sharp/fit.py $P > work/sharp/fit.log 2>&1 && .venv/bin/python sharp/bake.py ${=P//,/ } --tex > work/sharp/bake.log 2>&1 && $PY -u sharp/people.py $P > work/sharp/people.log 2>&1 && $PY -u sharp/people_check.py $P > work/sharp/people_check.log 2>&1 && $PY -u sharp/riders.py $P > work/sharp/riders.log 2>&1 && $PY sharp/restore.py ${=P//,/ } > work/sharp/restore.log 2>&1 && .venv/bin/python sharp/morph.py > work/sharp/morph.log 2>&1 && .venv/bin/python sharp/marks.py > work/sharp/marks.log 2>&1      # all three roads
