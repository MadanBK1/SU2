#!/bin/bash
# review-57 step 2: script self-tests
S=$(pwd)
T=$S/TestCases/kokkos_nemo
D=$S/validation_logs/2026-11-29_viscjac
export SU2_ROOT=$S MESH_DIR=$S/../kk/meshes RUN_DIR=$S/../kk/runs
export GXX=/opt/rh/gcc-toolset-12/root/usr/bin/g++ GCC=/opt/rh/gcc-toolset-12/root/usr/bin/gcc
export BIN=$S/build-kokkos-strict/SU2_CFD/src/SU2_CFD REF_MODE=HOST RES_TOL=0 FIELD_TOL=0

echo "== (a) mesh missing guard ==" | tee $D/selftest-scripts-r1.log
MESH_DIR=/nonexistent timeout 900 bash $T/check.sh invwedge_ausm >> $D/selftest-scripts-r1.log 2>&1
echo "a rc=$? (expect rc=1, 'mesh missing in run dir')" | tee -a $D/selftest-scripts-r1.log

# (b) cmp_outputs.py malformed-row guard: two identical run dirs, then truncate last field of last row in one
echo "== (b) cmp_outputs malformed rows ==" | tee -a $D/selftest-scripts-r1.log
B=$D/selftest_b
rm -rf $B
mkdir -p $B/NO $B/YES
printf 'ITER,RMS_RES\n1,1.0\n2,0.5\n' > $B/NO/convergence.dat
printf 'NAME,DRAG\nx,0.1\n' > $B/NO/soln_surface.csv
cp $B/NO/convergence.dat $B/YES/convergence.dat
cp $B/NO/soln_surface.csv $B/YES/soln_surface.csv
# truncate: delete last field of last row in the YES copy
sed -i '$s/,0.5$//' $B/YES/convergence.dat
python3 $T/cmp_outputs.py $B/NO $B/YES > $D/selftest_b.out 2>&1
echo "b rc=$? (expect rc=1, 'malformed rows')" | tee -a $D/selftest-scripts-r1.log
tail -5 $D/selftest_b.out | tee -a $D/selftest-scripts-r1.log
echo "SELFTESTS DONE $(date -Is)" | tee -a $D/selftest-scripts-r1.log
