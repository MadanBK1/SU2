# KOKKOS_PROGRESS — inter-session memory (branch su2kokkos_qwenlocal_agent)

## Item status (mirrors section 4 of LOCAL_AGENT_TASK.md)
- [x] 4.1 Script env-var paths (SU2_ROOT/MESH_DIR/RUN_DIR) — done 2026-11-24
- [x] 4.2 Batch A gates: G1, G2, G3, G4, G6 all PASS after fix 4450650725 — done 2026-11-24 round 6
- [~] 4.3 CUDA V100 build + GPU run — G5 PASS at HEAD 1345917349 (r232: cuda rc=0 15/15 + strict rc=0, binary 11-28 15:00, log validation_logs/2026-11-28_4.3-CUDA/ + INDEX row; supersedes fecb7d8123); G7 BLOCKED (no /dev/nvidia* in sandbox, re-confirmed r190/191/192/231/232; g7_all.sh launch dies with sandbox teardown); nsys BLOCKED (not installed)
- [x] 4.4 Device schemes: Roe, MSW, LAX, AUSM+-up2 — all done/merged (task file 4.4 [x]: d761e92, 20eabd2, AUSM 2026-11-25)
- [x] 4.5 BCs — done per task file [x]: Smoluchowski–Maxwell slip merged 33bd882, supersonic inlet done; BC_Inlet + catalytic wall n/a (CPU not operational)
- [~] 4.6 Solver options: ILU(n>0) done (device-resident), LU-SGS merged, MG levels merged, periodic markers MERGED (b8b11be), periodic+NS MERGED (review 39), **periodic+DT + periodic+AUSMM MERGED into su2kokkos a69acea (review 40 — do NOT re-validate)**, periodic+Lim: limfix queue ALL GREEN (round 228, strict a79ba65db2: off/pervenkoff/r1/ab/regress-13 PASS bitwise; hostlim PASS bitwise in verify mode — queue EXPECT fixed r228); deforming grids pending
- [x] 2(a) zc2a bndsync: MERGED into su2kokkos acd29c6 (review 46, 2026-11-28). Queue was ALL GREEN (round 228, strict cf5529207b: g1-bnd/g1-bndall PASS bitwise; HIST 4/4 IDENTICAL 12x25830; regress 13/13 PASS)
- [~] 2(b) zc2b devsym (device symmetry gradient correction DEFAULT): queue ALL GREEN (round 230, strict dd74485e70: g1-sym 4/4 bitwise, symgg, ab-sym STAGE_VERIFY 2/2 bitwise, symoff control bitwise, regress 19/19 bitwise; NF ratios 1.51/0.73/1.00 all PASS; ledger: steady it9 HtoD 0 B vs 8.856e+04 B, DtoH 5.296e+04 B vs 1.415e+05 B); hostlim rerun PASS (gap closed); MERGE requested
- [~] 2(c) zc2a step 2 bndp (pressure-only bnd sync, review 48 queue): MERGED into su2kokkos af66b75 (review 49). Queue was ALL GREEN r239: G1 _bndp ausm+lax bitwise, _bndp visccone bitwise, _bndfull control bitwise; 19-case regress bitwise; NF PASS 1.00/1.51; ledger steady-iter DtoH 5.296e+04 B (full) -> 1.175e+04 B (bndp)
- [x] 2 LAX residency (device-only Lambda + device MAX_EIGENVALUE halo, review 49 dev code): **QUEUE ALL GREEN r242/245/246/250 — MERGE requested (review 50)**: G1 single-rank bitwise (g1-lamdev/lamhost, e4553e8f7d); G1 MPI NP=2 bitwise incl. halohost A/B + halonone NEG control FAILs as required (2e7dcb21fe, strict-mpi; r1 MPI FAILs were non-MPI-binary artifact); resident ON confirmed in chk log; ledger: invwedge_lax steady it9 DtoH 2.184e+05 B (lamhost) -> 1.175e+04 B (lamdev, MaxEigenvalue DtoH 2.066e+05 B removed); regress 19/19 bitwise (a760b07134); NF PASS ratios 1.13 (it11) / 0.61 (it100), NOISEFLOOR OVERALL PASS; LAX periodic/MG-LAX strict: N/A (no such cfgs exist); INDEX.md complete (r250). **MERGED into su2kokkos c2c14b8 (review 51, 2026-11-29) — do NOT re-validate.**
- [~] 2(a)-force (Madan via review 51): dev code e67af44 (review 52) — QUEUE STEPS 1-7 ALL GREEN r254-265: G1 strict bitwise + cmp_outputs super_cat/partial_cat/axi_visccone (forces/heat flux/surface CSV bitwise); host control bitwise; MPI NP=2 bitwise (r263); ledger steady DtoH 1.805e+05 B -> 3.963e+04 B ~78% down (r264); regress 19/19 bitwise + NF super_cat 0.39/0.73 PASS (r265); MERGE requested r265 (READY FOR REVIEW last line).
- [ ] 4.7 Turbulence coupling (or documented host-only)
- [ ] 4.8 Performance (after 4.3)
- [ ] 4.9 Keep feature-coverage matrix accurate after every item

## Environment facts (roam148-045, V100, GCC 12 toolset)
- Clone: /home/mpr7366/software/AgenticTest/SU2
- Meshes (done): /home/mpr7366/software/AgenticTest/kk/meshes/{invwedge,5x5Mesh,viscwedge}.su2; runs dir ../kk/runs (empty)
- No build-* directories yet (as of 2026-11-24 round 2). G3 needs baseline binaries from cd2cd46 saved before/during the 35b6f39+ builds.
- Toolchain: ninja at /usr/bin/ninja; gcc-toolset-12 at /opt/rh/gcc-toolset-12; meson NOT on PATH — use ./meson.py (vendored externals/meson exists) or pip-less fallback per section 2; Kokkos submodule extracted (subprojects/Kokkos/bin has kokkos_launch_compiler, nvcc_wrapper); externals/eigen present; CoolProp, MLPCpp, Mutationpp extracted.
- G2/G1 gates run against $SU2_ROOT/build-kokkos-strict and build-kokkos-serial; G6 against build-kokkos-strict-mpi; G3 scripts take OLD= (default /home/claude/bin_pre/...) and NEW= env vars → point OLD at the cd2cd46 binary.

## Log

(Entries through round 263 are in KOKKOS_PROGRESS_ARCHIVE.md — grep it, never read it whole.)


- 2026-11-29 round 264 (this session): review-53 step 6 (ledger) launched.
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 121; GPU absent -> G7 stays BLOCKED).
  Script TestCases/kokkos_nemo/.ledger_wallf_r1.sh created (strict, REF_MODE=HOST RES_TOL=0 FIELD_TOL=0,
  RUN_TAG=_wallf, EXTRA_CFG=FX (HISTORY AERO_COEFF,HEAT + SURFACE_CSV etc), SU2_KOKKOS_LEDGER=1, check.sh super_cat)
  -> validation_logs/2026-11-29_2a-force/ledger-wallf-super_cat-r1.log (running in background, harness bg bdwqprmoe).
  Compare steady-iter DtoH vs baseline 1.805e+05 B (ledger-force-base-super_cat-r1.log).
  NEXT: on PASS grep KOKKOS_NEMO_LEDGER lines, copy chk_super_cat_wallf_{NO,YES} logs if present, INDEX row, progress, commit;
  then queue step 7 (regress + NF) -> g1-wallf-regress-r1.log, nf-wallf-super_cat-r1.log; then step 9 MERGE request.
  RESULT step 6: G1 strict super_cat_wallf PASS bitwise (OVERALL: PASS, max|dres|=0.00e+00, maxfield=0.00e+00, check.sh rc=0).
  Ledger (chk_super_cat_wallf_YES/log.txt, 5 KOKKOS_NEMO_LEDGER lines): steady it9 HtoD 0.000e+00 B, DtoH 3.963e+04 B
  (BC 1.360e+02 B; sync Primitive+secondaries 3.940e+02 B; sync boundary Primitive + viscous-wall gradient/transport 3.910e+04 B).
  Baseline r251 same case: DtoH 1.805e+05 B (1.800e+05 B boundary sync) -> down ~78%; well below 1.805e+05 B as expected.
  YES stage line: "wall force/heat flux/traction (2(a)-force): device, 370 wall vertices".
  Archived: ledger-wallf-super_cat-r1.log + __super_cat_{NO,YES}.log + YES soln_surface.csv -> validation_logs/2026-11-29_2a-force/; INDEX row added.
  NEXT (queue step 7): regress + NF -> g1-wallf-regress-r1.log, nf-wallf-super_cat-r1.log; then step 9 MERGE request with non-empty reason.
- 2026-11-29 round 265 (this session): review-52 step 7 (regress + NF).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 122; GPU absent -> G7 stays BLOCKED).
  Binaries confirmed post-dev-code: strict 11-29 02:01, serial 02:02 (review-52 step 1 builds); strict-mpi 04:47.
  Script TestCases/kokkos_nemo/.wallf_step7_r1.sh: (a) regress 19-case list strict G1 (REF_MODE=HOST RES_TOL=0 FIELD_TOL=0)
  -> g1-wallf-regress-r1.log; (b) NF CASE=super_cat production K=10 ITERS 11 100 -> nf-wallf-super_cat-r1.log.
  Launched in background (harness run_in_background). NEXT: on PASS copy logs -> validation_logs/2026-11-29_2a-force/, INDEX rows,
  then step 9 MERGE request `READY FOR REVIEW: MERGE: 2a-force — steps 1-7 all GREEN`.
  RESULT step 7: BOTH GREEN. Regress 19/19 PASS bitwise (OVERALL: PASS, all cases max|dres|=0.00e+00, field 0.00e+00; check.sh rc=0)
  -> g1-wallf-regress-r1.log. NF super_cat production: ITER 11 ratio 0.39, ITER 100 ratio 0.73, history 0.00/0.00 ->
  NOISEFLOOR OVERALL: PASS -> nf-wallf-super_cat-r1.log. INDEX rows added; logs already under validation_logs/2026-11-29_2a-force/.
  Steps 1-7 of review-52 queue now ALL GREEN (steps 1-4 r254-259, step 5 MPI r263, step 6 ledger r264, step 7 this round).
  NEXT: none for 2a-force queue — MERGE request below (review 53 step 3: non-empty reason required).
READY FOR REVIEW: MERGE: 2(a)-force — device wall force/heat-flux/traction (dev e67af44): steps 1-7 ALL GREEN — strict+serial build rc=0; G1 strict bitwise + cmp_outputs super_cat/partial_cat/axi_visccone (forces+heat flux+surface CSV bitwise); host control bitwise; MPI NP=2 bitwise + cmp_outputs; ledger steady DtoH 1.805e+05 B -> 3.963e+04 B (~78% down); regress 19/19 bitwise; NF super_cat ratios 0.39/0.73 PASS (K=10). Logs: validation_logs/2026-11-29_2a-force/ + INDEX.md

- 2026-11-29 round 266 (this session): review-54 merged 2(a)-force (su2kokkos c9894d7). New queue: 4.6-ILUn (dev 6424c29, syntax-only, NOT built).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 122; GPU absent -> G7 stays BLOCKED).
  STEP 1 DONE (GREEN): strict build [104/104] rc=0 (SU2_CFD relinked, binary 11-29 05:50) -> build-ilun-strict-r1.log;
  serial build [104/104] rc=0 (SU2_CFD relinked, binary 05:53) -> build-ilun-serial-r1.log. 0 errors in both.
  Prepared TestCases/kokkos_nemo/.ilun_g1_r1.sh (step 2: g1-ilun1-r1.log super_cat+invwedge_ausm F1=LINEAR_SOLVER_ILU_FILL_IN= 1;
  g1-ilun2-r1.log super_cat F2=...2; strict, REF_MODE=HOST RES_TOL=0 FIELD_TOL=0). check.sh EXPECT entries verified present.
  NEXT (queue step 2): `bash TestCases/kokkos_nemo/.ilun_g1_r1.sh` -> g1-ilun1-r1.log + g1-ilun2-r1.log; on PASS INDEX rows + commit;
  then step 3 (SU2_KOKKOS_ILU_BUILD=row _ilun1row; SU2_KOKKOS_ILUN_HOST=1 _ilun1host).

- 2026-11-29T05:56:38-05:00 [loop] round 266 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_054803_266.log
- 2026-11-29 round 267 (this session): review-54 queue 4.6-ILUn, step 1 done r266 (strict+serial builds rc=0 at 6424c29).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 122; GPU absent -> G7 stays BLOCKED).
  STEP 2 (this session): `bash TestCases/kokkos_nemo/.ilun_g1_r1.sh` running in background (bikv68pil) ->
  validation_logs/2026-11-29_ilun/g1-ilun1-r1.log (super_cat+invwedge_ausm F1 fill_in=1) + g1-ilun2-r1.log (super_cat F2 fill_in=2).
  NEXT: on PASS -> copy chk logs, INDEX rows, commit; then queue step 3 (SU2_KOKKOS_ILU_BUILD=row _ilun1row; SU2_KOKKOS_ILUN_HOST=1 _ilun1host).

- 2026-11-29T06:09:50-05:00 [loop] round 267 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_055658_267.log
- 2026-11-29 round 268 (this session): review-54 queue 4.6-ILUn; collected step 2 (r267 background job finished GREEN).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 121; GPU absent -> G7 stays BLOCKED).
  STEP 2 RESULT (GREEN): g1-ilun1-r1.log OVERALL PASS — super_cat_ilun1 + invwedge_ausm_ilun1 both bitwise (max|dres|=0.00e+00, field 0.00e+00);
  g1-ilun2-r1.log OVERALL PASS — super_cat_ilun2 bitwise. YES setup line: "[KOKKOS] ILU(n>0) device build (fill-in 1): team-per-row". INDEX rows added; committed.
  NEXT (queue step 3): `bash TestCases/kokkos_nemo/.ilun_step3_r1.sh` -> g1-ilun1row-r1.log (SU2_KOKKOS_ILU_BUILD=row _ilun1row) + g1-ilun1host-r1.log (SU2_KOKKOS_ILUN_HOST=1 _ilun1host); then step 4 A/B (SU2_KOKKOS_PRECOND_VERIFY=1).
- 2026-11-29 round 268 cont.: review-54 step 3 (kernel variant + host control) GREEN.
  g1-ilun1row-r1.log OVERALL PASS bitwise (YES line 228: "[KOKKOS] ILU(n>0) device build (fill-in 1): row-per-thread");
  g1-ilun1host-r1.log OVERALL PASS bitwise (YES log: no device-build line -> host path via SU2_KOKKOS_ILUN_HOST=1). chk logs copied from kk/runs; INDEX rows added; committed.
  NEXT (queue step 4): `bash TestCases/kokkos_nemo/.ilun_step4_r1.sh` -> ab-ilun1-r1.log (SU2_KOKKOS_PRECOND_VERIFY=1 _ilun1ab; gate: precond verify non-bitwise=0); then step 5 ledger.

- 2026-11-29T06:27:57-05:00 [loop] round 268 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_061010_268.log

- 2026-11-29 round 269 (this session): review-54 queue 4.6-ILUn (dev 6424c29); steps 1-4 now GREEN.
  Step 0: loop_pre_round.sh rc=0 (g7_all.sh pid 121; GPU absent -> G7 stays BLOCKED).
  STEP 4 (A/B precond verify) done GREEN (run finished just after r268; verified this round):
  ab-ilun1-r1.log super_cat_ilun1ab PASS bitwise (max|dres|=0.00e+00, maxfield=0.00e+00, check.sh rc=0);
  VERIFY gate (YES log): "[KOKKOS_NEMO_VERIFY] preconditioner device build vs host build: compares=11 non-bitwise=0";
  PERF: 11 device precond builds 23.3447 s incl. verification. 3 logs committed this round (INDEX row already in bf7eb90fed).
  Progress file trimmed to 11.4 KB (rounds 231-263 -> archive).
  NEXT (queue step 5): `bash TestCases/kokkos_nemo/.ilun_step5_r1.sh` -> ledger-ilun1-r1.log + ledger-ilun1host-r1.log
  (steady it9 HtoD/DtoH + PRECOND_H2D; expected: PRECOND_H2D -> 0 on device build, matrix DtoH gone vs host build).

- 2026-11-29T06:41:58-05:00 [loop] round 269 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_062817_269.log
- 2026-11-29 round 270 (this session): review-54 queue 4.6-ILUn; steps 1-4 GREEN (committed).
  Step 0: loop_pre_round.sh rc=0 (g7_all.sh pid 121; GPU absent -> G7 stays BLOCKED).
  STEP 5 (ledger) GREEN: ledger-ilun1-r1.log + ledger-ilun1host-r1.log both OVERALL PASS bitwise (check.sh rc=0).
  steady it9 super_cat: DEVICE build HtoD 0.000e+00 B, DtoH 3.963e+04 B (BC 1.36e+02 + sync 3.94e+02 + boundary 3.91e+04;
  NO matrix-DtoH / precond-HtoD lines) vs HOST build HtoD 2.147e+08 B, DtoH 8.316e+07 B (precond HtoD 2.147e+08 B,
  matrix DtoH 8.312e+07 B) -> reviewer's expected result: PRECOND_H2D -> 0, per-build matrix DtoH gone. chk logs copied,
  2 INDEX rows added, committed.
  STEP 6 GREEN: strict-mpi build [91/91] rc=0 (build-ilun-strict-mpi-r1.log); NP=2 g1-ilun1np2-r1.log OVERALL PASS bitwise
  (both ranks "[KOKKOS] ILU(n>0) device build (fill-in 1): team-per-row"; halo NEMO 5.851e+04 B + lin-algebra 9.158e+04 B/rank);
  chk logs copied, INDEX row added, committed. (First background attempt died after NO case — sandbox teardown; foreground rerun passed.)
  NEXT (queue step 7): regress 19-case strict (no EXTRA_CFG) -> g1-ilun-regress-r1.log; NF super_cat with $F1
  (EXTRA_CFG="$F1" CASE=super_cat K=10 ITERS="11 100" check_noisefloor.sh) -> nf-ilun1-r1.log; then step 8 MERGE request.

- 2026-11-29T06:59:33-05:00 [loop] round 270 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_064218_270.log
- 2026-11-29 round 271 (this session): review-54 queue 4.6-ILUn; steps 1-6 GREEN (committed r266-270).
  Step 0: loop_pre_round.sh rc=0 (g7_all.sh pid 122; GPU absent -> G7 stays BLOCKED).
  STEP 7 STARTED (this session): `bash TestCases/kokkos_nemo/.ilun_step7_r1.sh` running in background (beuv4ke5a) ->
  g1-ilun-regress-r1.log (19-case strict, no EXTRA_CFG) + nf-ilun1-r1.log (NF super_cat F1, K=10 ITERS="11 100").
  NEXT: on GREEN -> INDEX rows, commit, then step 8 READY FOR REVIEW MERGE request (reason non-empty).
  STEP 7 RESULT: regress 19/19 PASS bitwise (OVERALL: PASS; g1-ilun-regress-r1.log, check.sh rc=0; full run before r1 killed by loop 10-min bg limit).
  NF r1 killed mid-run (ITER 11 PASS ratio 0.49; ITER 100 not reached) — kept archived. NF rerun r2 in background (b5ibt2e1s) -> nf-ilun1-r2.log.
  NEXT: on NF r2 GREEN -> INDEX rows (regress + NF r2), commit, then step 8 READY FOR REVIEW MERGE (reason non-empty).
  STEP 7 COMPLETE (GREEN): regress 19/19 bitwise PASS (g1-ilun-regress-r1.log, rc=0); NF r1 KILLED by 10-min bg limit (ITER 11 PASS 0.49, kept archived);
  NF r2 GREEN — NOISEFLOOR OVERALL PASS: ITER 11 ratio 0.49, ITER 100 ratio 0.75, history 0.00/0.00, nf rc=0 (nf-ilun1-r2.log). INDEX rows added (3 incl. KILLED r1).
  Queue steps 1-7 ALL GREEN. NEXT: step 8 MERGE request (below). G7 (Madan V100) still BLOCKED (no GPU in sandbox).
READY FOR REVIEW: MERGE: 4.6-ILUn — device ILU(n>0) build (dev 6424c29): queue steps 1-7 ALL GREEN — strict/serial/strict-mpi builds rc=0; G1 strict super_cat+invwedge_ausm (fill_in 1/2), row-per-thread variant, HOST control all bitwise; A/B precond verify non-bitwise=0 (11 compares); ledger steady it9 HtoD 2.147e+08 -> 0 B, DtoH 8.316e+07 -> 3.963e+04 B (~99.95% down); MPI NP=2 bitwise; regress 19/19 bitwise; NF super_cat PASS ratios 0.49 (it11) / 0.75 (it100), K=10 (nf r1 KILLED by loop bg limit, r2 is the passing run; both archived). Logs: validation_logs/2026-11-29_ilun/ (32 files, all committed) + INDEX.md
