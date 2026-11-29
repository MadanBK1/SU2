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

(Entries through round 230 are in KOKKOS_PROGRESS_ARCHIVE.md — grep it, never read it whole.)


- 2026-11-28 round 231 (this session): review 47 MERGED (zc2b-devsym -> su2kokkos 47b0020; Dev added g7_all.sh GPU runner 72bd3402f1).
  Step 0 loop_pre_round.sh launched g7_all.sh (pid 122) but the setsid child DIED with sandbox teardown (G7 dir never created; same as r227/229).
  GPU ABSENT in this sandbox (re-confirmed round 231: no /dev/nvidia*, nvidia-smi 'couldn't communicate with the NVIDIA driver') -> G7 GPU runtime BLOCKED (r190/191/192 + now).
  CUDA binary STALE (Nov27 23:16, predates devsym dd74485e70). This round (bounded chunk): rebuild build-kokkos-cuda + build-kokkos-strict at HEAD 72bd3402f1 = G5 for 4.3 (real nvcc compiles new KernelSymmetry).
  Next: confirm G5 rc=0 at HEAD; G7 runtime stays BLOCKED until a GPU is attached (Madan V100 shell / GPU-enabled sandbox).

- 2026-11-28T15:05:28-05:00 [loop] round 230 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_144632_230.log

- 2026-11-28 ~15:25 round 232 (this session): step 0 `bash TestCases/kokkos_nemo/loop_pre_round.sh` OK; its g7_all.sh
  launch (pid 121) died with sandbox teardown (r231 pattern; G7 dir never created, no state left). GPU ABSENT re-confirmed
  (nvidia-smi fails, no /dev/nvidia*) -> G7 runtime BLOCKED (r190/191/192/231/232; queue operator = Madan V100 shell).
  G5 at HEAD 1345917349 CLOSED (round-231 build evidence): cuda rc=0 (15/15 steps incl. link, binary 11-28 15:00,
  clean — only pre-existing nvcc deprecation warnings) + strict rc=0 (no work to do); archived validation_logs/2026-11-28_4.3-CUDA/
  (build-cuda-r1.log + G5_STATUS.txt + build_g5.sh) + INDEX row; 4.4/4.5 status lines ticked (were stale vs task file).
  Next: G7 retry only when a GPU is attached in this sandbox; 4.7 needs reviewer HEAVY (SA/SST kernels); 4.8 needs GPU timings.
  NOTE: `git commit` blocked by sandbox permission prompt (unattended; rounds 222-227 pattern) — 5 files STAGED for loop autosave.
  Progress file near 15 KB limit (14.2 KB): next round should move old log entries to KOKKOS_PROGRESS_ARCHIVE.md.

- 2026-11-28T15:29:44-05:00 [loop] round 231 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_150548_231.log

- 2026-11-28T15:41:19-05:00 [loop] round 232 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_153004_232.log

- 2026-11-28T15:52:58-05:00 [loop] round 233 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_154139_233.log

- 2026-11-28 round 234 (this session): loop_pre_round.sh OK; g7_all.sh launch (pid 121) — GPU ABSENT re-confirmed
  (nvidia-smi fails, no /dev/nvidia*) -> G7 queue BLOCKED again (r190/191/192/231/232; needs GPU-attached sandbox or Madan V100 shell).
  Bounded chunk (item 4.9): NEMO_KOKKOS_PORT_PLAN.md matrix accuracy —
  (a) row 271 periodic-limiter note stale "merge requested (review 39)" -> "MERGED into su2kokkos acd29c6 (review 46)";
  (b) added missing row: symmetry/Euler-wall gradient correction device-resident DEFAULT (zc2b, SU2_KOKKOS_NEMO_DEVICE_SYM=0 control,
  queue green r230, MERGED 47b0020 review 47).
  No code change (doc only; G1-G6 gates n/a).
  Next: G7 retry only when GPU attached; 4.7 needs reviewer HEAVY (SA/SST); 4.8 needs GPU timings (g7_all.sh).

- 2026-11-28T16:12:11-05:00 [loop] round 235 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_160013_235.log

- 2026-11-28T16:32:47-05:00 [loop] round 236 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_161232_236.log

- 2026-11-28T17:48:53-05:00 [loop] round 237 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_163307_237.log

- 2026-11-28 round 238 (this session): review 48 queue zc2a step 2 (pressure-only bnd sync), HEAD d4c623afc0.
  Step 0 loop_pre_round.sh rc=0 (g7_all.sh pid 121; dies on sandbox teardown as r227/229/231/232/234; GPU absent).
  Step 1 DONE: ninja -C build-kokkos-strict -j10 rc=0 (18/18) + ninja -C build-kokkos-serial -j10 rc=0 (28/28),
  gcc-toolset-12; logs validation_logs/2026-11-28_zc2a-bndp/build-bndp-{strict,serial}-r1.log + 2 INDEX rows.
  Next: step 2 G1 — BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_bndp check.sh invwedge_ausm invwedge_lax;
  RUN_TAG=_bndp check.sh axi_visccone; RUN_TAG=_bndfull SU2_KOKKOS_NEMO_BND_FULLROW=1 check.sh invwedge_ausm. Then steps 3-6 (ledger, regress+NF, MERGE).

- 2026-11-28 round 239 (this session): review 48 zc2a-bndp, HEAD 5968d1e627 (builds done r238).
  loop_pre_round.sh rc=0 (g7_all.sh pid 121; GPU absent -> same r231-234 pattern).
  Created TestCases/kokkos_nemo/bndp_queue.sh (resumable, .done markers; steps = review-48 queue:
  g1-bndp-r1, g1-bndp-visc-r1, g1-bndfull-r1, ledger-bndp/bndfull-r1, g1-bndp-regress-r1 (19 cases), nf-bndp-invwedge_ausm-r1).
  Queue launched in background; per-step results land in validation_logs/2026-11-28_zc2a-bndp/QUEUE_STATUS.txt.
  Next: read QUEUE_STATUS.txt; if G1 (steps 2-3) all PASS bitwise -> ledger bytes to this file, then regress+NF, then MERGE request.
  If any FAIL -> rerun step with SU2_KOKKOS_STAGE_VERIFY=1, paste <=20 StageCompare lines; EXPECT mismatch = fix EXPECT myself.

- 2026-11-28T18:33:33-05:00 [loop] round 239 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_175558_239.log

- 2026-11-28 r240 (review-48 zc2a-bndp): bndp_queue FINISHED, ALL PASS (code 5968d1e627).
  G1 strict bitwise: invwedge_ausm+lax _bndp PASS (71s); axi_visccone _bndp PASS (38s, full rows); invwedge_ausm _bndfull control PASS (37s).
  Regress 19/19 bitwise PASS (516s); NF invwedge_ausm PASS ratio 1.00 (it11) / 1.51 (it100).
  Ledger steady iter 9 (invwedge_ausm, strict): bndp  DtoH 1.175e+04 B — boundary sync 1.134e+04 B;
  bndfull (FULLROW=1)  DtoH 5.296e+04 B — boundary sync 5.256e+04 B. (5.256e4 -> 1.134e4 = 4.6x smaller)
  Gate logs + QUEUE_STATUS committed under validation_logs/2026-11-28_zc2a-bndp/ (INDEX rows already in). G7-all queue building in background (resumable).
READY FOR REVIEW: MERGE: zc2a-bndp — G1 strict bitwise all 5 runs (ausm+lax _bndp, axi_visccone _bndp, _bndfull control), regress 19/19 bitwise, NF ratio 1.00/1.51; ledger steady-iter boundary DtoH 5.256e4 -> 1.134e4 B (bndp vs bndfull)

- 2026-11-28T19:50:25-05:00 [loop] round 240 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_183353_240.log

- 2026-11-29 round 241 (this session): review 49 MERGED (zc2a-bndp -> su2kokkos af66b75 + 4.7 notice 7382f0f).
  New queue: item 2 LAX residency (dev code at HEAD 7a899e7fc8: device-only Lambda, device MAX_EIGENVALUE halo via HaloExchange, residency reject removed, N_GROUPS guard; EXPECT keys invwedge_lax_lamdev/lamhost/lamnp2/lamnp2host).
  Step 0 DONE: loop_pre_round.sh rc=0 (g7_all.sh pid 121; GPU absent -> G7 stays BLOCKED, same r190-234 pattern).
  Step 1 DONE: ninja strict rc=0 (19/19) + ninja serial rc=0 (19/19) — .bld_lam_r241.sh;
  logs validation_logs/2026-11-29_item2-lambda/build-lam-{strict,serial}-r1.log + 2 INDEX rows.
  Next (review 49 step 2): G1 single-rank — BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
  RUN_TAG=_lamdev check.sh invwedge_lax -> g1-lamdev-r1.log;
  RUN_TAG=_lamhost SU2_KOKKOS_NEMO_LAMBDA_HOST=1 check.sh invwedge_lax -> g1-lamhost-r1.log.
  Then step 3 MPI NP=2 (_lamnp2 / _lamnp2host / _lamnp2-halohost + NEGATIVE control SU2_KOKKOS_NEMO_HALO=none MUST FAIL),
  step 4 ledger (SU2_KOKKOS_LEDGER=1 _lamdev vs _lamhost), step 5 regress 19 + LAX-extra + NF invwedge_lax, then MERGE request.

- 2026-11-29 round 242 (this session): review 49 MERGED (zc2a-bndp -> af66b75); working review-50 dev code (item 2 LAX residency), HEAD e4553e8f7d.
  loop_pre_round.sh rc=0 (g7_all.sh pid 121; GPU absent -> G7 stays BLOCKED).
  Created TestCases/kokkos_nemo/lam_queue.sh (resumable, .done markers; steps 1-4 = review-50 queue:
  g1-lamdev, g1-lamhost, g1-lamnp2, g1-lamnp2host, g1-lamnp2-halohost, neg-lamnp2-halonone (MUST FAIL = control passes),
  ledger-lamdev/lamhost, g1-lam-regress (19 cases; no invper_lax*/*_mg-LAX cfgs exist -> LAX-extra N/A, invwedge_lax in list), nf-lam-invwedge_lax).
  **Step 2 (review) DONE r242: G1 single-rank ALL PASS bitwise** — g1-lamdev-r1 rc=0 wall=33s (invwedge_lax_lamdev PASS),
  g1-lamhost-r1 rc=0 wall=34s (invwedge_lax_lamhost PASS). Logs validation_logs/2026-11-29_item2-lambda/{g1-lamdev,g1-lamhost}-r1.log + QUEUE_STATUS.
  Next: lam_queue.sh maxstep=2 (MPI NP=2 incl. halonone negative control), then steps 3-4 (ledger, regress+NF), then MERGE request.

- 2026-11-28T20:15:09-05:00 [loop] round 242 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_200007_242.log

- 2026-11-28T20:27:28-05:00 [loop] round 243 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_201529_243.log

- 2026-11-28T20:45:28-05:00 [loop] round 244 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_202748_244.log

- 2026-11-29 round 245 (this session): item 2 LAX residency, review-50 queue, working step 3 (MPI NP=2).
  DIAGNOSIS: the r242 MPI FAILs (g1-lamnp2{,host,-halohost}-r1, neg-halonone-r1) are a TOOLING ARTIFACT —
  lam_queue.sh used BIN=$STRICT (non-MPI) with NP=2; check.sh mpiruns $BIN, so 2 independent single-rank
  processes interleaved stdout ("got 12 columns instead of 5"). strict-mpi build was stale (binary Nov 24);
  r243 rebuild died at meson regen (mesonbuild not on python path).
  r245 fixes: .bld_lammpi_r245.sh sets PYTHONPATH=externals/meson (ninja -n verified regen OK) -> build running,
  log build-lam-strict-mpi-r245.log; lam_queue.sh gains g1mpi() (BIN=strict-mpi) and the 4 MPI steps renamed
  -r1 -> -r2 (old artifact logs + .done markers kept, no deletion); INDEX.md: 4 rows marking the r1 runs as artifacts.
  RESULTS r245: strict-mpi build rc=0 (102/102, build-lam-strict-mpi-r245.log); MPI step (code 2e7dcb21fe):
  g1-lamnp2-r2 PASS bitwise (max|dres|=0, maxfield=0), lamnp2host-r2 PASS, lamnp2-halohost-r2 PASS,
  neg-halonone-r2 FAIL as REQUIRED (max|dres|=2.53e-04, maxfield=0.447 -> control PASS);
  residency confirmed ON in chk_invwedge_lax_lamnp2_YES/log.txt ("device-only (no DtoH; MPI halo rows:
  device exchange)", "device-resident state (Step 6): ON").
  In flight: `bash TestCases/kokkos_nemo/lam_queue.sh 4` -> ledger-lamdev/lamhost-r3? (steps 3: ledger-lamdev-r1/
  ledger-lamhost-r1), g1-lam-regress-r1 (19 cases), nf-lam-invwedge_lax-r1.
  Next after green: ledger DtoH bytes pasted into this file (review 50 step 4), then MERGE request
  `MERGE: item2-lambda — G1 bitwise single+MPI (NP=2, resident ON, halonone control FAILs), ledger, regress 19, NF`.

- 2026-11-28T21:46:13-05:00 [loop] round 245 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_204548_245.log

- 2026-11-29 r246 (this session): item 2 LAX residency (review-50 queue), steps 1-4 DONE (r242/245), working step 5 (regress+NF).
  LEDGER (review step 4) invwedge_lax steady iteration 9: _lamdev HtoD 0.000e+00 B, DtoH 1.175e+04 B
  (CenteredLAX 1.20e+02 B, sync Primitive+secondaries 2.82e+02 B, sync boundary Primitive 1.134e+04 B);
  _lamhost HtoD 0.000e+00 B, DtoH 2.184e+05 B (MaxEigenvalue DtoH 2.066e+05 B removed by device-only Lambda = nPointDomain*8 B, as predicted).
  r246: loop_pre OK (g7_all.sh pid 122; GPU absent -> G7 stays BLOCKED); r245 regress was killed by teardown (no .done) ->
  re-running `bash lam_queue.sh 4` (skips 1-3 via markers) = g1-lam-regress-r1 (19 cases) + nf-lam-invwedge_lax-r1.
  Next: if regress+NF green -> commit logs + INDEX rows -> READY FOR REVIEW: MERGE: item2-lambda (G1 bitwise single+MPI NP=2 incl. halonone control, ledger above, regress 19, NF).

- 2026-11-28T22:25:29-05:00 [loop] round 246 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_214633_246.log

- 2026-11-28T22:40:26-05:00 [loop] round 247 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_222549_247.log

- 2026-11-28T23:46:20-05:00 [loop] round 248 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_224046_248.log

- 2026-11-28T23:56:40-05:00 [loop] round 249 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_234641_249.log

- 2026-11-29 round 250 (this session): item 2 LAX residency — review-50 queue COMPLETED, all green:
  loop_pre_round.sh OK (g7_all.sh pid 121; GPU absent -> G7 stays BLOCKED).
  NF verified COMPLETE (r246/r247 logs): nf-lam-invwedge_lax-r1.log ITER 11 ratio 1.13 PASS;
  nf-lam-invwedge_lax-iter100-r2.log ITER 100 ratio 0.61 PASS + NOISEFLOOR OVERALL: PASS (K=10).
  Review step 3 (LAX periodic / MG-LAX strict G1): N/A — no invper_lax* / viscper_lax* / *_mg LAX cfgs exist in the repo.
  INDEX.md: added the 5 missing rows (g1-lamdev-r1, g1-lamhost-r1, ledger-lamdev-r1, ledger-lamhost-r1, g1-lam-regress-r1)
  + 2 NF rows (it11/it100); shas per QUEUE_STATUS (e4553e8f7d / 2e7dcb21fe / a760b07134). All logs + INDEX committed.
  Files for merge (review 50): CNEMOKokkosData.hpp/.cpp (ComputeMaxEigenvalue download flag), CNEMOKokkosStages/Centered,
  CNEMOEulerSolver.cpp (SetMax_Eigenvalue), HaloExchange N_GROUPS guard, check.sh EXPECT keys — code shas e4553e8f7d (dev code),
  2e7dcb21fe (r2 MPI runs), a760b07134 (regress+NF runs).
READY FOR REVIEW: MERGE: item2-lambda — G1 bitwise single+MPI NP=2 (halonone control FAILs as required), ledger DtoH 2.184e+05 -> 1.175e+04 B/iter (MaxEigenvalue DtoH 2.066e+05 B removed), regress 19/19 bitwise, NF ratios 1.13/0.61 (NOISEFLOOR OVERALL PASS); files: CNEMOKokkosData.hpp/.cpp, CNEMOKokkosStages/Centered, CNEMOEulerSolver.cpp, HaloExchange N_GROUPS guard, check.sh EXPECT keys (code shas e4553e8f7d / 2e7dcb21fe / a760b07134)

- 2026-11-29T00:28:48-05:00 [loop] round 250 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_235700_250.log

- 2026-11-29 round 251 (this session): review 51 says item2-lambda MERGED (c2c14b8) — item 2 marked done above.
  New task (review 51 "Agent: do next"): baseline ledger for 2(a)-force (device force/heat-flux integration),
  then HEAVY request. loop_pre_round.sh OK (g7_all.sh pid 122 relaunched; GPU absent -> G7 stays BLOCKED).
  Running: BIN=strict REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_forceledger SU2_KOKKOS_LEDGER=1 check.sh super_cat
  -> validation_logs/2026-11-29_2a-force/ledger-force-base-super_cat-r1.log + INDEX row.

- 2026-11-29T00:42:59-05:00 [loop] round 251 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_002908_251.log

- 2026-11-29T00:49:35-05:00 [loop] round 252 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_004319_252.log

- 2026-11-29 round 253 (this session): review 51 queue finalized.
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 122; GPU absent -> G7 stays BLOCKED).
  Step 1: 2(a)-force baseline ledger (r251 run, verified/finalized now): super_cat strict OVERALL PASS bitwise (max|dres|=0.00e+00, maxfield=0.00e+00),
  log validation_logs/2026-11-29_2a-force/ledger-force-base-super_cat-r1.log; steady iteration 9: HtoD 0.000e+00 B, DtoH 1.805e+05 B
  (BC 1.360e+02 B; sync Primitive+secondaries 3.940e+02 B; sync boundary Primitive + viscous-wall gradient/transport 1.800e+05 B dominant)
  = baseline for device force/heat-flux integration (2(a) + 6b.b outputs). INDEX row added; log+INDEX+progress committed this round.
  Step 2: HEAVY review request (loop writes REVIEW_REQUEST from the READY line below).
READY FOR REVIEW: HEAVY: 2(a)-force: device force/heat-flux integration, baseline ledger in validation_logs/2026-11-29_2a-force/ledger-force-base-super_cat-r1.log

- 2026-11-29T01:56:04-05:00 [loop] round 253 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_004955_253.log

- 2026-11-29 round 254 (this session): review 52 dev code (e67af44) 2(a)-force device wall quantities — build + gate (Agent-do-next 1).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 121; GPU absent -> G7 stays BLOCKED, queue self-manages).
  Step 1: build strict + serial via `.bld_wallf_r254.sh` (CSolver.hpp / CFVMFlowSolverBase.inl changed -> long rebuild):
    -> validation_logs/2026-11-29_2a-force/build-wallf-strict-r1.log, build-wallf-serial-r1.log.
  Gate script cmp_outputs.py + check.sh wallf EXPECT keys verified present (e67af44).
  Next: G1 + cmp_outputs super_cat (RUN_TAG=_wallf EXTRA_CFG FX) -> g1-wallf-super_cat-r1.log.

- 2026-11-29T02:07:09-05:00 [loop] round 254 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_015625_254.log

- 2026-11-29T02:15:37-05:00 [loop] round 255 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_020730_255.log

- 2026-11-29T02:30:02-05:00 [loop] round 256 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_021557_256.log

- 2026-11-29 round 257 (this session): review-52 step 2 in progress. State check: r1 (G1 PASS bitwise,
  CMP FAIL: old cmp_outputs.py names + soln_surface.csv header-only due to base super_cat.cfg MARKER_PLOTTING=NONE),
  r2 (mesh link broken: check.sh ln -sf glob on unset MESH_DIR -> literal "*.su2" symlink; MESH_DIR now exported by r3 script).
  cmp_outputs.py name list verified (convergence.dat/convergence.csv/history.csv + soln_surface.csv/surface_flow.csv).
  Running: .r2_wallf_super_cat.sh (G1 + cmp_outputs super_cat, FX + MARKER_PLOTTING=(Wall)) -> g1-wallf-super_cat-r3.log.
  Next: if PASS+PASS add INDEX row + progress entry; queue step 3 = partial_cat + axi_visccone (RUN_TAG=_wallf).
  STEP 2 DONE (GREEN): .r2_wallf_super_cat.sh run -> g1-wallf-super_cat-r3.log:
    G1 strict super_cat_wallf PASS bitwise (max|dres|=0.00e+00, maxfield=0.00e+00);
    cmp_outputs.py: convergence.dat PASS (0 cells differ, 24 cols x 11 rows), soln_surface.csv PASS (0 cells differ, 12 cols x 370 rows), CMP_OUTPUTS OVERALL: PASS;
    device stage lines in YES log: "wall force/heat flux/traction (2(a)-force): device, 370 wall vertices" + "boundary sync ... 368 pressure-only (2(a) step 2)" + "device-resident state (Step 6): ON".
    Root causes fixed: cmp_outputs.py filename list (r256) + FX now includes MARKER_PLOTTING=(Wall) (base super_cat.cfg has MARKER_PLOTTING=NONE) + MESH_DIR exported (r2 mesh-link failure was unexpanded glob -> literal "*.su2" symlink).
    Logs + 4 case files + INDEX row committed (63bc82340c).
  NEXT (queue step 3): RUN_TAG=_wallf EXTRA_CFG="$FX(+MARKER_PLOTTING=(Wall))" check.sh partial_cat + cmp_outputs -> g1-wallf-partial_cat-r1.log; same for axi_visccone -> g1-wallf-axi_visccone-r1.log.

- 2026-11-29 round 258 (this session): review-52 step 3 (partial_cat + axi_visccone, RUN_TAG=_wallf).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 122; GPU absent -> G7 stays BLOCKED).
  Reused r257 super_cat script pattern (FX incl MARKER_PLOTTING=(Wall); MESH_DIR/RUN_DIR exported).
  Running now (background): .r2_wallf_partial_cat.sh -> g1-wallf-partial_cat-r1.log (G1 strict + cmp_outputs.py NO vs YES).
  Prepared .r2_wallf_axi_visccone.sh (same pattern) for the second step-3 case.
  NEXT: on partial_cat PASS+PASS -> run axi_visccone -> g1-wallf-axi_visccone-r1.log; then INDEX rows for both + progress entry;
  then queue step 4 (WALLFORCE_HOST control).
  STEP 3a DONE (GREEN): .r2_wallf_partial_cat.sh -> g1-wallf-partial_cat-r1.log:
    G1 strict partial_cat_wallf PASS bitwise (max|dres|=0.00e+00, maxfield=0.00e+00);
    cmp_outputs: convergence.dat PASS (0 cells differ, 24 cols x 11 rows), soln_surface.csv PASS (0 cells differ, 12 cols x 350 rows), CMP_OUTPUTS OVERALL: PASS; check.sh rc=0, cmp_outputs rc=0.
  Running (background): .r2_wallf_axi_visccone.sh -> g1-wallf-axi_visccone-r1.log.
  STEP 3b DONE (GREEN): .r2_wallf_axi_visccone.sh -> g1-wallf-axi_visccone-r1.log:
    G1 strict axi_visccone_wallf PASS bitwise (max|dres|=0.00e+00, maxfield=0.00e+00);
    cmp_outputs: convergence.dat PASS (0 cells differ, 24 cols x 11 rows), soln_surface.csv PASS (0 cells differ, 12 cols x 350 rows), CMP_OUTPUTS OVERALL: PASS; check.sh rc=0, cmp_outputs rc=0.
  STEP 3 COMPLETE (partial_cat + axi_visccone both GREEN, bitwise + CMP_OUTPUTS PASS).
  INDEX.md: added 2 rows (g1-wallf-partial_cat-r1, g1-wallf-axi_visccone-r1); both logs + INDEX committed this round.
  NEXT (queue step 4): control WALLFORCE_HOST — RUN_TAG=_wallfhost SU2_KOKKOS_NEMO_WALLFORCE_HOST=1 EXTRA_CFG="$FX" check.sh super_cat + cmp_outputs -> g1-wallfhost-super_cat-r1.log.

- 2026-11-29T03:30:06-05:00 [loop] round 258 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_024606_258.log

- 2026-11-29 round 259 (this session): review-52 step 4 (WALLFORCE_HOST control).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 121; GPU absent -> G7 stays BLOCKED).
  Script TestCases/kokkos_nemo/.r2_wallfhost_super_cat.sh (mirrors r257 pattern;
  BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_wallfhost SU2_KOKKOS_NEMO_WALLFORCE_HOST=1 EXTRA_CFG="$FX(MARKER_PLOTTING=(Wall))"
  check.sh super_cat + cmp_outputs.py chk_super_cat_wallfhost_NO/_YES) -> g1-wallfhost-super_cat-r1.log (running in background at session end).
  EXPECT key super_cat_wallfhost present in check.sh (expects host (SU2_KOKKOS_NEMO_WALLFORCE_HOST=1) + device-resident ON).
  NEXT: on PASS+PASS -> copy logs+case files, add INDEX row, progress entry, commit; then queue step 5 (MPI NP=2 _wallfnp2).
  STEP 4 DONE (GREEN): .r2_wallfhost_super_cat.sh -> g1-wallfhost-super_cat-r1.log:
    G1 strict super_cat_wallfhost PASS bitwise (OVERALL: PASS, max|dres|=0.00e+00, maxfield=0.00e+00);
    cmp_outputs: convergence.dat PASS (0 cells differ, 24 cols x 11 rows), soln_surface.csv PASS (0 cells differ, 12 cols x 350 rows), CMP_OUTPUTS OVERALL: PASS; check.sh rc=0, cmp_outputs rc=0.
    YES run stage lines: "wall force/heat flux/traction (2(a)-force): host (SU2_KOKKOS_NEMO_WALLFORCE_HOST=1)" + "boundary sync ... 0 pressure-only (2(a) step 2: full rows)" + "device-resident state (Step 6): ON".
    Logs + 4 case files + INDEX row committed.
  NEXT (queue step 5): MPI NP=2 — RUN_TAG=_wallfnp2 EXTRA_CFG="$FX(+MARKER_PLOTTING=(Wall))" check.sh super_cat + cmp_outputs chk_super_cat_wallfnp2_NO/_YES -> g1-wallfnp2-super_cat-r1.log (strict-mpi binary; if NP=2 differs also with WALLFORCE_HOST=1, use REF_NP=2).

- 2026-11-29 round 260 (this session): review-52 step 5 (MPI NP=2 _wallfnp2).
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 121; GPU absent -> G7 stays BLOCKED).
  strict-mpi binary (Nov 28) predates dev code e67af44 -> rebuilding build-kokkos-strict-mpi (ninja -j10, background).
  Script TestCases/kokkos_nemo/.r2_wallfnp2_super_cat.sh ready (NP=2 BIN=strict-mpi REF_MODE=HOST RES_TOL=0 FIELD_TOL=0
  RUN_TAG=_wallfnp2 EXTRA_CFG="$FX(MARKER_PLOTTING=(Wall))" check.sh super_cat + cmp_outputs chk_super_cat_wallfnp2_NO/_YES)
  -> validation_logs/2026-11-29_2a-force/g1-wallfnp2-super_cat-r1.log.
  NEXT: build rc=0 -> run script; on PASS+PASS copy logs+case files, INDEX row, progress, commit; then queue step 6 (ledger).

- 2026-11-29T03:53:49-05:00 [loop] round 260 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_034237_260.log

- 2026-11-29T04:41:45-05:00 [loop] round 261 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_035410_261.log

- 2026-11-29 round 262 (this session): review-52 step 5 (MPI NP=2 _wallfnp2). Review 53: continue queue unchanged; also says
  (a) move both step-5 scripts under TestCases/kokkos_nemo/, (b) never write REVIEW_REQUEST with an empty reason.
  Step 0: loop_pre_round.sh attempted — /tmp not writable (sandbox); used $TMPDIR. g7_all.sh relaunched per script; GPU still absent -> G7 BLOCKED.
  State: strict-mpi binary dated Nov 28 21:08 (predates dev code e67af44) -> REBUILD REQUIRED.
  Review 53 fix: moved .bld_wallfmpi_r1.sh from repo root -> TestCases/kokkos_nemo/ (was `cd $(dirname $0)` + relative
  ninja path, which breaks there). Rewrote it to resolve ROOT from its own location and use $ROOT for ninja/OUT.
  .r2_wallfnp2_super_cat.sh already under TestCases/kokkos_nemo/ (unchanged, verified contents OK: NP=2, REF_MODE=HOST,
  RES_TOL=0, FIELD_TOL=0, RUN_TAG=_wallfnp2, FX incl MARKER_PLOTTING=(Wall), cmp_outputs on chk_..._wallfnp2_NO/_YES).
  Building: bash TestCases/kokkos_nemo/.bld_wallfmpi_r1.sh (harness run_in_background, task b0bhnjh9r) ->
  validation_logs/2026-11-29_2a-force/build-wallf-strict-mpi-r1.log. NOTE: a `nohup ... &` launch earlier in this session was
  killed by sandbox teardown (empty nohup, no log) — the loop must ALWAYS use harness run_in_background for long builds.
  NEXT: build rc=0 -> run .r2_wallfnp2_super_cat.sh -> g1-wallfnp2-super_cat-r1.log; on PASS+PASS copy logs+case files, INDEX row,
  progress entry, commit; then queue step 6 (ledger).

- 2026-11-29T04:53:59-05:00 [loop] round 262 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_044206_262.log

- 2026-11-29 round 263 (this session): review-52 step 5 (MPI NP=2 _wallfnp2) — FINISHED GREEN.
  Step 0: loop_pre_round.sh OK (g7_all.sh relaunched pid 122; GPU absent -> G7 stays BLOCKED).
  State on entry: strict-mpi rebuild (r262 bg) had COMPLETED — build-wallf-strict-mpi-r1.log [94/94] Linking OK,
  binary Nov 29 04:47; .r2_wallfnp2_super_cat.sh (TestCases/kokkos_nemo/) already RAN at 04:51 -> g1-wallfnp2-super_cat-r1.log:
  G1 strict NP=2 super_cat_wallfnp2 PASS bitwise (OVERALL: PASS, max|dres|=0.00e+00, maxfield=0.00e+00);
  cmp_outputs: convergence.dat PASS (24x11, 0 cells differ), soln_surface.csv PASS (12x350, 0 cells differ), CMP_OUTPUTS OVERALL: PASS;
  check.sh rc=0, cmp_outputs rc=0. YES stage line: "wall force/heat flux/traction (2(a)-force): device, 179 wall vertices" + device-resident ON.
  This round: copied chk_super_cat_wallfnp2_{NO,YES} log.txt + soln_surface.csv -> g1-wallfnp2-super_cat-r1__super_cat_{NO,YES}.{log,soln_surface.csv};
  INDEX.md row added; committed (step 5 complete).
  NEXT (queue step 6): ledger — RUN_TAG=_wallf SU2_KOKKOS_LEDGER=1 check.sh super_cat, grep KOKKOS_NEMO_LEDGER -> validation_logs/2026-11-29_2a-force/ledger-wallf-super_cat-r1.log; compare steady-iter DtoH vs baseline 1.805e+05 B; then step 7 (regress + NF).

- 2026-11-29T05:02:43-05:00 [loop] round 263 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_045419_263.log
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
