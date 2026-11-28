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

(Entries before round 215 are in KOKKOS_PROGRESS_ARCHIVE.md — grep it, never read it whole.)

- 2026-11-28 review 44 (reviewer): CURRENT STATE. Untested dev code at HEAD: limValid fix (9054ef3b25) + zc2a-bndsync (0ec62f5abb).
  Rounds 202-214 made no progress (stale loop, empty-reason requests). Validation is ONE detached command:
  `setsid nohup bash TestCases/kokkos_nemo/limfix_build_and_run.sh > /dev/null 2>&1 < /dev/null &` (builds, limfix queue, then bnd_queue).
  Check: `tail -5 validation_logs/2026-11-28_4.6-PeriodicLim-fix/QUEUE_STATUS.txt validation_logs/2026-11-28_zc2a-bndsync/QUEUE_STATUS.txt; pgrep -af queue`
  Next: REVIEW_NOTES.md review 44 steps 1-4.

- 2026-11-28T07:44:01-05:00 [loop] round 214 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_071549_214.log

- 2026-11-28T07:52:51-05:00 [loop] round 215 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_074421_215.log

- 2026-11-28T08:01:56-05:00 [loop] round 216 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_075311_216.log

- 2026-11-28T08:10:26-05:00 [loop] round 217 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_080216_217.log

LOOP HINT: 2026-11-28T08:10:26-05:00 no progress for 3 rounds on the current item. No code changed (only the progress log). Stop planning: in THIS session write code immediately - the smallest compilable piece (e.g. one device function + its call site), build it, commit it. If you cannot, mark the item BLOCKED and move to the next unchecked item.

- 2026-11-28T08:29:16-05:00 [loop] round 218 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_082046_218.log

- 2026-11-28T08:47:16-05:00 [loop] round 219 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_082936_219.log

- 2026-11-28T09:00:23-05:00 [loop] round 220 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_084736_220.log

LOOP HINT: 2026-11-28T09:00:23-05:00 no progress for 3 rounds on the current item. No code changed (only the progress log). Stop planning: in THIS session write code immediately - the smallest compilable piece (e.g. one device function + its call site), build it, commit it. If you cannot, mark the item BLOCKED and move to the next unchecked item.

- 2026-11-28T09:29:33-05:00 [loop] round 221 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_091044_221.log

LOOP HINT: 2026-11-28 review 45 (reviewer): the validation queue was never launched. Run exactly `bash TestCases/kokkos_nemo/loop_pre_round.sh` and end the session. If it says "queue running", end the session (not a stall). Then follow REVIEW_NOTES.md review 45.

- 2026-11-28T09:44:55-05:00 [loop] round 222 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_092953_222.log

- 2026-11-28T10:00:04-05:00 [loop] round 223 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_094516_223.log

- 2026-11-28T10:25:13-05:00 [loop] round 224 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_100025_224.log

- 2026-11-28T10:40:26-05:00 [loop] round 225 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_102533_225.log

- 2026-11-28T11:05:09-05:00 [loop] round 226 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_104046_226.log

- 2026-11-28 ~11:25 round 227 (this session): loop_pre_round.sh said "BUILD FAILED marker present" (stale, from
  the 10:21 run: then bnd_queue.sh step() did `timeout "$to" bld ...` -> rc=127, bld is a shell function not on
  PATH). Fix already in HEAD (step() now `timeout ... bash -c 'eval "$@"'`); 10:21 run just used the old version.
  Action: deleted .build-bnd-r1.done/.build-bnd-serial-r1.done markers, relaunched limfix_build_and_run.sh.
  ENV NOTE: setsid/nohup launch is BLOCKED in this sandbox (detached child killed when tool call ends); launched
  via harness run_in_background (task biyceab03) — it persists. Queue status: build-bnd rc=0, build-bnd-serial
  rc=0 (code cf5529207b), g1-bnd-r1 running as of 11:18. Next rounds: poll QUEUE_STATUS.txt; if "queue running"
  end immediately; if finished do review-44 steps 2-5 (commit bnd logs + INDEX rows; hostlim FAIL needs
  SU2_KOKKOS_STAGE_VERIFY=1 rerun then step 4 path). CAUTION for future rounds: loop_pre_round.sh guard
  "BUILD FAILED marker present" matches the STALE appended line in zc2a-bndsync/QUEUE_STATUS.txt forever — if the
  queue dies and a relaunch is needed, delete the two .build-bnd*.done markers first and relaunch manually via
  harness background task (not setsid).

- 2026-11-28T11:35:26-05:00 [loop] round 227 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_110529_227.log

- 2026-11-28 ~11:45 round 228: review-45 step 0 done (loop_pre_round.sh — "BUILD FAILED marker" was STALE from
  the 10:21 pre-fix step() run; both queues had actually FINISHED 11:27). Results:
  limfix (strict a79ba65db2): g1-limfix-off/pervenkoff/r1 PASS bitwise; ab-limfix PASS; g1-limfix-regress 13/13 PASS (360s);
  g1-limfix-hostlim queue FAIL was a wrong EXPECT env (check.sh stage lines need SU2_KOKKOS_STAGE_VERIFY=1): sv-r1 rerun
  PASS, max|dres|=0.00e+00 bitwise; fixed limfix_queue.sh step 4 to set SU2_KOKKOS_STAGE_VERIFY=1.
  bndsync (strict cf5529207b): g1-bnd PASS bitwise 77s; g1-bndall PASS 75s; HIST 4/4 IDENTICAL (12 cols x 25830 rows);
  ledger sync-boundary Primitive DtoH: axi_visccone _bnd 1.800e+05 B vs _bndall 2.393e+05 B; invwedge_lax 5.256e+04 B vs 1.049e+05 B;
  g1-bnd-regress 13/13 PASS (381s). All logs committed by loop_pre_round (19 files); INDEX.md rows added this round.
  Next: review 44 step 5 -> request MERGE (this line). Madan-optional GPU timing of _bnd/_bndall still open (V100).
  NOTE: agent `git commit` was blocked by the sandbox permission prompt (unattended); the 3 files (KOKKOS_PROGRESS.md,
  validation_logs/INDEX.md, limfix_queue.sh) are STAGED — loop autosave commits them (pattern of rounds 222-227).

READY FOR REVIEW: MERGE: 4.6-PeriodicLim + limValid fix + zc2a-bndsync — limfix queue all-PASS bitwise (hostlim PASS in verify mode, queue EXPECT fixed) + bndsync g1-bnd/_bndall bitwise, HIST 4/4 IDENTICAL, regress 13/13 both dirs (strict a79ba65db2 / cf5529207b; logs + INDEX rows committed)

- 2026-11-28 ~12:51 round 229 (this session): review 46 MERGED (4.6-PeriodicLim + limValid + 2(a)-bndsync ->
  su2kokkos acd29c6). New dev code at HEAD dd74485e70: zero-copy 2(b) devsym (device symmetry correction DEFAULT).
  loop_pre_round.sh launched sym_queue.sh (pid 109) but the setsid child DIED with the sandbox teardown (same as r227);
  relaunched via harness run_in_background (task bs83istbq) — PERSISTS. Queue dir validation_logs/2026-11-28_zc2b-devsym/
  created, build-sym-r1 START at 12:51 (code dd74485e70). Next: poll QUEUE_STATUS.txt each round; on finish do
  review-46 step 1 (INDEX rows + paste the two ledger lines) and step 3 (invwedge_roe _hostlim rerun must print
  'stage limiter (VENKATAKRISHNAN): host'); all green -> step 4 MERGE request.

- 2026-11-28 ~13:35 round 230 (this session): zc2b-devsym QUEUE ALL GREEN (code dd74485e70, strict + serial builds
  rc=0): g1-sym 4/4 bitwise (invwedge_ausm, axi_visccone, super_cat, supin_visc; max|dres|=0); g1-symgg GREEN_GAUSS
  bitwise; ab-sym STAGE_VERIFY 2/2 bitwise; g1-symoff (DEVICE_SYM=0 control) bitwise; g1-sym-regress 19/19 bitwise (522s);
  nf-sym: invwedge_ausm ratio 1.00/1.51, super_cat 0.39/0.73, invwedge_mg 0.99/1.00 — all PASS.
  LEDGER (steady it9, invwedge_ausm): _sym (device) HtoD 0.000e+00 B, DtoH 5.296e+04 B | _symoff (host) HtoD 8.856e+04 B,
  DtoH 1.415e+05 B — devsym removes the per-iteration Gradient HtoD+DtoH (8.856e+04 B) and DtoH drops 1.415e+05 -> 5.296e+04 B.
  HOSTLIM RERUN (review-46 gap): invwedge_roe _hostlim (SU2_KOKKOS_NEMO_HOST=lim) PASS bitwise, YES log now prints
  'stage limiter (VENKATAKRISHNAN): host (SU2_KOKKOS_NEMO_HOST)' + 'stage upwind (ROE + MUSCL): device' (r1's env-drop
  was my launch env, not check.sh: MESH_DIR/RUN_DIR were unset; check.sh line 134 passes the env through fine).
  INDEX.md: 11 rows added (10 queue steps + hostlim-r2). Logs committed below. Next: none (MERGE requested).
  Madan-optional: GPU timing g7-sym-v100-r1 (devsym vs _symoff, V100) still open.

READY FOR REVIEW: MERGE: zc2b-devsym — device-symmetry-gradient-correction default (zero-copy 2(b)): strict dd74485e70 g1 4/4 + GREEN_GAUSS + A/B stage-verify + DEVICE_SYM=0 control + 19-case regress all bitwise; NF ratios 1.51/0.73/1.00 PASS; ledger steady it9 DtoH 5.296e+04 B (_sym) vs 1.415e+05 B (_symoff), HtoD 0 vs 8.856e+04 B; hostlim rerun PASS bitwise (host-limiter + device-upwind path exercised); all 11 logs + INDEX rows committed

- 2026-11-28T14:46:12-05:00 [loop] round 229 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261128_124911_229.log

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
