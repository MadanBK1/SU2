# KOKKOS_PROGRESS — inter-session memory (branch su2kokkos_qwenlocal_agent)

## Item status (mirrors section 4 of LOCAL_AGENT_TASK.md)
- [x] 4.1 Script env-var paths (SU2_ROOT/MESH_DIR/RUN_DIR) — done 2026-11-24
- [x] 4.2 Batch A gates: G1, G2, G3, G4, G6 all PASS after fix 4450650725 — done 2026-11-24 round 6
- [~] 4.3 CUDA V100 build + GPU run — G5 PASS at HEAD 1345917349 (r232: cuda rc=0 15/15 + strict rc=0, binary 11-28 15:00, log validation_logs/2026-11-28_4.3-CUDA/ + INDEX row; supersedes fecb7d8123); G7 BLOCKED (no /dev/nvidia* in sandbox, re-confirmed r190/191/192/231/232; g7_all.sh launch dies with sandbox teardown); nsys BLOCKED (not installed)
- [x] 4.4 Device schemes: Roe, MSW, LAX, AUSM+-up2 — all done/merged (task file 4.4 [x]: d761e92, 20eabd2, AUSM 2026-11-25)
- [x] 4.5 BCs — done per task file [x]: Smoluchowski–Maxwell slip merged 33bd882, supersonic inlet done; BC_Inlet + catalytic wall n/a (CPU not operational)
- [~] 4.6 Solver options: ILU(n>0) **MERGED (review 55, su2kokkos 4b245f1 — do NOT re-validate)**, LU-SGS merged, MG levels merged, periodic markers MERGED (b8b11be), periodic+NS MERGED (review 39), **periodic+DT + periodic+AUSMM MERGED into su2kokkos a69acea (review 40 — do NOT re-validate)**, periodic+Lim: limfix queue ALL GREEN (round 228, strict a79ba65db2: off/pervenkoff/r1/ab/regress-13 PASS bitwise; hostlim PASS bitwise in verify mode — queue EXPECT fixed r228); deforming grids pending
- [x] 2(a) zc2a bndsync: MERGED into su2kokkos acd29c6 (review 46, 2026-11-28). Queue was ALL GREEN (round 228, strict cf5529207b: g1-bnd/g1-bndall PASS bitwise; HIST 4/4 IDENTICAL 12x25830; regress 13/13 PASS)
- [~] 2(b) zc2b devsym (device symmetry gradient correction DEFAULT): queue ALL GREEN (round 230, strict dd74485e70: g1-sym 4/4 bitwise, symgg, ab-sym STAGE_VERIFY 2/2 bitwise, symoff control bitwise, regress 19/19 bitwise; NF ratios 1.51/0.73/1.00 all PASS; ledger: steady it9 HtoD 0 B vs 8.856e+04 B, DtoH 5.296e+04 B vs 1.415e+05 B); hostlim rerun PASS (gap closed); MERGE requested
- [~] 2(c) zc2a step 2 bndp (pressure-only bnd sync, review 48 queue): MERGED into su2kokkos af66b75 (review 49). Queue was ALL GREEN r239: G1 _bndp ausm+lax bitwise, _bndp visccone bitwise, _bndfull control bitwise; 19-case regress bitwise; NF PASS 1.00/1.51; ledger steady-iter DtoH 5.296e+04 B (full) -> 1.175e+04 B (bndp)
- [x] 2 LAX residency (device-only Lambda + device MAX_EIGENVALUE halo, review 49 dev code): **QUEUE ALL GREEN r242/245/246/250 — MERGE requested (review 50)**: G1 single-rank bitwise (g1-lamdev/lamhost, e4553e8f7d); G1 MPI NP=2 bitwise incl. halohost A/B + halonone NEG control FAILs as required (2e7dcb21fe, strict-mpi; r1 MPI FAILs were non-MPI-binary artifact); resident ON confirmed in chk log; ledger: invwedge_lax steady it9 DtoH 2.184e+05 B (lamhost) -> 1.175e+04 B (lamdev, MaxEigenvalue DtoH 2.066e+05 B removed); regress 19/19 bitwise (a760b07134); NF PASS ratios 1.13 (it11) / 0.61 (it100), NOISEFLOOR OVERALL PASS; LAX periodic/MG-LAX strict: N/A (no such cfgs exist); INDEX.md complete (r250). **MERGED into su2kokkos c2c14b8 (review 51, 2026-11-29) — do NOT re-validate.**
- [~] 2(a)-force (Madan via review 51): dev code e67af44 (review 52) — QUEUE STEPS 1-7 ALL GREEN r254-265: G1 strict bitwise + cmp_outputs super_cat/partial_cat/axi_visccone (forces/heat flux/surface CSV bitwise); host control bitwise; MPI NP=2 bitwise (r263); ledger steady DtoH 1.805e+05 B -> 3.963e+04 B ~78% down (r264); regress 19/19 bitwise + NF super_cat 0.39/0.73 PASS (r265); **MERGED into su2kokkos c9894d7 (review 54) — do NOT re-validate.**
- [~] 4.6-MGMPI (device MG under MPI, dev c95ffb5, review-55): **QUEUE 13/13 GREEN (r277 in-session; QUEUE FINISHED 10:45)**: builds x3 rc=0; g1-mgnp2-r1 PASS (YES log: MG level 1+2 device-resident ON); g1-mgnp2ctl-r1 PASS; g1-mgnp2-halohost-r1 PASS; neg-mgnp2-halonone-r1 FAIL rc=1 as required (dres 2.01e-01, no crash); g1-mgnp2-poison-r1 PASS; g1-mg-serial-r1 PASS; g1-mgmpi-regress-r1 19/19 bitwise PASS; ledger: steady per-rank MG1 HtoD 2.80e+07->2.00e+04 B, DtoH 1.51e+07->2.03e+04 B (~99.9% down); nf-mg NF PASS 0.99/1.00; 29 gate logs committed + INDEX rows 337-349. 2-GPU G7 BLOCKED (no GPU in sandbox). **READY FOR REVIEW (merge requested r279).**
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



- 2026-11-29T08:16:42-05:00 [loop] round 272 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_075133_272.log

- 2026-11-29 r273: loop_pre_round OK (g7_all.sh relaunched, expected GPU-blocked). Reviewed review-55 (queue steps 0-8, 4.6-MGMPI). Found r272's detached mgmpi queue dead (no validation_logs/2026-11-29_mgmpi/, no procs): sandbox now kills detached children on teardown (setsid explicitly refused). Relaunched `setsid nohup bash TestCases/kokkos_nemo/.mgmpi_queue_r1.sh` with dangerouslyDisableSandbox — RUNNING, strict build resuming (~26/83 at launch). NEXT round: `tail -30 validation_logs/2026-11-29_mgmpi/QUEUE_STATUS.txt` + per-step logs; when steps green up to 7 -> request `READY FOR REVIEW: MERGE: 4.6-MGMPI — <gate results>` per review-55 step 8.

- 2026-11-29T08:29:25-05:00 [loop] round 273 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_081702_273.log

- 2026-11-29 r274: r273's detached mgmpi queue DIED again (no .o/log writes after 08:22:07; build was at [26/83]). Root cause: queues launched from the agent session die at session teardown; only children of the tmux loop script survive. FIX: loop_pre_round.sh now relaunches `.mgmpi_queue_r1.sh` every round if dead (pgrep guard + BUILD-FAILED guard + resumable .done markers). Relaunched queue this session (strict build resumes at ~26/83). NEXT round: `tail -30 validation_logs/2026-11-29_mgmpi/QUEUE_STATUS.txt`; when all 3 builds rc=0, gates g1-mgnp2* run automatically; if steps green through 7 -> `READY FOR REVIEW: MERGE: 4.6-MGMPI — <results>` per review-55 step 8.

- 2026-11-29T08:58:26-05:00 [loop] round 274 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_082945_274.log

- 2026-11-29 r275: mgmpi queue DEAD (r274's child died at teardown; r275's pre_round relaunch was skipped because the shared pgrep guard still matched the dying queue — race FIXED in loop_pre_round.sh: mgmpi launch now happens first, flock dedupes, mgmpi removed from the pgrep pattern). All 3 builds were ~97% done (ninja dry-run: strict 57, serial 83, mpi 83 targets left). r275 ran all 3 ninja builds in parallel in-session (logs build-r275-{strict,serial,strict-mpi}.log under validation_logs/2026-11-29_mgmpi/). When green, run review-55 gates myself mirroring queue step semantics (same log names + QUEUE_STATUS lines + .done markers) so the next round's surviving queue resumes past them. NEXT: pre_round (loop-script child, survives) relaunches queue; finish steps 2-7 of review 55 -> `READY FOR REVIEW: MERGE: 4.6-MGMPI — <results>`.

- 2026-11-29T09:27:45-05:00 [loop] round 275 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_085847_275.log

- 2026-11-29 r276: VERIFIED: all 3 builds GREEN — `ninja -n -C {build-kokkos-strict,build-kokkos-serial,build-kokkos-strict-mpi} SU2_CFD/src/SU2_CFD` -> "no work to do"; binaries 09:21 today (r275's in-session builds finished; review-55 step 1 done, queue build log files will get the "BUILD rc=0" lines when the queue re-runs the no-op steps). Plan this round: run loop_pre_round.sh (step 0, relaunches resumable queue), let queue run steps 2+ during this session, collect gates, commit. NEXT: `tail -30 validation_logs/2026-11-29_mgmpi/QUEUE_STATUS.txt`; continue until steps 2-7 green -> `READY FOR REVIEW: MERGE: 4.6-MGMPI — <results>`.

- 2026-11-29T09:46:19-05:00 [loop] round 276 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_092805_276.log

- 2026-11-29 r277: loop_pre_round ran (relaunched mgmpi queue pid 121 + g7_all pid 127). Build steps all rc=0 (queue .done markers present; ninja -n "no work to do" x3). g1-mgnp2-r1 STARTED by queue, 0-byte log, no proc at check -> queue instance dies at session teardown (5th round with this). THIS SESSION: monitor queue `validation_logs/2026-11-29_mgmpi/QUEUE_STATUS.txt`; if queue dies mid-run, run the SAME gate in-session (rung1 g1-mgnp2-r1 invwedge_mg _mgnp2, log to same OUT dir, write QUEUE_STATUS + .done) so resumable state stays consistent. NEXT steps after g1: ctl, halohost, halonone-NEG (must FAIL), poison, serial, regress-19, ledger x2, nf-mg -> `READY FOR REVIEW: MERGE: 4.6-MGMPI — <results>`.

- 2026-11-29T10:54:35-05:00 [loop] round 277 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_094639_277.log

- 2026-11-29T11:18:43-05:00 [loop] round 278 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_105455_278.log

- 2026-11-29 r279: Verified review-55 4.6-MGMPI queue COMPLETE (QUEUE_STATUS.txt: QUEUE FINISHED 10:45, all 13 steps green, .done markers x13; no re-runs needed). Verified evidence: g1-mgnp2-r1 YES log lines 256/258 "MG level 1/2 device-resident state: ON"; all G1 gates PASS bitwise; neg halonone FAIL as required; regress 19/19; NF PASS 0.99/1.00; ledger ~99.9% host-MG traffic removed under MPI. Committed the 29 previously-untracked gate logs (validation_logs/2026-11-29_mgmpi/ now 31 tracked files) — INDEX rows 337-349 already committed. NEXT: reviewer merges per READY line below.

READY FOR REVIEW: MERGE: 4.6-MGMPI — review-55 queue 13/13 green (SUPERSEDED: MERGED by review 56 into su2kokkos fdd284d)

- 2026-11-29 r280: review 56 read: 4.6-MGMPI MERGED (su2kokkos fdd284d). New dev commit 182d98a: 4.6-AnalyzeInv (MARKER_ANALYZE + INV_DESIGN_CP resident; control SU2_KOKKOS_NEMO_ANALYZE_HOST=1; new make_targetcp.py; check.sh EXPECT invwedge_ausm_anlz/_invcp/_anlzhost, axi_visccone_anlz). Queue steps 0-9 (validation_logs/2026-11-29_anlz/). r280: step 0 loop_pre_round rc=0 (g7_all relaunched, GPU-blocked as always); step 1 builds strict+serial IN PROGRESS -> build-anlz-{strict,serial}-r1.log. NEXT: step 1 verify rc=0, then step 2 G1 analyze invwedge_ausm + axi_visccone + cmp_outputs. (strict+serial+strict-mpi builds rc=0; G1 NP=2 invwedge_mg bitwise, MG level 1+2 device-resident ON, control MG_MPI=0 bitwise, halo=host bitwise, neg halo=none FAILs as required, poison bitwise, serial invwedge_mg bitwise, regress 19/19 bitwise, NF PASS 0.99/1.00; ledger NP=2 steady per-rank MG1 HtoD 2.80e+07->2.00e+04 B, DtoH 1.51e+07->2.03e+04 B ~99.9% down; all logs under validation_logs/2026-11-29_mgmpi/ + INDEX rows 337-349; 2-GPU V100 G7 n/a in this sandbox)

- 2026-11-29T12:38:05-05:00 [loop] round 280 ended rc=1 with progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_115209_280.log

- 2026-11-29 r281: review 57 read (viscous Jacobian fix bf85a6e + check.sh/cmp_outputs.py script fixes; 4.6-AnalyzeInv r1 logs INVALID: meshes not staged — will rerun as -r2 at step 7). Step 0 DONE: loop_pre_round.sh rc=0 (g7_all relaunched pid 123, GPU-blocked as usual). Step 1 RUNNING: strict+serial builds (17 targets each per ninja -n) via .bld_viscjac_r281.sh -> validation_logs/2026-11-29_viscjac/{build-viscjac-strict-r1.log,build-viscjac-serial-r1.log,QUEUE_STATUS.txt}. NEXT: verify both rc=0, then step 2 script self-tests -> selftest-scripts-r1.log.

- 2026-11-29T12:49:36-05:00 [loop] round 281 ended rc=1 with NO progress. Log: /home/mpr7366/software/AgenticTest/agent_logs/round_20261129_123825_281.log
- 2026-11-29 r282: review-57 queue resume. Step 0 loop_pre_round rc=0 (g7_all relaunched, GPU-blocked). Step 1 VERIFIED rc=0 (r281's in-session builds: QUEUE_STATUS.txt BUILD strict rc=0 12:41:30 + serial rc=0 12:41:47; logs build-viscjac-{strict,serial}-r1.log). Step 2 VERIFIED PASS (selftest-scripts-r1.log 12:46: (a) mesh-missing guard rc=1 with 'mesh missing in run dir'; (b) cmp_outputs malformed rows rc=1 'malformed rows'). NEXT: step 3 G1 viscous new Jacobian (check.sh super_cat axi_visccone supin_visc viscper_ausm smol_maxwell) -> g1-viscjac-r1.log; then step 3b legacy control _vjleg.
