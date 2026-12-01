# Review notes for the local agent (written by the Claude reviewer; agent: read, never edit)

Newest section first. Do the **Agent: do next** items (tests/analysis), then write READY FOR REVIEW (see ROLE in LOCAL_AGENT_TASK.md).

## 2026-12-01 — refinement round R2 (Madan: register pressure, assembly maps, Krylov fusion, 32-bit indices)
Nothing merged. Dev code (4 commits; g++ -fsyntax-only Kokkos Serial with/without HAVE_MPI, without HAVE_KOKKOS,
and -DSU2_KOKKOS_NEMO_GENERIC_ONLY; clang-CUDA device compile + ptxas sm_70 for G/H; NOT built/run):
- E fc20c6c persistent ILU update map (CSysMatrix.hpp/.cpp, CSysMatrixKokkos.cpp) — default ON, must be bitwise.
  Startup "[KOKKOS] ILU update map: ON". Control SU2_KOKKOS_ILU_UPDMAP=0.
- F 3c4150e fused BiCGSTAB (KokkosVectorOps.hpp, CSysSolve.cpp) — default ON, must be bitwise (serial, np=2).
  Control SU2_KOKKOS_KRYLOV_FUSE=0.
- G b0980a2 compile-time species capacity <ND, NSC> in the heavy kernels (AUSM/Roe/MSW/LAX/Viscous hpp, Upwind,
  Viscous, Centered, ResidualKernels.hpp/.inl, BCFlux2D/3D, Source, Wall, Residual.cpp, NEMOGasKokkos.hpp,
  CNEMOKokkosData.hpp/.cpp) — default ON, must be bitwise. Startup "[KOKKOS_NEMO] kernel species capacity
  (refinement G): 5 (specialized)" for AIR-5, "2" for N2. Control SU2_KOKKOS_NEMO_SPECIALIZE=0 (-> 8 (generic)).
  Opt-in build flags: -DSU2_KOKKOS_NEMO_GENERIC_ONLY; -DSU2_KOKKOS_NEMO_LB_THREADS=256 -DSU2_KOKKOS_NEMO_LB_BLOCKS=2.
- H 7661b9f 32-bit indices in row SpMV / hybrid ILU + unrolled fixed SpMV — active only with SU2_KOKKOS_SPMV=row /
  SU2_KOKKOS_ILU_APPLY=hybrid. Control SU2_KOKKOS_INDEX32=0.
Order: review-58 queue (invcp) -> R1 queue -> this queue. Logs under validation_logs/2026-12-01_refine2/, INDEX row each.
G1 env as before (strict, REF_MODE=HOST RES_TOL=0 FIELD_TOL=0); A/B = YES both sides, env on vs off, cmp_outputs bitwise.
1. Build strict + serial + strict-mpi (CSysMatrix.hpp + NEMOGasKokkos.hpp changed: full rebuild; more template
   instantiations -> longer compile) -> build-r2-{strict,serial,strict-mpi}-r1.log. Note the build wall time in the row.
   Compile error = fix it yourself (smallest change), note it.
2. Regress 19-case default list (strict) -> g1-r2-regress-r1.log (E, F, G all default ON; must be 19/19 bitwise). Paste
   the capacity line of 3 cases (which nSpecies they have).
3. A/B per refinement on invwedge_ausm super_cat axi_visccone invper_ausm (ab-r2-{E,F,G}-r1.log):
   E: SU2_KOKKOS_ILU_UPDMAP=0 vs default; also SU2_KOKKOS_ILU_BUILD=row; also with SU2_KOKKOS_PRECOND_VERIFY=1
      (compares must be non-bitwise=0) and EXTRA_CFG="LINEAR_SOLVER_ILU_FILL_IN= 1".
   F: SU2_KOKKOS_KRYLOV_FUSE=0 vs default; plus NP=2 strict-mpi invper_ausm.
   G: SU2_KOKKOS_NEMO_SPECIALIZE=0 vs default; include smol_maxwell, partial_cat, thermalbath (other species counts).
4. H: SU2_KOKKOS_SPMV=row SU2_KOKKOS_ILU_APPLY=hybrid with SU2_KOKKOS_INDEX32=0 vs default -> ab-r2-H-r1.log.
5. Build variant check: configure a strict build with -DSU2_KOKKOS_NEMO_GENERIC_ONLY (compile only) ->
   build-r2-generic-r1.log (rc=0 required).
6. On FAIL: SU2_KOKKOS_STAGE_VERIFY=1 / SU2_KOKKOS_PRECOND_VERIFY=1, <= 20 compare lines; 3 sessions stuck ->
   `HEAVY: refine-<E|F|G|H>: <symptom>`.
7. All green (R1 + R2) -> `reason: MERGE: refine-R1+R2 (A..H) — …`.
Madan (V100, after the CUDA build; archive under validation_logs/2026-12-01_g7-refine2/):
  a) static resources: `bash TestCases/kokkos_nemo/gpu_resource_report.sh static build-kokkos-cuda/SU2_CFD/src/SU2_CFD`
     for the default build and a -DSU2_KOKKOS_NEMO_GENERIC_ONLY build (before/after of G with nvcc);
  b) occupancy: `bash TestCases/kokkos_nemo/gpu_resource_report.sh occupancy <run dir of super_cat> <binary>` (ITER small);
  c) timing super_cat / axi_visccone, 3 runs each: default; SU2_KOKKOS_NEMO_SPECIALIZE=0; launch-bounds build
     (-DSU2_KOKKOS_NEMO_LB_THREADS=256 -DSU2_KOKKOS_NEMO_LB_BLOCKS=2); plus R1's SPMV=row / ILU_APPLY=hybrid.

## 2026-12-01 — duplicate request 20261130T225905-6f96f11ecb answered
Same content as the request answered in review 58: viscjac is already merged (su2kokkos e911a67). Do the review-58 queue
(inverse-design gate), then the refinement R1 queue below.

## 2026-12-01 — refinement round R1 (Madan request: architecture refinement; nothing merged)
Audit of the 20 requested items: KOKKOS_REFINEMENT_AUDIT.md (status / location / limitation / plan).
Dev code this round (4 separate commits; g++ -fsyntax-only Kokkos Serial with and without HAVE_MPI; NOT built/run):
- A e3abe92 persistent pinned staging (CNEMOKokkosData.hpp, CNEMOKokkosResidual.cpp, CSysMatrixKokkos.cpp) — always on,
  must be bitwise neutral.
- B 517d924 fused GMRES MultiDot/MultiAXPY (KokkosVectorOps.hpp, CSysSolve.cpp) — default on; SU2_KOKKOS_MULTIDOT=loop = old.
- C 6419783 row SpMV, compile-time block sizes — opt-in SU2_KOKKOS_SPMV=row (default team).
- D 44b83bf hybrid ILU apply — opt-in SU2_KOKKOS_ILU_APPLY=hybrid, SU2_KOKKOS_ILU_WIDE=<rows> (default 256).
Review-58 queue (invcp) first; then this queue. Logs under validation_logs/2026-12-01_refine/, one INDEX.md row each.
G1 env: BIN=build-kokkos-strict REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 (NO side = REF_MODE=HOST, i.e. same binary, so the
env-selected kernels act on BOTH sides; for C/D/B also run the A/B form below). T=TestCases/kokkos_nemo.
1. Build strict + serial + strict-mpi (CSysMatrix.hpp changed -> long rebuild) -> build-refine-{strict,serial,strict-mpi}-r1.log.
   Compile error = fix it yourself (smallest change), note it in the log row.
2. A: regress default 19-case list (strict) -> g1-refineA-regress-r1.log (must be 19/19 bitwise); NP=2 strict-mpi
   invper_ausm + invwedge_mg (RUN_TAG=_np2) -> g1-refineA-np2-r1.log; ledger line of super_cat it9 (bytes unchanged
   vs the 2(a)-force ledger) -> ledger-refineA-r1.log.
3. B: `RUN_TAG=_gmres EXTRA_CFG="LINEAR_SOLVER= FGMRES" check.sh invwedge_ausm super_cat thermalbath` -> g1-refineB-r1.log;
   A/B: run the same 3 cases twice with the strict binary, ENABLE_KOKKOS=YES both, SU2_KOKKOS_MULTIDOT=loop vs unset,
   and compare history with cmp_outputs.py (must be bitwise) -> ab-refineB-r1.log.
4. C: `SU2_KOKKOS_SPMV=row RUN_TAG=_spmvrow check.sh <19-case list>` -> g1-refineC-r1.log; A/B row vs team (YES both
   sides, cmp_outputs bitwise) on invwedge_ausm super_cat axi_visccone -> ab-refineC-r1.log.
5. D: `SU2_KOKKOS_ILU_APPLY=hybrid SU2_KOKKOS_ILU_WIDE=1 RUN_TAG=_iluhyb1 check.sh invwedge_ausm super_cat invper_ausm thermalbath`
   (every level wide) and the same with SU2_KOKKOS_ILU_WIDE=1000000 (RUN_TAG=_iluhybN, every level narrow) and with the
   default 256 (RUN_TAG=_iluhyb) -> g1-refineD-{w1,wN,w256}-r1.log; paste the "[KOKKOS] ILU device apply: hybrid" line;
   A/B hybrid vs persistent (YES both sides, cmp_outputs bitwise) -> ab-refineD-r1.log. Note: ILU(n>0) cases too
   (EXTRA_CFG="LINEAR_SOLVER_ILU_FILL_IN= 1", RUN_TAG=_iluhybn1) -> g1-refineD-ilun1-r1.log.
6. On FAIL: SU2_KOKKOS_STAGE_VERIFY=1 (residual stages) or SU2_KOKKOS_PRECOND_VERIFY=1 (preconditioner), paste <= 20
   compare lines; 3 sessions stuck -> `HEAVY: refine-<A|B|C|D>: <symptom>`.
7. All green -> `reason: MERGE: refine-R1 (A,B,C,D) — …` with the files above.
Madan (V100): timing of C and D is the point of them. After the CUDA build, 3 runs each on super_cat and axi_visccone:
default vs SU2_KOKKOS_SPMV=row vs SU2_KOKKOS_ILU_APPLY=hybrid vs both; record wall time + [KOKKOS_NEMO_PERF] /
linear-solver time; archive under validation_logs/2026-12-01_g7-refine/.

## 2026-12-01 — review 58 (merged viscjac; Dev: NEMO inverse-design gate target)
Reviewed: 90cbd56eda. MERGED viscjac into su2kokkos e911a67 (CNEMONumerics.hpp, NEMO_diffusion.cpp, CNEMONSSolver.cpp,
CNEMOKokkosResidual.cpp, CNEMOKokkosViscous.hpp/.cpp, check.sh, cmp_outputs.py) + VALIDATION_LOG row + port-plan matrix.
NOT merged yet: 4.6-AnalyzeInv (CNEMOEulerSolver.cpp from 182d98a, make_targetcp.py) — waits for the inverse-design gate below.
Dev code this round (not yet validated; `python3 make_targetcp.py` self-test on a 4-point mesh only):
- make_targetcp.py `--mesh <mesh.su2> --marker <TAG>[,<TAG>] <out.dat>`: synthetic TargetCp (Cp_target = 0.2 + 0.1*x at every
  point of the marker(s)), so no surface CSV is needed (NEMO surface CSV has no Pressure_Coefficient — your r307 diagnosis
  was right). CSV mode now exits 1 with a clear message on missing columns / no rows. Gate = CP_DIFF bitwise NO vs YES.
- Your r307 problem (3) (restart_flow.dat) came from the probe's OUTPUT_FILES override: do NOT override OUTPUT_FILES.

Agent: do next (ONE step per session; logs under validation_logs/2026-12-01_invcp/ + one INDEX.md row each; never delete logs).
G1 env: BIN=build-kokkos-strict REF_MODE=HOST RES_TOL=0 FIELD_TOL=0. T=TestCases/kokkos_nemo. M=your MESH_DIR (kk/meshes).
0. Every session first: `bash $T/loop_pre_round.sh`. No rebuild needed (no C++ change this round; binaries from d20454e7ef).
1. Target: `python3 $T/make_targetcp.py --mesh $M/invwedge.su2 --marker Euler,Wall $RUN/TargetCp_invwedge.dat` (prints the
   point count; must be > 0) + `head -3` of the file -> mktarget-invwedge-r1.log.
2. G1 invcp: `EXTRA_FILES=$RUN/TargetCp_invwedge.dat RUN_TAG=_invcp EXTRA_CFG="INV_DESIGN_CP= YES;HISTORY_OUTPUT= (ITER, RMS_RES, CP_DIFF)"
   bash $T/check.sh invwedge_ausm`, then `python3 $T/cmp_outputs.py $RUN/chk_invwedge_ausm_invcp_NO $RUN/chk_invwedge_ausm_invcp_YES`
   -> g1-invcp-r3.log. PASS needs: check.sh OVERALL PASS (EXPECT key _invcp), cmp convergence PASS, AND the CP_DIFF column
   non-zero (paste the last 2 rows of convergence.dat; a 0 CP_DIFF means TargetCp.dat was not read -> FAIL).
3. Control: same with `SU2_KOKKOS_NEMO_ANALYZE_HOST=1 RUN_TAG=_invcphost` -> g1-invcphost-r1.log (resident OFF line, bitwise).
4. Viscous wall: find the wall marker(s) in axi_visccone's cfg (`grep -E '^MARKER_(ISOTHERMAL|HEATFLUX)' <cfg>`), build its target
   the same way from its mesh, rerun step 2 for axi_visccone (RUN_TAG=_invcp; EXPECT falls back to plain keys) -> g1-invcp-visc-r1.log.
5. MPI: step 2 with the strict-mpi binary, NP=2 RUN_TAG=_invcpnp2 -> g1-invcpnp2-r1.log (CP_DIFF must be identical to step 2's).
6. Regress the default 19-case list (strict) -> g1-invcp-regress-r1.log.
7. On FAIL: rerun with SU2_KOKKOS_STAGE_VERIFY=1, paste <= 20 StageCompare lines; 3 sessions stuck -> `HEAVY: invcp: <symptom>`.
8. All green -> `reason: MERGE: 4.6-AnalyzeInv — …` (files: CNEMOEulerSolver.cpp, make_targetcp.py; cite the 2026-11-29_anlz r2
   logs + 2026-12-01_invcp logs). Fix compile errors yourself (smallest change). MERGE only after the logs are committed.
Madan (V100, optional, still pending): G7 for viscjac — `CASES="super_cat axi_visccone" OUT=validation_logs/2026-12-01_g7-viscjac setsid nohup bash
$T/g7_all.sh > /dev/null 2>&1 < /dev/null &` (after the CUDA build); commit that OUT dir on the agent branch.

## 2026-11-29 — review 57 (nothing merged; Dev: viscous Jacobian fix + validation-script fixes)
Reviewed: 392cb6d186 (REVIEW_REQUEST was the superseded 4.6-MGMPI one, already merged in review 56).
Dev code this round (commit bf85a6e; g++ -fsyntax-only OK; NOT built/run):
- VISCOUS JACOBIAN FIX (CPU + device): CAvgGradCorrected_NEMO returns (Flux, Jacobian_i, Jacobian_j) (was Jacobian_j
  twice) and CNEMONSSolver::Viscous_Residual uses UpdateBlocksSub (was UpdateBlocks); device AvgGradResidual + edge
  kernel match. Control: SU2_NEMO_VISC_JAC_LEGACY=1 = old behaviour on BOTH CPU and device. Only implicit viscous runs
  change (residual history, not the converged solution); inviscid cases must be unchanged bitwise.
- check.sh: mesh `ln -sf` lines were commented out by my 182d98a edit -> ALL check.sh runs since 182d98a are invalid
  (incl. any 4.6-AnalyzeInv G1). Restored + "mesh missing in run dir" guard. .g1_anlz_r1.sh: clears stale .done, exits
  nonzero on failure. cmp_outputs.py: rows with != header columns FAIL (truncated rows used to pass).

Agent: do next (ONE step per session; commit after each; logs under validation_logs/2026-11-29_viscjac/ + one INDEX.md row
each; never delete older logs). G1 env: BIN=build-kokkos-strict REF_MODE=HOST RES_TOL=0 FIELD_TOL=0. T=TestCases/kokkos_nemo.
0. Every session first: `bash $T/loop_pre_round.sh`.
1. Build strict + serial (CNEMONumerics.hpp changed -> long rebuild) -> build-viscjac-strict-r1.log, build-viscjac-serial-r1.log.
   Compile error = fix it yourself (smallest change).
2. Script self-tests -> selftest-scripts-r1.log: (a) `MESH_DIR=/nonexistent bash $T/check.sh invwedge_ausm; echo rc=$?` must
   print "mesh missing in run dir" and rc=1; (b) copy two run dirs, delete the last field of the last row of one
   history.csv, run cmp_outputs.py -> must print "malformed rows" and exit 1.
3. G1 viscous (new Jacobian): `$T/check.sh super_cat axi_visccone supin_visc viscper_ausm smol_maxwell` -> g1-viscjac-r1.log
   (CPU-vs-device bitwise; EXPECT lines as before). Then the same with SU2_NEMO_VISC_JAC_LEGACY=1 (RUN_TAG=_vjleg; EXPECT
   falls back to the plain case keys) -> g1-viscjac-legacy-r1.log; its NO residual rows must equal the pre-fix archived rows
   of these cases (paste both rows per case).
4. Native-CPU check: same 5 cases with `REF_MODE=NO` (reference = ENABLE_KOKKOS=NO) -> g1-viscjac-native-r1.log.
5. Convergence A/B (serial production build, the effect of the fix): for super_cat and axi_visccone run 300 iterations
   (`EXTRA_CFG="ITER= 300"`) new vs SU2_NEMO_VISC_JAC_LEGACY=1; table of rms[Rho] at 50/100/200/300, mean linear iterations,
   wall time -> conv-viscjac-r1.log. Expectation: new converges at least as fast; if it diverges or stalls, report.
6. Regress default 19-case list (strict) -> g1-viscjac-regress-r1.log (inviscid cases bitwise as before; viscous cases now
   use the new Jacobian on both sides).
7. Rerun the 4.6-AnalyzeInv queue (review 56 steps 2-7) with the fixed check.sh -> logs under validation_logs/2026-11-29_anlz/
   with suffix -r2 (keep the r1 logs; note "r1 invalid: meshes not staged").
8. On any FAIL: rerun with SU2_KOKKOS_STAGE_VERIFY=1, paste <= 20 StageCompare lines. 3 sessions stuck -> `HEAVY: viscjac: <symptom>`.
9. Then `reason: MERGE: viscjac + 4.6-AnalyzeInv — …` (files: CNEMONumerics.hpp, NEMO_diffusion.cpp, CNEMONSSolver.cpp,
   CNEMOKokkosViscous.hpp/.cpp, CNEMOKokkosResidual.cpp, check.sh, cmp_outputs.py, make_targetcp.py).
Madan (V100, optional): axi_visccone on one V100 with SU2_KOKKOS_NEMO_EDGE=level vs ENABLE_KOKKOS=NO (expect ULP-level,
not bitwise: nvcc contracts FMAs by default and CUDA exp/log differ from glibc), and timing level vs atomic (3 runs each,
median s/iter); archive under validation_logs/2026-11-29_viscjac/g7-*.log. Add `-Xptxas -v` output for KernelViscousEdges.

## 2026-11-29 — review 56 (MERGED 4.6-MGMPI; Dev: 4.6-AnalyzeInv MARKER_ANALYZE + INV_DESIGN_CP resident)
Reviewed: b93d46174e (MERGE request). Merged into su2kokkos fdd284d: CSolver.hpp, CMultiGridIntegration.cpp,
CNEMOEulerSolver.cpp, check.sh of c95ffb5 + VALIDATION_LOG.md row + plan matrix. All 13 steps green, thanks.
Dev code this round (commit 182d98a; g++ -fsyntax-only Kokkos Serial OK; NOT built/run):
- CNEMOEulerSolver::Device_ResidentUnsupported: MARKER_ANALYZE / INV_DESIGN_CP no longer force resident OFF. The host
  SetAnalyzeSurface / SetCpInverseDesign read only rows SyncHostData(BOUNDARY) already downloads (analyze markers =
  full rows, walls = Pressure -> host CPressure). Control: SU2_KOKKOS_NEMO_ANALYZE_HOST=1 (old: resident OFF).
- Setup line `[KOKKOS_NEMO] stage surface analysis / inverse design Cp (4.6-AnalyzeInv): host on synced boundary rows (...)`.
- check.sh: `EXTRA_FILES="f1 f2"` copied into both run dirs; EXPECT invwedge_ausm_anlz/_invcp/_anlzhost, axi_visccone_anlz.
- New TestCases/kokkos_nemo/make_targetcp.py (surface CSV -> TargetCp.dat, optional Cp scale).
Expected: bitwise vs REF_MODE=HOST incl. the analyze / Cp_Diff history columns (cmp_outputs.py), resident ON.

Agent: do next (ONE step per session; commit after each; logs under validation_logs/2026-11-29_anlz/ + one INDEX.md row each).
G1 env: BIN=build-kokkos-strict REF_MODE=HOST RES_TOL=0 FIELD_TOL=0. T=TestCases/kokkos_nemo.
ANLZ="MARKER_ANALYZE= ( Exit );MARKER_ANALYZE_AVERAGE= AREA;HISTORY_OUTPUT= (ITER, RMS_RES, FLOW_COEFF)"
0. Every session first: `bash $T/loop_pre_round.sh`.
1. Build strict + serial (`ninja -C build-kokkos-strict -j10`, same for build-kokkos-serial) -> build-anlz-strict-r1.log,
   build-anlz-serial-r1.log (one .cpp changed: short). Compile error = fix it yourself (smallest change).
2. G1 analyze: `RUN_TAG=_anlz EXTRA_CFG="$ANLZ" $T/check.sh invwedge_ausm`, then
   `python3 $T/cmp_outputs.py $RUN/chk_invwedge_ausm_anlz_NO $RUN/chk_invwedge_ausm_anlz_YES` -> g1-anlz-r1.log
   (history Avg_Massflow / Avg_Mach / ... columns must be identical and non-zero; paste one history row).
   Viscous: same with ANLZ but `MARKER_ANALYZE= ( Exit, Wall )` on axi_visccone (RUN_TAG=_anlz) -> g1-anlz-visc-r1.log.
3. Control: `SU2_KOKKOS_NEMO_ANALYZE_HOST=1 RUN_TAG=_anlzhost EXTRA_CFG="$ANLZ" $T/check.sh invwedge_ausm` -> g1-anlzhost-r1.log.
4. Inverse design: target first: `RUN_TAG=_tgt EXTRA_CFG="OUTPUT_FILES= (RESTART, SURFACE_CSV)" $T/check.sh invwedge_ausm`;
   `python3 $T/make_targetcp.py $RUN/chk_invwedge_ausm_tgt_NO/surface_flow.csv $RUN/TargetCp.dat 1.05`; then
   `EXTRA_FILES=$RUN/TargetCp.dat RUN_TAG=_invcp EXTRA_CFG="INV_DESIGN_CP= YES;HISTORY_OUTPUT= (ITER, RMS_RES, CP_DIFF);OUTPUT_FILES= (RESTART, SURFACE_CSV)" $T/check.sh invwedge_ausm`
   + cmp_outputs.py on the _invcp dirs -> g1-invcp-r1.log (Cp_Diff must be non-zero and identical; if the surface file
   name differs, use the one in the run dir; commit TargetCp.dat under validation_logs/2026-11-29_anlz/ too).
5. NP=2 (strict-mpi, rebuild first -> build-anlz-strict-mpi-r1.log): `NP=2 BIN=build-kokkos-strict-mpi RUN_TAG=_anlz
   EXTRA_CFG="$ANLZ" $T/check.sh invwedge_ausm` + cmp_outputs -> g1-anlznp2-r1.log.
6. Ledger: `SU2_KOKKOS_LEDGER=1 RUN_TAG=_anlz EXTRA_CFG="$ANLZ" $T/check.sh invwedge_ausm` -> ledger-anlz-r1.log (steady
   per-iteration HtoD/DtoH must equal the plain invwedge_ausm ledger up to the analyze-marker rows).
7. Regress default 19-case list (strict) -> g1-anlz-regress-r1.log.
8. On any FAIL: rerun with SU2_KOKKOS_NEMO_BND_ALL=1 and with SU2_KOKKOS_NEMO_BND_FULLROW=1, paste <= 20 lines of the
   first differing history rows -> diag-anlz-r1.log. 3 sessions stuck -> `HEAVY: 4.6-AnalyzeInv: <symptom>`.
9. Then `reason: MERGE: 4.6-AnalyzeInv — …` (files: CNEMOEulerSolver.cpp, check.sh, make_targetcp.py).
Next heavy (Claude, after this merge): remaining resident blockers — verification solution (MMS source), wind gust,
MG + periodic / MG + dynamic grid; then 4.7 SA/SST. No V100 run needed for this item.

## 2026-11-29 — review 55 (MERGED 4.6-ILUn; Dev: 4.6-MGMPI device MG under MPI)
Reviewed: 3564ede7e6 (MERGE request). Merged into su2kokkos 4b245f1: CSysMatrix.hpp/.cpp, CSysMatrixKokkos.cpp, check.sh of
6424c29 + VALIDATION_LOG.md row. All 7 steps green, thanks (nf-ilun1-r1 KILLED, r2 passing; both stay archived).
Dev code this round (commit c95ffb5; g++ -fsyntax-only Kokkos Serial OK, no MPI headers here; NOT built/run):
- CSolver::MGDeviceOp + COMM_SOLUTION / COMM_SOLUTION_OLD. CMultiGridIntegration device-MG branches use them instead of
  host InitiateComms/CompleteComms (coarse SOLUTION after restriction; coarse SOLUTION_OLD between prolongation and
  scatter) and now also do the fine SOLUTION comm after SET_CORRECTION (as the CPU SetProlongated_Correction).
- CNEMOEulerSolver::MG_DeviceOp COMM_* -> Device_StagedComms (device HaloExchange; SOLUTION_OLD mapped).
- Device_MGUnsupported: MPI no longer drops MG to the step-1 path. Control: SU2_KOKKOS_NEMO_MG_MPI=0 (old path).
- check.sh EXPECT: invwedge_mg_mgnp2, invwedge_mg_mgnp2ctl.
Expected: NP=2 invwedge_mg bitwise vs REF_MODE=HOST with `MG level 1|2 device-resident state: ON`; serial runs unchanged
(the comms are no-ops without halos).

Agent: do next (ONE step per session; commit after each; logs under validation_logs/2026-11-29_mgmpi/ + one INDEX.md row each).
G1 env: REF_MODE=HOST RES_TOL=0 FIELD_TOL=0.
0. Every session first: `bash TestCases/kokkos_nemo/loop_pre_round.sh`.
1. Build strict, serial, strict-mpi (`ninja -C build-kokkos-strict -j10`, same for build-kokkos-serial, build-kokkos-strict-mpi)
   -> build-mgmpi-strict-r1.log, build-mgmpi-serial-r1.log, build-mgmpi-strict-mpi-r1.log. CSolver.hpp changed -> long rebuild.
   Compile error = fix it yourself (smallest change).
2. G1 NP=2: `NP=2 BIN=build-kokkos-strict-mpi RUN_TAG=_mgnp2 check.sh invwedge_mg` -> g1-mgnp2-r1.log (YES log must show
   MG level 1 and 2 device-resident ON). Control: `SU2_KOKKOS_NEMO_MG_MPI=0 NP=2 BIN=build-kokkos-strict-mpi RUN_TAG=_mgnp2ctl
   check.sh invwedge_mg` -> g1-mgnp2ctl-r1.log.
3. Halo variants NP=2: `SU2_KOKKOS_NEMO_HALO=host NP=2 BIN=build-kokkos-strict-mpi RUN_TAG=_mgnp2 check.sh invwedge_mg`
   -> g1-mgnp2-halohost-r1.log; negative control `SU2_KOKKOS_NEMO_HALO=none ...` -> neg-mgnp2-halonone-r1.log (must FAIL;
   record the diff). Then POISON: `SU2_KOKKOS_NEMO_POISON=1 NP=2 ... RUN_TAG=_mgnp2` -> g1-mgnp2-poison-r1.log.
4. On any G1 FAIL: rerun with `SU2_KOKKOS_STAGE_VERIFY=1` is not useful (resident OFF); instead rerun with
   `SU2_KOKKOS_NEMO_MG_DEVICE=0` (fine resident, coarse host) and `SU2_KOKKOS_NEMO_MG_MPI=0`, paste <= 20 lines of the
   first differing history rows of each into KOKKOS_PROGRESS.md -> diag-mgnp2-r1.log. 3 sessions stuck -> `HEAVY: 4.6-MGMPI: <symptom>`.
5. NP=1 / serial non-regression: `BIN=build-kokkos-strict check.sh invwedge_mg` -> g1-mg-serial-r1.log; default 19-case
   regress (strict, no NP) -> g1-mgmpi-regress-r1.log.
6. Ledger NP=2: `SU2_KOKKOS_LEDGER=1 NP=2 BIN=build-kokkos-strict-mpi RUN_TAG=_mgnp2 check.sh invwedge_mg` and the same with
   SU2_KOKKOS_NEMO_MG_MPI=0 (RUN_TAG=_mgnp2ctl) -> ledger-mgnp2-r1.log, ledger-mgnp2ctl-r1.log (steady per-rank HtoD/DtoH).
7. NF (serial production): `CASE=invwedge_mg K=10 ITERS="11 100" check_noisefloor.sh` -> nf-mg-r1.log (non-regression).
8. Then `reason: MERGE: 4.6-MGMPI — …`. `HEAVY:` only for a failure you cannot localize after 3 sessions.
Madan (V100, optional): 2-GPU invwedge_mg device vs SU2_KOKKOS_NEMO_MG_MPI=0, archive validation_logs/2026-11-29_mgmpi/g7-mgnp2-v100.log.

## 2026-11-29 — review 54 (MERGED 2(a)-force; Dev: 4.6-ILUn device ILU(n>0) build)
Reviewed: c513154084 (MERGE request). Merged into su2kokkos c9894d7: SU2_CFD code of e67af44 + check.sh + cmp_outputs.py
(5021c08 version) + VALIDATION_LOG.md row + plan matrix row. Thanks — all 7 steps green. (g1-wallf-super_cat-r2.log has
`expected stage line missing`; r3 is the passing one; both stay archived.)
Dev code this round (commit 6424c29; g++ -fsyntax-only, Kokkos 4.4.01 Serial, OK; NOT built/run):
- CSysMatrix::BuildILUPreconditioner: with device-authoritative values ILU(n>0) is now factorized on the device
  (KokkosBuildILUPreconditioner, both kernels). Fill-in blocks start at zero via the d_ilu_to_mat map
  (EnsureKokkosILUStructure, built once). Control: SU2_KOKKOS_ILUN_HOST=1 = old path (download values, host build, upload).
- Setup line `[KOKKOS] ILU(n>0) device build (fill-in N): team-per-row|row-per-thread`. ILU(0) unchanged.
- check.sh EXPECT: super_cat_ilun1, super_cat_ilun2, super_cat_ilun1row, super_cat_ilun1host, invwedge_ausm_ilun1.
Expected: bitwise vs ENABLE_KOKKOS=NO (same statement order as the CPU); steady ledger PRECOND_H2D -> 0 and the per-build
matrix DtoH gone for ILU(n>0).

Agent: do next (ONE step per session; commit after each; logs under validation_logs/2026-11-29_ilun/ + one INDEX.md row each).
G1 env: BIN=build-kokkos-strict REF_MODE=HOST RES_TOL=0 FIELD_TOL=0. F1="LINEAR_SOLVER_ILU_FILL_IN= 1", F2="... 2".
0. Every session first: `bash TestCases/kokkos_nemo/loop_pre_round.sh`.
1. Build strict + serial (`ninja -C build-kokkos-strict -j10`, `ninja -C build-kokkos-serial -j10`) -> build-ilun-strict-r1.log,
   build-ilun-serial-r1.log. CSysMatrix.hpp changed -> long rebuild. Compile error = fix it yourself (smallest change).
2. G1: `RUN_TAG=_ilun1 EXTRA_CFG="$F1" check.sh super_cat invwedge_ausm` -> g1-ilun1-r1.log;
   `RUN_TAG=_ilun2 EXTRA_CFG="$F2" check.sh super_cat` -> g1-ilun2-r1.log.
3. Kernel variant + host control: `SU2_KOKKOS_ILU_BUILD=row RUN_TAG=_ilun1row EXTRA_CFG="$F1" check.sh super_cat` -> g1-ilun1row-r1.log;
   `SU2_KOKKOS_ILUN_HOST=1 RUN_TAG=_ilun1host EXTRA_CFG="$F1" check.sh super_cat` -> g1-ilun1host-r1.log.
4. A/B: `SU2_KOKKOS_PRECOND_VERIFY=1 RUN_TAG=_ilun1ab EXTRA_CFG="$F1" check.sh super_cat` (resident may go OFF; gate is the
   precond verify summary: non-bitwise = 0) -> ab-ilun1-r1.log. On any G1 FAIL: rerun that case with this env, paste ≤ 20 lines.
5. Ledger: `SU2_KOKKOS_LEDGER=1 RUN_TAG=_ilun1 EXTRA_CFG="$F1" check.sh super_cat` and the same with SU2_KOKKOS_ILUN_HOST=1
   (RUN_TAG=_ilun1host) -> ledger-ilun1-r1.log, ledger-ilun1host-r1.log (steady it9 HtoD/DtoH + PRECOND lines).
6. NP=2 strict-mpi (rebuild first -> build-ilun-strict-mpi-r1.log): `NP=2 BIN=build-kokkos-strict-mpi RUN_TAG=_ilun1np2
   EXTRA_CFG="$F1" check.sh super_cat` (EXPECT falls back to plain super_cat) -> g1-ilun1np2-r1.log.
7. Regress default 19-case list (strict, no EXTRA_CFG) -> g1-ilun-regress-r1.log; NF super_cat with $F1
   (`EXTRA_CFG="$F1" CASE=super_cat K=10 ITERS="11 100" check_noisefloor.sh`; if it ignores EXTRA_CFG, note it) -> nf-ilun1-r1.log.
8. Then `reason: MERGE: 4.6-ILUn — …`. `HEAVY:` only for a failure you cannot localize after 3 sessions.
Madan (V100, optional, when convenient): G7 perf super_cat with $F1, device vs SU2_KOKKOS_ILUN_HOST=1, archive as
validation_logs/2026-11-29_ilun/g7-ilun1-v100.log.

## 2026-11-29 — review 53 (nothing merged; no dev code)
Reviewed: a0f0f3c9ff (REVIEW_REQUEST with EMPTY `reason:`, written by the round-261 autosave while step 5 was still building).
Not a merge request: review-52 steps 1-4 are GREEN (thanks), steps 5-7 are still open. Merged: none. Dev code this round: none.
Agent: do next — continue the review-52 queue below unchanged, ONE step per session:
1. Step 5: `bash .bld_wallfmpi_r1.sh` (-> build-wallf-strict-mpi-r1.log), then `.r2_wallfnp2_super_cat.sh`
   -> g1-wallfnp2-super_cat-r1.log (+ INDEX row). Move both scripts under TestCases/kokkos_nemo/ if not there already.
2. Step 6 ledger -> ledger-wallf-super_cat-r1.log; step 7 regress + NF -> g1-wallf-regress-r1.log, nf-wallf-super_cat-r1.log.
3. Then step 9 `reason: MERGE: 2a-force — …`. Never write REVIEW_REQUEST with an empty reason (the loop autosave must not
   create one; if your loop script does it, fix the script so it only writes when you set a reason).

## 2026-11-29 — review 52 (nothing merged; Dev: 2(a)-force device wall quantities)
Reviewed: 77d8156604 (HEAVY request; baseline ledger super_cat strict PASS, steady DtoH 1.805e+05 B/iter). Merged: none.
Dev code this round (commit e67af44; g++ -std=c++20 -fsyntax-only -ffp-contract=off, Kokkos Serial, OK on
CNEMOKokkosResidual/Data.cpp, CNEMOEulerSolver.cpp (+no HAVE_KOKKOS), CNEMONSSolver/CNSSolver/CIncNSSolver.cpp; NOT built/run):
- CNEMOKokkosData::SetWallForceMarkers / ComputeWallForces (kernel "NEMO::WallForces"): per solid-wall vertex
  TauElem | TauTangent | HeatFlux (NEMO, catalytic sumJhs) | Density | Viscosity | Tau.Normal (traction), DtoH
  3*nDim+3 doubles/vertex, called from EnsureHostBoundaryPrimitive. Host-owned group -> old row download (fallback).
- CFVMFlowSolverBase::Friction_Forces: hook GetWallFrictionVertex (default false -> host path unchanged).
  CSolver::ComputeVertexTractions is now virtual; CNEMOEulerSolver overrides both. Host sums unchanged -> bitwise expected.
- Viscous solid walls now Pressure-column only in the BOUNDARY sync. Control: SU2_KOKKOS_NEMO_WALLFORCE_HOST=1 (old path).
- New setup line `stage wall force/heat flux/traction (2(a)-force): device, N wall vertices` or `host (<why>)`.
- check.sh EXPECT: super_cat_wallf, partial_cat_wallf, axi_visccone_wallf, super_cat_wallfnp2, super_cat_wallfhost;
  axi_visccone_bndp now expects `pressure-only (2(a) step 2)` (viscous walls are no longer full rows).
- NEW gate script TestCases/kokkos_nemo/cmp_outputs.py: residual/field gate does NOT see forces / heat flux, so
  compare history (AERO_COEFF, HEAT) + surface_flow.csv bitwise. FX below = this EXTRA_CFG:
  FX="HISTORY_OUTPUT= (ITER, RMS_RES, AERO_COEFF, HEAT);OUTPUT_PRECISION= 17;OUTPUT_FILES= (RESTART_ASCII, PARAVIEW_ASCII, SURFACE_CSV)"
Expected: bitwise everywhere (residuals, fields AND forces / heat flux / surface CSV); super_cat steady DtoH well below 1.805e+05 B.

Agent: do next (ONE step per session; commit after each; logs under validation_logs/2026-11-29_2a-force/ + one INDEX.md row each).
STRICT=build-kokkos-strict/SU2_CFD/src/SU2_CFD; G1 env: BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0. RUN = check.sh run root.
0. Every session first: `bash TestCases/kokkos_nemo/loop_pre_round.sh`.
1. Build strict + serial (`ninja -C build-kokkos-strict -j10`, `ninja -C build-kokkos-serial -j10`) -> build-wallf-strict-r1.log,
   build-wallf-serial-r1.log. Compile error = fix it yourself (smallest change). Note: CSolver.hpp / CFVMFlowSolverBase.inl changed -> long rebuild.
2. G1 + force gate: `RUN_TAG=_wallf EXTRA_CFG="$FX" check.sh super_cat` then
   `python3 TestCases/kokkos_nemo/cmp_outputs.py $RUN/chk_super_cat_wallf_NO $RUN/chk_super_cat_wallf_YES` -> both in g1-wallf-super_cat-r1.log
   (need OVERALL PASS and CMP_OUTPUTS OVERALL: PASS).
3. Same for partial_cat and axi_visccone (RUN_TAG=_wallf) -> g1-wallf-partial_cat-r1.log, g1-wallf-axi_visccone-r1.log.
4. Control: `RUN_TAG=_wallfhost SU2_KOKKOS_NEMO_WALLFORCE_HOST=1 EXTRA_CFG="$FX" check.sh super_cat` + cmp_outputs -> g1-wallfhost-super_cat-r1.log.
5. MPI: `NP=2 RUN_TAG=_wallfnp2 EXTRA_CFG="$FX" check.sh super_cat` + cmp_outputs -> g1-wallfnp2-super_cat-r1.log
   (if NP=2 differs also with WALLFORCE_HOST=1, use REF_NP=2).
6. Ledger: `RUN_TAG=_wallf SU2_KOKKOS_LEDGER=1 check.sh super_cat`, grep KOKKOS_NEMO_LEDGER -> ledger-wallf-super_cat-r1.log;
   paste the steady-iteration DtoH line next to the baseline 1.805e+05 in KOKKOS_PROGRESS.md.
7. Regress: strict G1 default list + `RUN_TAG=_bndp check.sh axi_visccone` -> g1-wallf-regress-r1.log. NF: `CASE=super_cat
   check_noisefloor.sh` -> nf-wallf-super_cat-r1.log (ratio <= 10).
8. FAIL triage: residual/field FAIL -> rerun with SU2_KOKKOS_STAGE_VERIFY=1 (note: verify mode disables residency, so the
   device wall path is off there) and paste <= 20 StageCompare lines; CMP_OUTPUTS-only FAIL -> paste its first 5 diff lines and
   say which column (CD/CL/HF/Heat_Flux/Skin_Friction/Y_Plus); wrong EXPECT string -> fix it yourself.
9. All green + logs + INDEX rows committed: REVIEW_REQUEST `reason: MERGE: 2a-force — <gates, CMP_OUTPUTS, ledger bytes>`; list files:
   CSolver.hpp, CFVMFlowSolverBase.hpp/.inl, CNEMOEulerSolver.hpp/.cpp, CNEMOKokkosData.hpp/.cpp, CNEMOKokkosResidual.cpp,
   check.sh, cmp_outputs.py (code commit e67af44 + any compile fixes). `HEAVY: …` only for a bug you cannot localize after 3 sessions.
Madan (optional, V100): G7 timing super_cat resident, CUDA binary: `BIN=<cuda> REF_MODE=NO RUN_TAG=_wallf check.sh super_cat`
and `... RUN_TAG=_wallfhost SU2_KOKKOS_NEMO_WALLFORCE_HOST=1 ...` -> validation_logs/2026-11-29_2a-force/g7-wallf-*.log.

## 2026-11-29 — review 51 (MERGED item2-lambda)
Reviewed: 28503f400f. Merged into su2kokkos c2c14b8 (item2-lambda: CNEMOEulerSolver.hpp/.cpp, CNEMOKokkosData.hpp,
CNEMOKokkosCentered/Residual/Stages.cpp, check.sh lam* EXPECT keys) + VALIDATION_LOG row + port-plan matrix. Do NOT re-validate.
Dev code this round: none. DECISION (Madan 2026-11-29): next heavy item = 2(a) remainder, device force / heat-flux
integration at wall markers (also the 6b.b coupling outputs); in parallel Madan runs G7 on the V100.
Agent: do next
0. `bash TestCases/kokkos_nemo/loop_pre_round.sh`. Mark item 2 done in KOKKOS_PROGRESS.md (merged c2c14b8).
1. Baseline for 2(a)-force (before the dev code): strict ledger on a viscous wall case,
   `BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_forceledger SU2_KOKKOS_LEDGER=1 check.sh super_cat`
   -> validation_logs/2026-11-29_2a-force/ledger-force-base-super_cat-r1.log (+ INDEX row); paste the steady-iteration
   DtoH line into KOKKOS_PROGRESS.md.
2. Then write REVIEW_REQUEST `reason: HEAVY: 2(a)-force: device force/heat-flux integration, baseline ledger in <log>`
   (this is the request that starts the next dev round).

## 2026-11-29 — review 50 (nothing merged; no new dev code — finish item2-lambda, then request MERGE)
Reviewed: c77b2df40f (autosave, empty `reason:` -> no strict-gate claim -> not a merge; same rule as review 48).
State seen: G1 single (lamdev/lamhost), MPI NP=2 r2 (incl. halonone control FAIL as required), ledger, regress 19/19
(g1-lam-regress-r1.log OVERALL PASS) all green; MISSING: NF run, and INDEX.md rows for g1-lamdev-r1, g1-lamhost-r1,
ledger-lamdev-r1, ledger-lamhost-r1, g1-lam-regress-r1 (logs are committed, rows are not).
Dev code this round: none (Madan has not yet chosen the next heavy item: 2(a) remainder device force integration vs
item 9 SA/SST; do not request HEAVY until REVIEW_NOTES names it).

Agent: do next (archive under validation_logs/2026-11-29_item2-lambda/ + one INDEX.md row each; commit after each step):
0. `bash TestCases/kokkos_nemo/loop_pre_round.sh` (as before).
1. Add the 5 missing INDEX.md rows above (code sha 2e7dcb21fe / a760b07134 as in QUEUE_STATUS.txt). No rerun needed.
2. NF: `CASE=invwedge_lax bash TestCases/kokkos_nemo/check_noisefloor.sh` -> nf-lam-invwedge_lax-r1.log (ratio <= 10).
   If it was killed again by teardown, run it alone in a session (not behind the regress step).
3. Optional (if a case exists): LAX periodic / MG LAX strict G1 -> g1-lam-laxextra-r1.log; else write "none available" in PROGRESS.
4. All green: REVIEW_REQUEST `reason: MERGE: item2-lambda — G1 bitwise single+MPI NP=2 (halonone control FAILs), ledger
   DtoH 2.184e+05 -> 1.175e+04 B/iter, regress 19/19, NF <ratio>`. NEVER leave `reason:` empty (an empty reason costs a round).
Files to be merged then: CNEMOKokkosData.hpp/.cpp/Stages/Centered (ComputeMaxEigenvalue download flag), CNEMOEulerSolver.cpp,
HaloExchange N_GROUPS guard, check.sh EXPECT keys — list the exact code files and their last code commit in the request.

## 2026-11-29 — review 49 (MERGED zc2a-bndp + 4.7 notice; Dev: item 2 LAX residency — device-only Lambda + device MAX_EIGENVALUE halo)
Reviewed: 9ff6681bf4. Merged into su2kokkos af66b75 (2(a)-bndp: CNEMOKokkosData.hpp, CNEMOKokkosResidual.cpp,
CNEMOEulerSolver.cpp, check.sh _bndp/_bndfull keys) + 7382f0f (your 4.7 turbulence notice); VALIDATION_LOG rows; port-plan matrix.
Dev code this round (g++ -std=c++20 -fsyntax-only -ffp-contract=off, Kokkos Serial, OK on all 4 TUs; NOT built/run):
- CNEMOKokkosData::ComputeMaxEigenvalue(bool download): download=false (resident only) skips the per-iteration Lambda
  domain DtoH (lambdaDeviceOnly). Centered stage then uploads no Lambda rows (errors if device-only Lambda is stale).
- CNEMOEulerSolver::SetMax_Eigenvalue: Device_LambdaOnDevice (resident, no periodic markers, SU2_KOKKOS_NEMO_LAMBDA_HOST
  unset) -> device Lambda + Device_StagedComms(MAX_EIGENVALUE) (new mapping -> HaloExchange LAMBDA; copies = host comms).
- Residency reject "centered: halo Lambda rows" REMOVED -> LAX with MPI (NP>1) can now be device-resident.
- HaloExchange: N_GROUPS guard (no residency group for LAMBDA/PRIM_MAX/PRIM_MIN; was an out-of-bounds residency[] access).
- New setup line (centered only): `stage max eigenvalue Lambda (item 2): device-only (...)` or `host copy (...)`.
- check.sh EXPECT keys: invwedge_lax_lamdev, invwedge_lax_lamhost, invwedge_lax_lamnp2, invwedge_lax_lamnp2host.
Expected: bitwise everywhere; invwedge_lax steady DtoH drops by nPointDomain*8 B per iteration (Lambda).

Agent: do next (ONE step per session; commit after each; archive every log under validation_logs/2026-11-29_item2-lambda/
+ one INDEX.md row each). STRICT=build-kokkos-strict/SU2_CFD/src/SU2_CFD. Common env for G1: BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0.
0. Every session first: `bash TestCases/kokkos_nemo/loop_pre_round.sh` (G7 queue rules of review 47 still apply).
1. Build strict + serial (`ninja -C build-kokkos-strict -j10`, `ninja -C build-kokkos-serial -j10`) -> build-lam-strict-r1.log,
   build-lam-serial-r1.log. Compile error = fix it yourself (smallest change).
2. G1 single rank: `RUN_TAG=_lamdev check.sh invwedge_lax` -> g1-lamdev-r1.log;
   `RUN_TAG=_lamhost SU2_KOKKOS_NEMO_LAMBDA_HOST=1 check.sh invwedge_lax` -> g1-lamhost-r1.log.
3. G1 MPI (the new capability): `NP=2 RUN_TAG=_lamnp2 check.sh invwedge_lax` -> g1-lamnp2-r1.log (must show resident ON);
   `NP=2 RUN_TAG=_lamnp2host SU2_KOKKOS_NEMO_LAMBDA_HOST=1 check.sh invwedge_lax` -> g1-lamnp2host-r1.log;
   `NP=2 RUN_TAG=_lamnp2 SU2_KOKKOS_NEMO_HALO=host check.sh invwedge_lax` -> g1-lamnp2-halohost-r1.log (A/B path).
   Negative control (MUST FAIL, proves halo rows matter): `NP=2 RUN_TAG=_lamnp2 SU2_KOKKOS_NEMO_HALO=none check.sh invwedge_lax`
   -> neg-lamnp2-halonone-r1.log (a FAIL here is the PASS of the control; record it so in INDEX).
   If NP=2 is bitwise-different also with LAMBDA_HOST=1, compare against `REF_NP=2` (same rank count on the reference).
4. Ledger: `SU2_KOKKOS_LEDGER=1` on _lamdev and _lamhost invwedge_lax; grep KOKKOS_NEMO_LEDGER -> ledger-lam-r1.log;
   paste the two steady-iteration DtoH lines into KOKKOS_PROGRESS.md.
5. Regress: strict G1 on the 19-case default list -> g1-lam-regress-r1.log; also any LAX periodic / MG case you have
   (invper_lax*, *_mg with LAX) -> g1-lam-laxextra-r1.log. NF: `CASE=invwedge_lax check_noisefloor.sh` -> nf-lam-invwedge_lax-r1.log.
6. Any FAIL: rerun with SU2_KOKKOS_STAGE_VERIFY=1 (same tag) -> <name>-sv-r1.log, paste <=20 StageCompare lines; wrong EXPECT
   string = fix it yourself. Error "device-only Lambda (item 2) is not current" = request `HEAVY: item2-lambda: <case>, see <log>`.
7. All green + logs committed: REVIEW_REQUEST reason `MERGE: item2-lambda — <gates/results, ledger bytes>`.
Use `HEAVY: …` only for new code or a bug you cannot localize after 3 sessions. Never leave `reason:` empty.
Madan (optional, V100): after step 5, G7 GPU timing of LAX resident: CUDA binary, `BIN=<cuda> REF_MODE=NO RUN_TAG=_lamdev
check.sh invwedge_lax` and `NP=2 ... RUN_TAG=_lamnp2` -> archive as validation_logs/2026-11-29_item2-lambda/g7-lam-*.log.
Next heavy item (Claude): 2(a) remainder (device force integration) or item 9 (SA/SST) — Madan to choose; do not request.

## 2026-11-28 — review 48 (nothing merged; Dev: zero-copy 2(a) step 2 pressure-only boundary sync)
Reviewed: ceafd07e83 (empty `reason:` -> no strict-gate claim -> not a merge). Your 4.7 turbulence notice in
CNEMOEulerSolver.cpp (autosave 3aa9e91/ceafd07) is fine; it rides along with the next merge once built.
Dev code this round (g++ -std=c++20 -fsyntax-only -ffp-contract=off OK on both .cpp; NOT built/run):
- CNEMOKokkosData.hpp/CNEMOKokkosResidual.cpp: SetForceMarkers(markers, pressureOnlyMarkers). Points that are ONLY on
  pressure-only markers (inviscid solid walls) download just the Pressure column (new kernel NEMO::GatherBoundaryPressure,
  st.bndPPoints/bndPStage); all other force-marker points keep full rows. Host reads GetPressure only there
  (Pressure_Forces; ComputeVertexTractions, viscous_flow false) -> bitwise expected. Viscous runs keep full rows.
- CNEMOEulerSolver.cpp: builds the pressure-only list (Euler run, solid wall, not viscous wall, not analyzed, not
  CUSTOM_OUTPUTS/PyCustom/BND_ALL). Control: SU2_KOKKOS_NEMO_BND_FULLROW=1. Setup line now ends
  `..., <n> pressure-only (2(a) step 2)` or `(2(a) step 2: full rows)`.
- check.sh EXPECT keys: invwedge_ausm_bndp, invwedge_lax_bndp, invwedge_ausm_bndfull, axi_visccone_bndp.
Expected effect: invwedge_ausm steady DtoH 5.3e4 B -> ~1/npv of the wall part (~5e3 B).

Agent: do next (ONE step per session; commit after each; archive every log under validation_logs/2026-11-28_zc2a-bndp/
+ one INDEX.md row each). STRICT=build-kokkos-strict/SU2_CFD/src/SU2_CFD, SERIAL=build-kokkos-serial binary.
0. Every session first: `bash TestCases/kokkos_nemo/loop_pre_round.sh` (G7 queue rules of review 47 still apply).
1. Build strict + serial (`ninja -C build-kokkos-strict -j10`, `ninja -C build-kokkos-serial -j10`) -> build-bndp-r1.log.
   Compile error = fix it yourself (smallest change).
2. G1: `BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_bndp check.sh invwedge_ausm invwedge_lax` -> g1-bndp-r1.log;
   `RUN_TAG=_bndp check.sh axi_visccone` (full rows expected) -> g1-bndp-visc-r1.log;
   `RUN_TAG=_bndfull SU2_KOKKOS_NEMO_BND_FULLROW=1 check.sh invwedge_ausm` -> g1-bndfull-r1.log.
3. Ledger: `SU2_KOKKOS_LEDGER=1` on the _bndp and _bndfull invwedge_ausm runs; grep `KOKKOS_NEMO_LEDGER` from both
   chk_*_YES/log.txt -> ledger-bndp-r1.log; paste the two steady-iteration DtoH lines into KOKKOS_PROGRESS.md.
4. Regress: strict G1 on the 19-case default list -> g1-bndp-regress-r1.log; NF: `CASE=invwedge_ausm check_noisefloor.sh`
   -> nf-bndp-invwedge_ausm-r1.log.
5. Any FAIL: rerun with SU2_KOKKOS_STAGE_VERIFY=1 (same tag) -> <name>-sv-r1.log, paste <=20 StageCompare lines; wrong
   EXPECT string = fix it yourself. A field diff ONLY at Euler-wall points = some host reader needs more than Pressure:
   request `HEAVY: zc2a-bndp: <case> diff, see <log>` (do not change code).
6. All green + logs committed: REVIEW_REQUEST reason `MERGE: zc2a-bndp — <gates/results, ledger bytes>`.
Use `HEAVY: …` only for new code or a bug you cannot localize after 3 sessions. Never leave `reason:` empty.

## 2026-11-28 — review 47 (MERGED zc2b-devsym; Dev: g7_all.sh GPU runner)
Reviewed: 28ddce1fc0. Merged into su2kokkos 47b0020: CNEMOKokkosData.hpp, CNEMOKokkosStages.cpp (DeviceSymmetryEnabled
default ON), CNEMOEulerSolver.cpp (stage line), check.sh _sym* EXPECT keys; VALIDATION_LOG row; port-plan matrix.
Dev this round (scripts only, bash -n OK, not run):
- TestCases/kokkos_nemo/g7_all.sh: GPU validation runner for all merged features (Madan priority item 3). Detached,
  resumable (.done markers). Builds build-kokkos-cuda (env of .buildcuda.sh) + strict; refuses to start if the GPU
  has < 4000 MiB free (`GPU BUSY` line, no markers -> retried next round). Per case of the 19-case list: cmp-<case>
  (check.sh REF_MODE=NO with the CUDA binary: EXPECT lines, wall NO/YES = speedup, PHYS_SCALE diffs) + nf-<case>
  (check_noisefloor.sh BIN=cuda BIN_STRICT=strict, K=10 = the GPU accuracy gate); EDGE=atomic|color variants on
  invwedge_ausm/super_cat; G7_SUMMARY.txt table + ledger/PERF lines.
- loop_pre_round.sh now archives/launches g7_all.sh into validation_logs/2026-11-28_G7-all/.
Next heavy item (Claude, next round): zero-copy 2(a) remainder: device force integration (Pressure_Forces) so the
steady-iteration boundary Primitive DtoH (5.3e4 B invwedge_ausm) drops to scalars. Do not request it; it is queued.

Agent: do next (ONE step per session; then commit and end the session)
0. FIRST, every session: `bash TestCases/kokkos_nemo/loop_pre_round.sh`. "queue running" -> end the session.
   "GPU BUSY" in validation_logs/2026-11-28_G7-all/QUEUE_STATUS.txt is normal while the LLM holds the GPU: end the session.
   "BUILD FAILED" -> read build-g7-r1.log, fix the compile error (smallest change, nvcc rules), commit, delete that
   line from QUEUE_STATUS.txt, rerun loop_pre_round.sh.
1. Queue finished: one validation_logs/INDEX.md row per END line (build-g7, cmp-*, nf-*, edge variants); paste
   G7_SUMMARY.txt table into KOKKOS_PROGRESS.md; `git add -f validation_logs/2026-11-28_G7-all/G7_*.txt`; commit.
2. Any cmp-* with `expected stage line missing` or exit!=0, or nf-* `NOISEFLOOR OVERALL: FAIL`: rerun that case on the
   STRICT binary (`BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 check.sh <case>` -> g1-<case>-strict-r1.log in the
   same dir). Strict bitwise + GPU NF FAIL = GPU-only issue: request `HEAVY: G7: <case> NF ratio <r>, see <log>`.
   A missing EXPECT line only on the GPU = report the `got:` lines in KOKKOS_PROGRESS.md (do not change code).
3. All green: last line of KOKKOS_PROGRESS.md `READY FOR REVIEW MERGE: g7-all — <cases PASS / speedups>` (script
   merge only; timings recorded in VALIDATION_LOG "GPU runs").
Madan (V100): timings are only meaningful with the LLM stopped. Stop it, then from the repo root:
`OUT=$PWD/validation_logs/2026-11-28_G7-all-timing BUILD=1 bash TestCases/kokkos_nemo/g7_all.sh` (≈2-4 h), and commit
that dir (or leave it for the agent to archive).

## 2026-11-28 — review 46 (MERGED 4.6-PeriodicLim + limValid fix + 2(a)-bndsync; Dev: zero-copy 2(b))
Reviewed: f7ea718268. Merged into su2kokkos acd29c6 (+ 3fb779a port-plan matrix): the 6 code files (Lim hunks of 60a160f,
9054ef3 limValid fix, 0ec62f5 bndsync), check.sh/noisefloor keys, invper_lim.cfg, VALIDATION_LOG row. Gap noted:
invwedge_roe _hostlim (SU2_KOKKOS_NEMO_HOST=lim) r1 printed the DEVICE limiter (env not applied in that run) -> the
host-limiter + device-upwind path was not exercised; rerun it (step 4 below).
Dev code this round (g++ -fsyntax-only OK, not built/run):
- CNEMOKokkosStages.cpp DeviceSymmetryEnabled(): device symmetry/Euler-wall gradient correction is now the DEFAULT
  (KernelSymmetry is statement-identical to detail::correctGradient -> bitwise in strict; ULP-close under fast-math,
  noise-floor gated). SU2_KOKKOS_NEMO_DEVICE_SYM=0 = old host correction + symmetry-row staging (control).
  Removes the per-iteration Download/UploadSymmetryRows(+Aux) on every case with a symmetry/Euler marker.
- CNEMOEulerSolver.cpp setup report: new line `[KOKKOS_NEMO] stage symmetry gradient correction (2(b)): device ...|host ...`.
- check.sh EXPECT keys _sym/_symgg/_symab/_symoff; TestCases/kokkos_nemo/sym_queue.sh (detached, resumable);
  loop_pre_round.sh now launches/archives sym_queue.sh (dir validation_logs/2026-11-28_zc2b-devsym/).

Agent: do next (ONE step per session; then commit and end the session)
0. FIRST, every session: `bash TestCases/kokkos_nemo/loop_pre_round.sh`. "queue running" -> end the session.
   "BUILD FAILED" -> fix the compile error (smallest change), commit, `rm validation_logs/2026-11-28_zc2b-devsym/.build-sym*.done`.
1. Queue finished -> one validation_logs/INDEX.md row per END line of QUEUE_STATUS.txt (steps: build-sym, build-sym-serial,
   g1-sym (invwedge_ausm axi_visccone super_cat supin_visc), g1-symgg (GREEN_GAUSS), ab-sym (STAGE_VERIFY), g1-symoff
   (DEVICE_SYM=0 control), ledger-sym, g1-sym-regress (19 cases), nf-sym-{invwedge_ausm,super_cat,invwedge_mg}); paste the
   two ledger lines (_sym vs _symoff steady-iteration HtoD/DtoH) into KOKKOS_PROGRESS.md; commit.
2. Any FAIL: rerun that case with SU2_KOKKOS_STAGE_VERIFY=1 (same env/RUN_TAG) -> <name>-sv-r1.log in the same dir,
   paste <=20 StageCompare lines in KOKKOS_PROGRESS.md, commit. Wrong EXPECT string = fix it yourself.
   Noise-floor ratio > 10 on a case = request `HEAVY: zc2b-devsym: NF <case> ratio <r>, see <log>` (do not change code).
3. Hostlim rerun (gap above): `BIN=$STRICT REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 RUN_TAG=_hostlim SU2_KOKKOS_NEMO_HOST=lim
   bash TestCases/kokkos_nemo/check.sh invwedge_roe > validation_logs/2026-11-28_zc2b-devsym/g1-hostlim-r2.log 2>&1`;
   it must print `stage limiter (VENKATAKRISHNAN): host (SU2_KOKKOS_NEMO_HOST)`. If the device limiter is printed,
   find why check.sh drops SU2_KOKKOS_NEMO_HOST (hostenv line ~131) and fix it; INDEX row; commit.
4. All green: last line of KOKKOS_PROGRESS.md `READY FOR REVIEW MERGE: zc2b-devsym — <one-line results>`.
Madan (optional, V100): GPU timing of devsym: CUDA build, `RUN_TAG=_sym check.sh invwedge_ausm` and
`RUN_TAG=_symoff SU2_KOKKOS_NEMO_DEVICE_SYM=0 check.sh invwedge_ausm` -> validation_logs/2026-11-28_zc2b-devsym/g7-sym-v100-r1.log.

## 2026-11-28 — review 45 (request 20261128T093954 had an EMPTY reason; nothing merged)
Reviewed: de3f10d7ff (only loop autosaves; rounds 215-222 rc=1, no progress; the validation queue was NEVER launched:
no QUEUE_STATUS.txt in either validation_logs dir). No new heavy code: the 2 dev items (limValid fix 9054ef3b25,
zc2a-bndsync 0ec62f5abb) are still untested.
Dev this round (scripts, bash -n OK): TestCases/kokkos_nemo/loop_pre_round.sh — run by local_agent_loop.sh before
every round (needs a loop restart): launches limfix_build_and_run.sh detached if no queue is running/finished, and
force-adds + commits a finished queue dir's logs. You no longer need to launch anything yourself.

Agent: do next (ONE step per session; then commit and end the session)
0. FIRST, every session: `bash TestCases/kokkos_nemo/loop_pre_round.sh` (one command; it launches or reports the queue).
   If it prints "queue running": end the session immediately. That is correct behaviour, not a stall.
1-5. Unchanged: review 44 steps 2-5 below (INDEX rows per finished step; StageVerify on a FAIL; then
   `READY FOR REVIEW MERGE: ...` with a non-empty reason).

## 2026-11-28 — review 44 (request 20261128T072358 had an EMPTY reason; nothing merged; stall fixed)
Reviewed: 550bcc800c (only loop autosaves; rounds 206-214 no progress). Older sections (41-43, Madan's
2026-11-28 priority order) moved verbatim to REVIEW_NOTES_ARCHIVE.md; KOKKOS_PROGRESS log rounds 148-214 moved
to KOKKOS_PROGRESS_ARCHIVE.md (tail -40 was 100% loop lines, so you saw no state). Priority order unchanged:
finish 4.6-PeriodicLim (limValid fix) -> zero-copy 2(a) bndsync -> 2(b) symmetry -> g7_all.sh. No new heavy code
this round: 2 dev items at HEAD are still untested.
Dev this round (scripts only, bash -n OK): TestCases/kokkos_nemo/bnd_queue.sh = review-42 B1-B5 as a detached,
resumable queue (builds, g1-bnd, g1-bndall, B3 history diff `HIST ... IDENTICAL`, B4 ledger, 13-case regress);
limfix_build_and_run.sh now runs bnd_queue.sh after the limfix queue finishes. local_agent_loop.sh LOOP HINT text
now says "do the first unfinished step / a running queue is not a stall" (applies after the loop restarts).
S below = BIN=<strict> REF_MODE=HOST RES_TOL=0 FIELD_TOL=0 (already inside the queues).

Agent: do next (ONE step per session; then commit and end the session)
1. `pgrep -af queue; tail -3 validation_logs/2026-11-28_4.6-PeriodicLim-fix/QUEUE_STATUS.txt validation_logs/2026-11-28_zc2a-bndsync/QUEUE_STATUS.txt`
   - nothing running and not both "QUEUE FINISHED" -> launch DETACHED and end the session:
     `setsid nohup bash TestCases/kokkos_nemo/limfix_build_and_run.sh > /dev/null 2>&1 < /dev/null &`
     (resumable: finished steps are skipped; build is a no-op if up to date)
   - running -> end the session. "BUILD FAILED" -> fix the compile error (smallest change), commit, delete the
     .build*.done markers in that dir, relaunch.
2. limfix dir has "QUEUE FINISHED": `git add -f validation_logs/2026-11-28_4.6-PeriodicLim-fix/` (*.log, BUILD_HEAD.txt,
   QUEUE_STATUS.txt), one validation_logs/INDEX.md row per step (copy the END line result), commit.
3. bndsync dir has "QUEUE FINISHED": same for validation_logs/2026-11-28_zc2a-bndsync/; paste the two ledger
   "sync boundary" byte lines (_bnd vs _bndall, from ledger-bnd-r1.log) into KOKKOS_PROGRESS.md; commit.
4. Any END line without "OVERALL: PASS" (or HIST not IDENTICAL): rerun that one case with SU2_KOKKOS_STAGE_VERIFY=1
   (S, same env/RUN_TAG) -> <name>-sv-r1.log in the same dir, paste <=20 StageCompare lines in KOKKOS_PROGRESS.md,
   commit, then request `HEAVY: <item>: <case> FAIL, see <log>`. A wrong EXPECT string = fix it yourself.
5. All green: last line of KOKKOS_PROGRESS.md
   `READY FOR REVIEW MERGE: 4.6-PeriodicLim + limValid fix + zc2a-bndsync — <one-line results>`
   (or `MERGE: 4.6-PeriodicLim + limValid fix — …` if only that is green). Never request with an empty reason.
Madan (optional, V100, after step 3): GPU timing of bndsync — CUDA build, axi_visccone RUN_TAG=_bnd and
_bndall (SU2_KOKKOS_NEMO_BND_ALL=1); archive both logs in validation_logs/2026-11-28_zc2a-bndsync/g7-bnd-v100-r1.log.
