namespace {
/*--- GPU ILU (2026-12-01): kernels of SU2_KOKKOS_ILU_APPLY=jacobi (free functions: nvcc extended lambdas are not
 *    allowed in private member functions). Jacobi-iterated triangular solves on the exact ILU(0) factors:
 *      forward  L y = b (unit lower):  y^{s}_i = b_i - sum_{j<i} L_ij y^{s-1}_j,           y^0 = b
 *      backward U x = y:               x^{s}_i = Dinv_i (y_i - sum_{j>i} U_ij x^{s-1}_j),  x^0 = Dinv y
 *    (the diagonal block of U is stored inverted). 2*S launches per apply: the first forward sweep reads b directly,
 *    the last forward sweep also writes x^0 = Dinv y, and the backward ping-pong ends in the output vector.
 *    No explicit fence: the consumer kernels run in order on the same execution-space instance.
 *    Kernel variants (SU2_KOKKOS_ILU_JAC_KERNEL):
 *      row  - one thread per row, runtime block size (reference of the variants)
 *      rowt - one thread per row, compile-time block size NB (5..13; registers instead of local-memory arrays)
 *      team - TeamPolicy: SU2_KOKKOS_ILU_JAC_ROWS rows per team, block components a over SU2_KOKKOS_ILU_JAC_VEC
 *             vector lanes (adjacent lanes read adjacent block rows), Dinv product through team scratch.
 *    All variants perform the same arithmetic per component in the same order (FP64, no reassociation). ---*/
struct ILUJacobiTuning {
  int kernel = 2;  /*--- 0 row, 1 rowt, 2 team ---*/
  int rows = 8;    /*--- rows per team (team size) ---*/
  int vec = 16;    /*--- vector length (power of 2) ---*/
};

ILUJacobiTuning ILUJacobiTune() {
  static const ILUJacobiTuning t = [] {
    ILUJacobiTuning r;
    if (const char* k = std::getenv("SU2_KOKKOS_ILU_JAC_KERNEL")) {
      const std::string s(k);
      if (s == "row") r.kernel = 0;
      else if (s == "rowt") r.kernel = 1;
      else if (s == "team") r.kernel = 2;
      else SU2_MPI::Error("SU2_KOKKOS_ILU_JAC_KERNEL must be row, rowt or team.", CURRENT_FUNCTION);
    }
    if (const char* v = std::getenv("SU2_KOKKOS_ILU_JAC_ROWS")) r.rows = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("SU2_KOKKOS_ILU_JAC_VEC")) r.vec = std::max(1, std::atoi(v));
    if ((r.vec & (r.vec - 1)) != 0) SU2_MPI::Error("SU2_KOKKOS_ILU_JAC_VEC must be a power of 2.", CURRENT_FUNCTION);
    return r;
  }();
  return t;
}

/*! \brief One row of a forward sweep, thread-per-row; NB > 0 compile-time block size, NB == 0 runtime (bsz). */
template <class T, int NB>
KOKKOS_INLINE_FUNCTION void JacFwdRow(unsigned long i, const T* factors, const unsigned long* rows,
                                      const unsigned long* diag, const unsigned long* cols, const T* b,
                                      const T* yo, T* yn, T* z, unsigned long bsz_rt) {
  constexpr unsigned long CAP = NB > 0 ? NB : ILU_MAX_BLOCK;
  const unsigned long bsz = NB > 0 ? NB : bsz_rt, bent = bsz * bsz;
  T acc[CAP];
  for (unsigned long a = 0; a < bsz; ++a) acc[a] = b[i * bsz + a];
  for (auto idx = rows[i]; idx < diag[i]; ++idx) {
    const unsigned long j = cols[idx];
    const T* blk = factors + idx * bent;
    for (unsigned long a = 0; a < bsz; ++a) {
      T v = 0;
      for (unsigned long c = 0; c < bsz; ++c) v += blk[a * bsz + c] * yo[j * bsz + c];
      acc[a] -= v;
    }
  }
  for (unsigned long a = 0; a < bsz; ++a) yn[i * bsz + a] = acc[a];
  if (z != nullptr) { /*--- fused x^0 = Dinv y ---*/
    const T* dinv = factors + diag[i] * bent;
    for (unsigned long a = 0; a < bsz; ++a) {
      T v = 0;
      for (unsigned long c = 0; c < bsz; ++c) v += dinv[a * bsz + c] * acc[c];
      z[i * bsz + a] = v;
    }
  }
}

/*! \brief One row of a backward sweep, thread-per-row. */
template <class T, int NB>
KOKKOS_INLINE_FUNCTION void JacBwdRow(unsigned long i, const T* factors, const unsigned long* rows,
                                      const unsigned long* diag, const unsigned long* cols, const T* y,
                                      const T* xo, T* xn, unsigned long nPD, unsigned long bsz_rt) {
  constexpr unsigned long CAP = NB > 0 ? NB : ILU_MAX_BLOCK;
  const unsigned long bsz = NB > 0 ? NB : bsz_rt, bent = bsz * bsz;
  T rhs[CAP];
  for (unsigned long a = 0; a < bsz; ++a) rhs[a] = y[i * bsz + a];
  for (auto idx = diag[i] + 1; idx < rows[i + 1]; ++idx) {
    const unsigned long j = cols[idx];
    if (j >= nPD) break; /*--- halo columns are not part of the local triangular solve ---*/
    const T* blk = factors + idx * bent;
    for (unsigned long a = 0; a < bsz; ++a) {
      T v = 0;
      for (unsigned long c = 0; c < bsz; ++c) v += blk[a * bsz + c] * xo[j * bsz + c];
      rhs[a] -= v;
    }
  }
  const T* dinv = factors + diag[i] * bent;
  for (unsigned long a = 0; a < bsz; ++a) {
    T v = 0;
    for (unsigned long c = 0; c < bsz; ++c) v += dinv[a * bsz + c] * rhs[c];
    xn[i * bsz + a] = v;
  }
}

/*! \brief Complete Jacobi ILU apply for one block size (NB == 0: runtime). */
template <class T, int NB>
void ILUJacobiApplyNB(const T* factors, const unsigned long* rows, const unsigned long* diag,
                      const unsigned long* cols, const T* b, T* out, T* tmp, unsigned long nPD,
                      unsigned long bsz, int nsweep, const ILUJacobiTuning& tune) {
  using exec_space = Kokkos::DefaultExecutionSpace;
  using team_policy = Kokkos::TeamPolicy<exec_space>;
  using member_type = typename team_policy::member_type;
  using scratch_view = Kokkos::View<T*, typename exec_space::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  const unsigned long n = nPD * bsz, bent = bsz * bsz;
  T* Y[2] = {tmp, tmp + n};
  T* Z = tmp + 2 * n;
  const bool team = (tune.kernel == 2);
  const int R = tune.rows, V = tune.vec;
  const long league = static_cast<long>((nPD + R - 1) / R);
  const size_t scratch_bytes = scratch_view::shmem_size(static_cast<size_t>(R) * bsz);

  /*--- forward sweeps ---*/
  const T* yo = b;
  for (int s = 0; s < nsweep; ++s) {
    T* yn = Y[s % 2];
    T* zz = (s == nsweep - 1) ? Z : nullptr;
    if (!team) {
      Kokkos::parallel_for("ILUJacobiFwd", Kokkos::RangePolicy<exec_space>(0, nPD), KOKKOS_LAMBDA(const unsigned long i) {
        JacFwdRow<T, NB>(i, factors, rows, diag, cols, b, yo, yn, zz, bsz);
      });
    } else {
      Kokkos::parallel_for("ILUJacobiFwdTeam", team_policy(league, R, V).set_scratch_size(0, Kokkos::PerTeam(scratch_bytes)),
        KOKKOS_LAMBDA(const member_type& m) {
          const unsigned long tr = m.team_rank();
          const unsigned long i = static_cast<unsigned long>(m.league_rank()) * R + tr;
          const bool active = i < nPD;
          scratch_view sh(m.team_scratch(0), static_cast<size_t>(R) * bsz);
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(m, bsz), [&](const unsigned long a) {
            if (!active) return;
            T acc = b[i * bsz + a];
            for (auto idx = rows[i]; idx < diag[i]; ++idx) {
              const unsigned long j = cols[idx];
              const T* blk = factors + idx * bent + a * bsz;
              T v = 0;
              for (unsigned long c = 0; c < (NB > 0 ? NB : bsz); ++c) v += blk[c] * yo[j * bsz + c];
              acc -= v;
            }
            yn[i * bsz + a] = acc;
            sh(tr * bsz + a) = acc;
          });
          if (zz != nullptr) {
            m.team_barrier();
            Kokkos::parallel_for(Kokkos::ThreadVectorRange(m, bsz), [&](const unsigned long a) {
              if (!active) return;
              const T* dinv = factors + diag[i] * bent + a * bsz;
              T v = 0;
              for (unsigned long c = 0; c < (NB > 0 ? NB : bsz); ++c) v += dinv[c] * sh(tr * bsz + c);
              zz[i * bsz + a] = v;
            });
          }
        });
    }
    yo = yn;
  }
  const T* y = yo;

  /*--- backward sweeps: x^0 = Z; write targets alternate so that the last sweep writes out ---*/
  T* W = (y == Y[0]) ? Y[1] : Y[0]; /*--- the forward buffer not holding the final y ---*/
  const T* xo = Z;
  for (int s = 1; s <= nsweep; ++s) {
    T* xn = ((nsweep - s) % 2 == 0) ? out : W;
    if (!team) {
      Kokkos::parallel_for("ILUJacobiBwd", Kokkos::RangePolicy<exec_space>(0, nPD), KOKKOS_LAMBDA(const unsigned long i) {
        JacBwdRow<T, NB>(i, factors, rows, diag, cols, y, xo, xn, nPD, bsz);
      });
    } else {
      Kokkos::parallel_for("ILUJacobiBwdTeam", team_policy(league, R, V).set_scratch_size(0, Kokkos::PerTeam(scratch_bytes)),
        KOKKOS_LAMBDA(const member_type& m) {
          const unsigned long tr = m.team_rank();
          const unsigned long i = static_cast<unsigned long>(m.league_rank()) * R + tr;
          const bool active = i < nPD;
          scratch_view sh(m.team_scratch(0), static_cast<size_t>(R) * bsz);
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(m, bsz), [&](const unsigned long a) {
            if (!active) return;
            T rhs = y[i * bsz + a];
            for (auto idx = diag[i] + 1; idx < rows[i + 1]; ++idx) {
              const unsigned long j = cols[idx];
              if (j >= nPD) break;
              const T* blk = factors + idx * bent + a * bsz;
              T v = 0;
              for (unsigned long c = 0; c < (NB > 0 ? NB : bsz); ++c) v += blk[c] * xo[j * bsz + c];
              rhs -= v;
            }
            sh(tr * bsz + a) = rhs;
          });
          m.team_barrier();
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(m, bsz), [&](const unsigned long a) {
            if (!active) return;
            const T* dinv = factors + diag[i] * bent + a * bsz;
            T v = 0;
            for (unsigned long c = 0; c < (NB > 0 ? NB : bsz); ++c) v += dinv[c] * sh(tr * bsz + c);
            xn[i * bsz + a] = v;
          });
        });
    }
    xo = xn;
  }
}

/*! \brief Dispatch on block size: compile-time NB for 5..13 (NEMO N2 / AIR-5 2D/3D), runtime otherwise or for "row". */
template <class T>
void ILUJacobiKernels(const T* factors, const unsigned long* rows, const unsigned long* diag,
                      const unsigned long* cols, const T* b, T* out, T* tmp, unsigned long nPD,
                      unsigned long bsz, int nsweep, const ILUJacobiTuning& tune) {
#define SU2_ILUJAC_CASE(N) case N: ILUJacobiApplyNB<T, N>(factors, rows, diag, cols, b, out, tmp, nPD, bsz, nsweep, tune); return;
  if (tune.kernel != 0) {
    switch (bsz) {
      SU2_ILUJAC_CASE(5) SU2_ILUJAC_CASE(6) SU2_ILUJAC_CASE(7) SU2_ILUJAC_CASE(8) SU2_ILUJAC_CASE(9)
      SU2_ILUJAC_CASE(10) SU2_ILUJAC_CASE(11) SU2_ILUJAC_CASE(12) SU2_ILUJAC_CASE(13)
      default: break;
    }
  }
#undef SU2_ILUJAC_CASE
  ILUJacobiApplyNB<T, 0>(factors, rows, diag, cols, b, out, tmp, nPD, bsz, nsweep, tune);
}
}  // namespace

