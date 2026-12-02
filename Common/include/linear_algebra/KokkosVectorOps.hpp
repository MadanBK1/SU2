/*!
 * \file KokkosVectorOps.hpp
 * \brief Device-resident vector primitives used by Kokkos linear solvers.
 */

#pragma once

#ifdef HAVE_KOKKOS

#include <Kokkos_Core.hpp>
#include <cmath>
#include <type_traits>
#include <vector>
#include <cstddef>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <utility>

#include "CSysVector.hpp"
#include "../parallelization/mpi_structure.hpp"

namespace KokkosLinearAlgebra {

template <class ScalarType>
using ExecSpace = Kokkos::DefaultExecutionSpace;

template <class ScalarType>
using RangePolicy = Kokkos::RangePolicy<ExecSpace<ScalarType>, Kokkos::IndexType<unsigned long>>;

template <class ScalarType>
inline void AssertSameSize(const CSysVector<ScalarType>& x, const CSysVector<ScalarType>& y, const char* where) {
#ifndef NDEBUG
  if (x.GetLocSize() != y.GetLocSize()) SU2_MPI::Error("Kokkos vector size mismatch.", where);
#else
  (void)x;
  (void)y;
  (void)where;
#endif
}

template <class ScalarType>
inline auto MPIDatatype() {
  static_assert(std::is_same_v<ScalarType, float> || std::is_same_v<ScalarType, double>,
                "Kokkos linear vector reductions currently support float and double.");
  if constexpr (std::is_same_v<ScalarType, float>)
    return MPI_FLOAT;
  else
    return MPI_DOUBLE;
}

template <class ScalarType>
inline void Fill(CSysVector<ScalarType>& x, ScalarType value, bool fence = false) {
  const auto n = x.GetLocSize();
  if (n == 0) return;
  auto* px = x.GetDevicePointer();
  Kokkos::parallel_for("SU2::KokkosVectorFill", RangePolicy<ScalarType>(0ul, n),
                       KOKKOS_LAMBDA(const unsigned long i) { px[i] = value; });
  if (fence) Kokkos::fence("SU2::KokkosVectorFill complete");
}

template <class ScalarType>
inline void Copy(const CSysVector<ScalarType>& x, CSysVector<ScalarType>& y, bool fence = false) {
  AssertSameSize(x, y, CURRENT_FUNCTION);
  const auto n = x.GetLocSize();
  if (n == 0) return;
  const auto* px = x.GetDevicePointer();
  auto* py = y.GetDevicePointer();
  Kokkos::parallel_for("SU2::KokkosVectorCopy", RangePolicy<ScalarType>(0ul, n),
                       KOKKOS_LAMBDA(const unsigned long i) { py[i] = px[i]; });
  if (fence) Kokkos::fence("SU2::KokkosVectorCopy complete");
}

template <class ScalarType>
inline void Scale(CSysVector<ScalarType>& x, ScalarType alpha, bool fence = false) {
  const auto n = x.GetLocSize();
  if (n == 0) return;
  auto* px = x.GetDevicePointer();
  Kokkos::parallel_for("SU2::KokkosVectorScale", RangePolicy<ScalarType>(0ul, n),
                       KOKKOS_LAMBDA(const unsigned long i) { px[i] *= alpha; });
  if (fence) Kokkos::fence("SU2::KokkosVectorScale complete");
}

template <class ScalarType>
inline void AXPY(CSysVector<ScalarType>& y, ScalarType alpha, const CSysVector<ScalarType>& x,
                 bool fence = false) {
  AssertSameSize(x, y, CURRENT_FUNCTION);
  const auto n = y.GetLocSize();
  if (n == 0) return;
  const auto* px = x.GetDevicePointer();
  auto* py = y.GetDevicePointer();
  Kokkos::parallel_for("SU2::KokkosVectorAXPY", RangePolicy<ScalarType>(0ul, n),
                       KOKKOS_LAMBDA(const unsigned long i) { py[i] += alpha * px[i]; });
  if (fence) Kokkos::fence("SU2::KokkosVectorAXPY complete");
}

template <class ScalarType>
inline void AXPBY(CSysVector<ScalarType>& y, ScalarType alpha, const CSysVector<ScalarType>& x, ScalarType beta,
                  bool fence = false) {
  AssertSameSize(x, y, CURRENT_FUNCTION);
  const auto n = y.GetLocSize();
  if (n == 0) return;
  const auto* px = x.GetDevicePointer();
  auto* py = y.GetDevicePointer();
  Kokkos::parallel_for("SU2::KokkosVectorAXPBY", RangePolicy<ScalarType>(0ul, n),
                       KOKKOS_LAMBDA(const unsigned long i) { py[i] = alpha * px[i] + beta * py[i]; });
  if (fence) Kokkos::fence("SU2::KokkosVectorAXPBY complete");
}

template <class ScalarType>
inline void LinearCombination(CSysVector<ScalarType>& y, ScalarType alpha, const CSysVector<ScalarType>& x,
                              ScalarType beta, const CSysVector<ScalarType>& z, bool fence = false) {
  AssertSameSize(x, y, CURRENT_FUNCTION);
  AssertSameSize(z, y, CURRENT_FUNCTION);
  const auto n = y.GetLocSize();
  if (n == 0) return;
  const auto* px = x.GetDevicePointer();
  const auto* pz = z.GetDevicePointer();
  auto* py = y.GetDevicePointer();
  Kokkos::parallel_for("SU2::KokkosVectorLinearCombination", RangePolicy<ScalarType>(0ul, n),
                       KOKKOS_LAMBDA(const unsigned long i) { py[i] = alpha * px[i] + beta * pz[i]; });
  if (fence) Kokkos::fence("SU2::KokkosVectorLinearCombination complete");
}

template <class ScalarType>
inline ScalarType LocalDot(const CSysVector<ScalarType>& x, const CSysVector<ScalarType>& y) {
  AssertSameSize(x, y, CURRENT_FUNCTION);
  const auto n = x.GetNElmDomain();
  if (n == 0) return ScalarType(0);
  const auto* px = x.GetDevicePointer();
  const auto* py = y.GetDevicePointer();
  ScalarType local = 0;
  Kokkos::parallel_reduce(
      "SU2::KokkosVectorDot", RangePolicy<ScalarType>(0ul, n),
      KOKKOS_LAMBDA(const unsigned long i, ScalarType& update) { update += px[i] * py[i]; }, local);
  return local;
}

template <class ScalarType>
inline ScalarType Dot(const CSysVector<ScalarType>& x, const CSysVector<ScalarType>& y, bool global_reduce = true) {
  ScalarType local = LocalDot(x, y);
  if (!global_reduce || SU2_MPI::GetSize() == 1) return local;

  ScalarType global = 0;
  using MPIWrapper = typename SelectMPIWrapper<ScalarType>::W;
  MPIWrapper::Allreduce(&local, &global, 1, MPIDatatype<ScalarType>(), MPI_SUM, SU2_MPI::GetComm());
  return global;
}

template <class ScalarType>
inline ScalarType Norm(const CSysVector<ScalarType>& x, bool global_reduce = true) {
  /*--- R3: CPU CSysVector::norm() semantics, sqrt(dot): a NaN / Inf residual propagates to the convergence test
   *    instead of being masked to 0 (which could stop a Krylov solve as "converged"). Identical for finite values
   *    (a sum of squares is >= 0, sqrt(0) = 0). ---*/
  const ScalarType value = Dot(x, x, global_reduce);
  return std::sqrt(value);
}

/*! \brief Per-variable squared 2-norms over the domain blocks (global sum), for the adaptive linear tolerance
 *         (SU2_LINSOL_TOL=ew). One reduction per variable; the vector is read on the device. */
template <class ScalarType>
inline std::vector<ScalarType> PerVarSquaredNorms(const CSysVector<ScalarType>& x) {
  const unsigned long nv = x.GetNVar(), nb = x.GetNBlkDomain();
  std::vector<ScalarType> local(nv, ScalarType(0)), global(nv, ScalarType(0));
  const auto* px = x.GetDevicePointer();
  for (unsigned long v = 0; v < nv; ++v) {
    ScalarType s = 0;
    if (nb > 0)
      Kokkos::parallel_reduce(
          "SU2::KokkosPerVarNorm", RangePolicy<ScalarType>(0ul, nb),
          KOKKOS_LAMBDA(const unsigned long i, ScalarType& u) { u += px[i * nv + v] * px[i * nv + v]; }, s);
    local[v] = s;
  }
  if (SU2_MPI::GetSize() == 1) return local;
  using MPIWrapper = typename SelectMPIWrapper<ScalarType>::W;
  MPIWrapper::Allreduce(local.data(), global.data(), static_cast<int>(nv), MPIDatatype<ScalarType>(), MPI_SUM,
                        SU2_MPI::GetComm());
  return global;
}

/*!
 * \brief Compute V[0:n]^T w with one MPI reduction for all coefficients.
 *
 * Local dot products remain device reductions.  The important first-stage
 * optimization is that the n scalar results are communicated with one
 * MPI_Allreduce instead of n separate collective operations.
 *
 * This mirrors the communication semantics of CSysVector::multiDot while
 * keeping the Krylov vectors device-resident.
 */
/*--- Refinement B (2026-12-01): fused Gram-Schmidt kernels. MultiDot = one array reduction (one launch, one
 *    device->host result copy) instead of n LocalDot calls; MultiAXPY = one kernel instead of n AXPY launches.
 *    Per entry the arithmetic and its order are those of the loops (Serial: bitwise identical).
 *    SU2_KOKKOS_MULTIDOT=loop restores the n-call loops. ---*/
namespace detail {

inline bool MultiDotFused() {
  static const bool fused = [] {
    const char* e = std::getenv("SU2_KOKKOS_MULTIDOT");
    return !(e != nullptr && std::string(e) == "loop");
  }();
  return fused;
}

/*! \brief Grow-only per-thread device table (+ pinned host side) of vector pointers and coefficients. */
template <class ScalarType>
struct GramSchmidtTable {
  Kokkos::View<std::uintptr_t*> ptr;
  Kokkos::View<std::uintptr_t*, Kokkos::SharedHostPinnedSpace> hptr;
  Kokkos::View<ScalarType*> coef;
  Kokkos::View<ScalarType*, Kokkos::SharedHostPinnedSpace> hcoef;
  std::size_t valid = 0; /*!< R3: device ptr[0, valid) == hptr[0, valid) (pointer-table cache) */

  static GramSchmidtTable& Get(std::size_t n) {
    static thread_local GramSchmidtTable* table = nullptr;
    if (table == nullptr) {
      table = new GramSchmidtTable();
      GramSchmidtTable** slot = &table;
      Kokkos::push_finalize_hook([slot]() {
        delete *slot;
        *slot = nullptr;
      });
    }
    if (table->ptr.extent(0) < n) {
      const auto cap = std::max<std::size_t>(n, 32);
      table->ptr = decltype(ptr)(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("SU2::GS_ptr")), cap);
      table->hptr = decltype(hptr)(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("SU2::GS_hptr")), cap);
      table->coef = decltype(coef)(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("SU2::GS_coef")), cap);
      table->hcoef = decltype(hcoef)(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("SU2::GS_hcoef")), cap);
      table->valid = 0;
    }
    return *table;
  }

  /*! \brief R3: upload only the entries whose vector address changed (the Krylov basis keeps its addresses, so a
   *         GMRES iteration uploads one new pointer, and MultiAXPY after MultiDot uploads nothing). */
  void UploadPointers(const std::vector<CSysVector<ScalarType>>& V, std::size_t n) {
    std::size_t first = std::min(valid, n);
    for (std::size_t k = 0; k < first; ++k) {
      if (hptr(k) != reinterpret_cast<std::uintptr_t>(V[k].GetDevicePointer())) {
        first = k;
        break;
      }
    }
    if (first >= n) return;
    for (std::size_t k = first; k < n; ++k) hptr(k) = reinterpret_cast<std::uintptr_t>(V[k].GetDevicePointer());
    Kokkos::deep_copy(Kokkos::subview(ptr, std::make_pair(first, n)), Kokkos::subview(hptr, std::make_pair(first, n)));
    valid = std::max(valid, n);
  }
};

/*! \brief Array reduction update[k] += V_k[i] * w[i] (runtime length; class functor for nvcc). */
template <class ScalarType>
struct MultiDotFunctor {
  using value_type = ScalarType[];
  using size_type = std::size_t;
  size_type value_count;
  const std::uintptr_t* ptrs;
  const ScalarType* w;

  KOKKOS_INLINE_FUNCTION void operator()(const unsigned long i, ScalarType* update) const {
    const ScalarType wi = w[i];
    for (size_type k = 0; k < value_count; ++k) update[k] += reinterpret_cast<const ScalarType*>(ptrs[k])[i] * wi;
  }
  KOKKOS_INLINE_FUNCTION void init(ScalarType* update) const {
    for (size_type k = 0; k < value_count; ++k) update[k] = 0;
  }
  KOKKOS_INLINE_FUNCTION void join(ScalarType* dst, const ScalarType* src) const {
    for (size_type k = 0; k < value_count; ++k) dst[k] += src[k];
  }
};

/*! \brief w[i] += alpha_k * V_k[i] for k = 0..n-1 in order (same per-entry sequence as n AXPY calls). */
template <class ScalarType>
struct MultiAXPYFunctor {
  std::size_t n;
  const std::uintptr_t* ptrs;
  const ScalarType* alpha;
  ScalarType* w;

  KOKKOS_INLINE_FUNCTION void operator()(const unsigned long i) const {
    ScalarType wi = w[i];
    for (std::size_t k = 0; k < n; ++k) wi += alpha[k] * reinterpret_cast<const ScalarType*>(ptrs[k])[i];
    w[i] = wi;
  }
};

}  // namespace detail

template <class ScalarType>
inline std::vector<ScalarType> MultiDot(const std::vector<CSysVector<ScalarType>>& V,
                                        std::size_t n,
                                        const CSysVector<ScalarType>& w,
                                        bool global_reduce = true) {
  std::vector<ScalarType> local(n, ScalarType(0));

  if (!detail::MultiDotFused()) {
    for (std::size_t k = 0; k < n; ++k) {
      local[k] = LocalDot(V[k], w);
    }
  } else if (n > 0) {
    for (std::size_t k = 0; k < n; ++k) AssertSameSize(V[k], w, CURRENT_FUNCTION);
    const auto m = w.GetNElmDomain();
    if (m > 0) {
      auto& table = detail::GramSchmidtTable<ScalarType>::Get(n);
      table.UploadPointers(V, n);
      const detail::MultiDotFunctor<ScalarType> f{n, table.ptr.data(), w.GetDevicePointer()};
      Kokkos::parallel_reduce("SU2::KokkosVectorMultiDot", RangePolicy<ScalarType>(0ul, m), f,
                              Kokkos::View<ScalarType*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(local.data(), n));
    }
  }

  if (!global_reduce || SU2_MPI::GetSize() == 1 || n == 0) return local;

  std::vector<ScalarType> global(n);

  using MPIWrapper = typename SelectMPIWrapper<ScalarType>::W;
  MPIWrapper::Allreduce(local.data(), global.data(), static_cast<int>(n),
                        MPIDatatype<ScalarType>(), MPI_SUM, SU2_MPI::GetComm());

  return global;
}

/*!
 * \brief y += sum_k alpha[k] * V[k], k = 0..n-1 in order (the CGS2 projection of GMRES); one launch.
 */
template <class ScalarType>
inline void MultiAXPY(CSysVector<ScalarType>& y, const std::vector<ScalarType>& alpha,
                      const std::vector<CSysVector<ScalarType>>& V, std::size_t n) {
  if (!detail::MultiDotFused()) {
    for (std::size_t k = 0; k < n; ++k) AXPY(y, alpha[k], V[k]);
    return;
  }
  const auto m = y.GetLocSize();
  if (n == 0 || m == 0) return;
  for (std::size_t k = 0; k < n; ++k) AssertSameSize(V[k], y, CURRENT_FUNCTION);
  auto& table = detail::GramSchmidtTable<ScalarType>::Get(n);
  table.UploadPointers(V, n);
  for (std::size_t k = 0; k < n; ++k) table.hcoef(k) = alpha[k];
  Kokkos::deep_copy(Kokkos::subview(table.coef, std::make_pair(std::size_t(0), n)),
                    Kokkos::subview(table.hcoef, std::make_pair(std::size_t(0), n)));
  const detail::MultiAXPYFunctor<ScalarType> f{n, table.ptr.data(), table.coef.data(), y.GetDevicePointer()};
  Kokkos::parallel_for("SU2::KokkosVectorMultiAXPY", RangePolicy<ScalarType>(0ul, m), f);
}

/*--- Refinement F (2026-12-01): fused BiCGSTAB kernels. Each one performs, per entry, exactly the operations of
 *    the AXPY / Scale / Dot sequence it replaces, in the same order; reductions run over the domain entries in
 *    index order (Serial: bitwise identical). Fewer launches and fewer device->host reduction syncs.
 *    SU2_KOKKOS_KRYLOV_FUSE=0 restores the unfused sequence in CSysSolve. ---*/
namespace detail {

inline bool KrylovFused() {
  static const bool fused = [] {
    const char* e = std::getenv("SU2_KOKKOS_KRYLOV_FUSE");
    return !(e != nullptr && std::string(e) == "0");
  }();
  return fused;
}

/*! \brief Two dot products a1.b1 and a2.b2 over [0, nDom) in one pass. */
template <class ScalarType>
struct Dot2Functor {
  using value_type = ScalarType[];
  using size_type = std::size_t;
  size_type value_count = 2;
  const ScalarType *a1, *b1, *a2, *b2;
  KOKKOS_INLINE_FUNCTION void operator()(const unsigned long i, ScalarType* u) const {
    u[0] += a1[i] * b1[i];
    u[1] += a2[i] * b2[i];
  }
  KOKKOS_INLINE_FUNCTION void init(ScalarType* u) const { u[0] = 0; u[1] = 0; }
  KOKKOS_INLINE_FUNCTION void join(ScalarType* d, const ScalarType* s) const { d[0] += s[0]; d[1] += s[1]; }
};

/*! \brief x += a*z; r += b*v (all local entries), then r.r and r.r0 over [0, nDom) with the updated r. */
template <class ScalarType>
struct AXPY2Dot2Functor {
  using value_type = ScalarType[];
  using size_type = std::size_t;
  size_type value_count = 2;
  ScalarType *x, *r;
  const ScalarType *z, *v, *r0;
  ScalarType a, b;
  unsigned long nDom;
  KOKKOS_INLINE_FUNCTION void operator()(const unsigned long i, ScalarType* u) const {
    x[i] += a * z[i];
    r[i] += b * v[i];
    if (i < nDom) {
      const ScalarType ri = r[i];
      u[0] += ri * ri;
      u[1] += ri * r0[i];
    }
  }
  KOKKOS_INLINE_FUNCTION void init(ScalarType* u) const { u[0] = 0; u[1] = 0; }
  KOKKOS_INLINE_FUNCTION void join(ScalarType* d, const ScalarType* s) const { d[0] += s[0]; d[1] += s[1]; }
};

template <class ScalarType>
inline void GlobalSum2(ScalarType* local) {
  if (SU2_MPI::GetSize() == 1) return;
  ScalarType global[2] = {0, 0};
  using MPIWrapper = typename SelectMPIWrapper<ScalarType>::W;
  MPIWrapper::Allreduce(local, global, 2, MPIDatatype<ScalarType>(), MPI_SUM, SU2_MPI::GetComm());
  local[0] = global[0];
  local[1] = global[1];
}

}  // namespace detail

/*!
 * \brief p = beta*(p - omega*v) + r as AXPY(p,-omega,v); Scale(p,beta); AXPY(p,1,r) in one launch.
 */
template <class ScalarType>
inline void BiCGUpdateP(CSysVector<ScalarType>& p, const CSysVector<ScalarType>& v, const CSysVector<ScalarType>& r,
                        ScalarType omega, ScalarType beta) {
  AssertSameSize(p, v, CURRENT_FUNCTION);
  AssertSameSize(p, r, CURRENT_FUNCTION);
  const auto n = p.GetLocSize();
  if (n == 0) return;
  auto* pp = p.GetDevicePointer();
  const auto* pv = v.GetDevicePointer();
  const auto* pr = r.GetDevicePointer();
  const ScalarType mo = -omega, one = ScalarType(1);
  Kokkos::parallel_for("SU2::KokkosBiCGUpdateP", RangePolicy<ScalarType>(0ul, n), KOKKOS_LAMBDA(const unsigned long i) {
    ScalarType t = pp[i];
    t += mo * pv[i];
    t *= beta;
    t += one * pr[i];
    pp[i] = t;
  });
}

/*! \brief x += a*z; r += b*v in one launch (two AXPY calls). */
template <class ScalarType>
inline void AXPY2(CSysVector<ScalarType>& x, ScalarType a, const CSysVector<ScalarType>& z, CSysVector<ScalarType>& r,
                  ScalarType b, const CSysVector<ScalarType>& v) {
  AssertSameSize(x, z, CURRENT_FUNCTION);
  AssertSameSize(r, v, CURRENT_FUNCTION);
  const auto n = x.GetLocSize();
  if (n == 0) return;
  auto* px = x.GetDevicePointer();
  auto* pr = r.GetDevicePointer();
  const auto* pz = z.GetDevicePointer();
  const auto* pv = v.GetDevicePointer();
  Kokkos::parallel_for("SU2::KokkosVectorAXPY2", RangePolicy<ScalarType>(0ul, n), KOKKOS_LAMBDA(const unsigned long i) {
    px[i] += a * pz[i];
    pr[i] += b * pv[i];
  });
}

/*! \brief {a1.b1, a2.b2} (global) with one reduction and one Allreduce. */
template <class ScalarType>
inline std::array<ScalarType, 2> Dot2(const CSysVector<ScalarType>& a1, const CSysVector<ScalarType>& b1,
                                      const CSysVector<ScalarType>& a2, const CSysVector<ScalarType>& b2) {
  AssertSameSize(a1, b1, CURRENT_FUNCTION);
  AssertSameSize(a2, b2, CURRENT_FUNCTION);
  std::array<ScalarType, 2> out = {ScalarType(0), ScalarType(0)};
  const auto n = a1.GetNElmDomain();
  if (n > 0) {
    detail::Dot2Functor<ScalarType> f;
    f.a1 = a1.GetDevicePointer(); f.b1 = b1.GetDevicePointer();
    f.a2 = a2.GetDevicePointer(); f.b2 = b2.GetDevicePointer();
    Kokkos::parallel_reduce("SU2::KokkosVectorDot2", RangePolicy<ScalarType>(0ul, n), f,
                            Kokkos::View<ScalarType*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(out.data(), 2));
  }
  detail::GlobalSum2(out.data());
  return out;
}

/*! \brief x += a*z; r += b*v; returns {r.r, r.r0} (global) of the updated r: two AXPY + Norm^2 + Dot fused. */
template <class ScalarType>
inline std::array<ScalarType, 2> AXPY2Dot2(CSysVector<ScalarType>& x, ScalarType a, const CSysVector<ScalarType>& z,
                                           CSysVector<ScalarType>& r, ScalarType b, const CSysVector<ScalarType>& v,
                                           const CSysVector<ScalarType>& r0) {
  AssertSameSize(x, z, CURRENT_FUNCTION);
  AssertSameSize(r, v, CURRENT_FUNCTION);
  AssertSameSize(r, r0, CURRENT_FUNCTION);
  std::array<ScalarType, 2> out = {ScalarType(0), ScalarType(0)};
  const auto n = x.GetLocSize();
  if (n > 0) {
    detail::AXPY2Dot2Functor<ScalarType> f;
    f.x = x.GetDevicePointer(); f.r = r.GetDevicePointer();
    f.z = z.GetDevicePointer(); f.v = v.GetDevicePointer(); f.r0 = r0.GetDevicePointer();
    f.a = a; f.b = b; f.nDom = r.GetNElmDomain();
    Kokkos::parallel_reduce("SU2::KokkosVectorAXPY2Dot2", RangePolicy<ScalarType>(0ul, n), f,
                            Kokkos::View<ScalarType*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(out.data(), 2));
  }
  detail::GlobalSum2(out.data());
  return out;
}

/*--- Synchronization helpers. These are deliberately explicit so solver code can
 * keep vectors device-resident and synchronize only at CPU preconditioner or
 * monitoring boundaries. ---*/
/*--- A vector whose device copy is authoritative (CSysVector::SetKokkosDeviceAuthoritative, e.g. the device-resident
 *    NEMO LinSysRes / LinSysSol) is not transferred: its owner keeps it current on the device and downloads on demand. ---*/
template <class ScalarType>
inline void HostToDevice(const CSysVector<ScalarType>& x) {
  if (!x.GetKokkosDeviceAuthoritative()) x.HtDTransfer();
}

template <class ScalarType>
inline void DeviceToHost(const CSysVector<ScalarType>& x) {
  if (!x.GetKokkosDeviceAuthoritative()) x.DtHTransfer();
}

}  // namespace KokkosLinearAlgebra

#endif  // HAVE_KOKKOS
