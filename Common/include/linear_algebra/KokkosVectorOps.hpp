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
  const ScalarType value = Dot(x, x, global_reduce);
  return value > ScalarType(0) ? std::sqrt(value) : ScalarType(0);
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
    }
    return *table;
  }

  void UploadPointers(const std::vector<CSysVector<ScalarType>>& V, std::size_t n) {
    for (std::size_t k = 0; k < n; ++k) hptr(k) = reinterpret_cast<std::uintptr_t>(V[k].GetDevicePointer());
    Kokkos::deep_copy(Kokkos::subview(ptr, std::make_pair(std::size_t(0), n)),
                      Kokkos::subview(hptr, std::make_pair(std::size_t(0), n)));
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
