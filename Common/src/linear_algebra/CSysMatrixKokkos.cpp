/*!
 * \file CSysMatrixKokkos.cpp
 * \brief Portable Kokkos implementation of the block-CSR matrix-vector product.
 */

#include <cerrno>
#include <utility>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sstream>
#include <Kokkos_Core.hpp>
#include <vector>

#include <limits>
#include <type_traits>
#include <unordered_map>
#ifdef HAVE_MPI
#include <mutex>
#endif

#include "../../include/linear_algebra/CSysMatrix.hpp"
#include "../../include/geometry/CGeometry.hpp"
#include "../../include/toolboxes/allocation_toolbox.hpp"

/*! \brief Device copy of a host vector that is never empty on the device (one value-initialised element when the
 *         host vector is empty), so the copy never reads past an empty vector's data(). */
template <class T>
const T* DeviceCopyNonEmpty(const std::vector<T>& v) {
  if (v.empty()) {
    const T zero{};
    return GPUMemoryAllocation::gpu_alloc_cpy<const T>(&zero, sizeof(T));
  }
  return GPUMemoryAllocation::gpu_alloc_cpy<const T>(v.data(), v.size() * sizeof(T));
}

namespace {
template <class T>
using DeviceView = Kokkos::View<T*, typename Kokkos::DefaultExecutionSpace::memory_space,
                                Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template <class T>
using HostView = Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

#ifdef HAVE_MPI
/*--- Only MPI builds exchange halos: keeping this out of the non-MPI unit leaves its code generation unchanged
 *    (fast-math builds: inlining decisions depend on the unit's size). ---*/
/*!
 * \brief Device halo point indices already uploaded into a CSysVector's persistent index buffers.
 *
 * Keyed by the device index buffer itself (not by the vector address: vectors are swapped / reallocated, and a freed
 * vector's address can be reused by a new one). An entry records which geometry halo map (geometry object, host index
 * array, count) the buffer currently holds; CSysVector invalidates its entries when it frees or reallocates the
 * buffers (KokkosHaloIndexCacheInvalidate), so a recycled device address can never be mistaken for uploaded indices.
 * Shared by the GPU-aware and host-staged exchanges.
 */
struct HaloIndexEntry {
  const CGeometry* geometry = nullptr;
  const unsigned long* host_indices = nullptr;
  unsigned long points = 0;
};

/*--- Never destroyed (vectors may be freed during static destruction). ---*/
std::mutex& HaloIndexMutex() {
  static auto* m = new std::mutex;
  return *m;
}
std::unordered_map<const void*, HaloIndexEntry>& HaloIndexCache() {
  static auto* cache = new std::unordered_map<const void*, HaloIndexEntry>;
  return *cache;
}

/*! \brief Upload host indices into the device buffer unless it already holds exactly this halo map. */
void EnsureHaloIndices(unsigned long* device_indices, const unsigned long* host_indices, unsigned long points,
                       const CGeometry* geometry) {
  if (points == 0 || device_indices == nullptr) return;
  std::lock_guard<std::mutex> lock(HaloIndexMutex());
  auto& entry = HaloIndexCache()[static_cast<const void*>(device_indices)];
  if (entry.geometry == geometry && entry.host_indices == host_indices && entry.points == points) return;
  Kokkos::deep_copy(DeviceView<unsigned long>(device_indices, points), HostView<const unsigned long>(host_indices, points));
  entry.geometry = geometry;
  entry.host_indices = host_indices;
  entry.points = points;
}
#endif  // HAVE_MPI

/*--- Per-thread execution mode used only by an explicitly device-resident Krylov call.
 * Default values preserve the original synchronized SpMV behavior. ---*/
/*!
 * \brief Grow-only pinned host buffer per thread for the host-staged halo exchange (0 = send, 1 = receive).
 *        Heap-held and released by a Kokkos finalize hook (a static Kokkos::View would be destroyed after
 *        Kokkos::finalize).
 */
template <class T>
Kokkos::View<T*, Kokkos::SharedHostPinnedSpace>& PinnedHaloBuffer(int which, std::size_t n) {
  using view_t = Kokkos::View<T*, Kokkos::SharedHostPinnedSpace>;
  static thread_local view_t* buffers[2] = {nullptr, nullptr};
  if (buffers[which] == nullptr) {
    buffers[which] = new view_t();
    view_t** slot = &buffers[which];
    Kokkos::push_finalize_hook([slot]() {
      delete *slot;
      *slot = nullptr;
    });
  }
  if (buffers[which]->extent(0) < n)
    *buffers[which] = view_t(Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string("SU2::KokkosHaloHostPinned")), n);
  return *buffers[which];
}

/*--- Refinement C (2026-12-01): deterministic block-row SpMV with compile-time block sizes.
 *    SU2_KOKKOS_SPMV=row selects it (default: the team-per-scalar-row kernel "SU2::BlockCrsSpMV", kept as the
 *    reference). Square blocks with nVar = nEqn in [4, 13] use one thread per block row with NV-wide register
 *    accumulators: the column index and the input block are read once per block instead of once per scalar row,
 *    and the NV x NV inner loops are unrolled by the compiler. Other sizes use one thread per scalar row (runtime
 *    sizes). Each output entry is summed in the CPU order (blocks of the row in CSR order, then block columns),
 *    the order the team kernel also has on Serial -> bitwise on Serial and run-to-run deterministic on GPUs
 *    (no team reduction). ---*/
enum class KokkosSpMVKernel { TEAM, ROW, WARP };

inline KokkosSpMVKernel SelectedSpMVKernel() {
  static const KokkosSpMVKernel k = [] {
    const char* e = std::getenv("SU2_KOKKOS_SPMV");
    if (e == nullptr || std::string(e) == "team") return KokkosSpMVKernel::TEAM;
    if (std::string(e) == "row") return KokkosSpMVKernel::ROW;
    if (std::string(e) == "warp") return KokkosSpMVKernel::WARP;
    SU2_MPI::Error("SU2_KOKKOS_SPMV must be team, row or warp.", CURRENT_FUNCTION);
    return KokkosSpMVKernel::TEAM;
  }();
  return k;
}

/*! \brief One thread per block row, NV x NV compile-time block. */
template <class T, int NV, class Idx>
struct BlockRowSpMVFixed {
  const T* values;
  const unsigned long* rows;
  const Idx* cols;
  const T* x;
  T* y;
  const unsigned long* list = nullptr; /*!< R3 overlap: thread t computes row list[t] (nullptr: row t) */

  KOKKOS_INLINE_FUNCTION void operator()(const unsigned long t) const {
    const unsigned long row = list ? list[t] : t;
    T sum[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) sum[i] = 0;
    for (auto b = rows[row]; b < rows[row + 1]; ++b) {
      const T* a = values + b * (NV * NV);
      const T* xb = x + static_cast<unsigned long>(cols[b]) * NV;
      T xl[NV];
#pragma unroll
      for (int j = 0; j < NV; ++j) xl[j] = xb[j];
#pragma unroll
      for (int i = 0; i < NV; ++i)
#pragma unroll
        for (int j = 0; j < NV; ++j) sum[i] += a[i * NV + j] * xl[j];
    }
#pragma unroll
    for (int i = 0; i < NV; ++i) y[row * NV + i] = sum[i];
  }
};

/*! \brief One thread per scalar row, runtime block sizes. */
template <class T, class Idx>
struct BlockRowSpMVGeneric {
  const T* values;
  const unsigned long* rows;
  const Idx* cols;
  const T* x;
  T* y;
  unsigned long nv, ne;
  const unsigned long* list = nullptr; /*!< R3 overlap: block row list[t / nv] (nullptr: t / nv) */

  KOKKOS_INLINE_FUNCTION void operator()(const unsigned long t) const {
    const unsigned long row = list ? list[t / nv] : t / nv, br = t % nv;
    const unsigned long flat = row * nv + br;
    T sum = 0;
    for (auto b = rows[row]; b < rows[row + 1]; ++b) {
      const T* a = values + b * nv * ne + br * ne;
      const T* xb = x + static_cast<unsigned long>(cols[b]) * ne;
      for (unsigned long c = 0; c < ne; ++c) sum += a[c] * xb[c];
    }
    y[flat] = sum;
  }
};

template <class T, int NV, class Idx>
bool TryFixedSpMV(unsigned long nv, unsigned long ne, unsigned long nRows, const T* values, const unsigned long* rows,
                  const Idx* cols, const T* x, T* y, const unsigned long* list) {
  if (nv != NV || ne != NV) return false;
  Kokkos::parallel_for("SU2::BlockRowSpMV_fixed",
                       Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<unsigned long>>(0ul, nRows),
                       BlockRowSpMVFixed<T, NV, Idx>{values, rows, cols, x, y, list});
  return true;
}

template <class T, class Idx, int... NVs>
bool DispatchFixedSpMV(std::integer_sequence<int, NVs...>, unsigned long nv, unsigned long ne, unsigned long nRows,
                       const T* values, const unsigned long* rows, const Idx* cols, const T* x, T* y,
                       const unsigned long* list) {
  return (TryFixedSpMV<T, NVs, Idx>(nv, ne, nRows, values, rows, cols, x, y, list) || ...);
}

/*! \brief Row SpMV over block rows [0, nRows), or over the nRows block rows list[0..nRows) (R3 overlap). */
template <class T, class Idx>
void BlockRowSpMV(unsigned long nv, unsigned long ne, unsigned long nRows, const T* values, const unsigned long* rows,
                  const Idx* cols, const T* x, T* y, const unsigned long* list = nullptr) {
  if (nRows == 0) return;
  using sizes = std::integer_sequence<int, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>;
  if (DispatchFixedSpMV<T, Idx>(sizes{}, nv, ne, nRows, values, rows, cols, x, y, list)) return;
  Kokkos::parallel_for("SU2::BlockRowSpMV_generic",
                       Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<unsigned long>>(0ul, nRows * nv),
                       BlockRowSpMVGeneric<T, Idx>{values, rows, cols, x, y, nv, ne, list});
}

/*--- Perf (opt-in, SU2_KOKKOS_SPMV=warp): one 32-lane vector group per block row, R rows per team
 *    (SU2_KOKKOS_SPMV_ROWS, default 4). The blocks of a row are contiguous (NV*NV values each), so the lanes stream
 *    them fully coalesced: lane l owns the fixed block entries e = l, l+32, ... and accumulates a[e] * x[col][e % NV]
 *    over the blocks of the row (in CSR order); the NV*NV partial sums go to team scratch and lane i then sums row i
 *    of the partials (j ascending). Deterministic run to run; summation order differs from the CPU (j outer), so the
 *    result is not bitwise equal to the team/row kernels. ---*/
template <class T, int NV, class Idx>
struct BlockRowSpMVWarp {
  static constexpr int VL = 32, NE = NV * NV, K = (NE + VL - 1) / VL;
  using policy_t = Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>;
  using member_t = policy_t::member_type;
  using scratch_t = Kokkos::View<T*, Kokkos::DefaultExecutionSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
  const T* values;
  const unsigned long* rows;
  const Idx* cols;
  const T* x;
  T* y;
  unsigned long nRows;
  int R;

  KOKKOS_INLINE_FUNCTION void operator()(const member_t& team) const {
    scratch_t part(team.team_scratch(0), R * NE);
    const int r = team.team_rank();
    const unsigned long row = static_cast<unsigned long>(team.league_rank()) * R + r;
    T* my = part.data() + r * NE;
    if (row < nRows) {
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, VL), [&](const int lane) {
        T p[K];
#pragma unroll
        for (int k = 0; k < K; ++k) p[k] = 0;
        for (auto b = rows[row]; b < rows[row + 1]; ++b) {
          const T* a = values + b * NE;
          const T* xb = x + static_cast<unsigned long>(cols[b]) * NV;
#pragma unroll
          for (int k = 0; k < K; ++k) {
            const int e = lane + k * VL;
            if (e < NE) p[k] += a[e] * xb[e % NV];
          }
        }
#pragma unroll
        for (int k = 0; k < K; ++k) {
          const int e = lane + k * VL;
          if (e < NE) my[e] = p[k];
        }
      });
    }
    team.team_barrier();
    if (row < nRows) {
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, NV), [&](const int i) {
        T sum = 0;
#pragma unroll
        for (int j = 0; j < NV; ++j) sum += my[i * NV + j];
        y[row * NV + i] = sum;
      });
    }
  }
};

inline int SpMVWarpRows() {
  static const int r = [] {
    const char* e = std::getenv("SU2_KOKKOS_SPMV_ROWS");
    if (e == nullptr) return 4;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 1 || v > 32)
      SU2_MPI::Error("SU2_KOKKOS_SPMV_ROWS must be an integer in [1, 32].", CURRENT_FUNCTION);
    return static_cast<int>(v);
  }();
  return r;
}

template <class T, int NV, class Idx>
bool TryWarpSpMV(unsigned long nv, unsigned long ne, unsigned long nRows, const T* values, const unsigned long* rows,
                 const Idx* cols, const T* x, T* y) {
  if (nv != NV || ne != NV) return false;
  using F = BlockRowSpMVWarp<T, NV, Idx>;
  const int R = SpMVWarpRows();
  typename F::policy_t policy(static_cast<int>((nRows + R - 1) / R), R, F::VL);
  policy.set_scratch_size(0, Kokkos::PerTeam(sizeof(T) * R * F::NE));
  Kokkos::parallel_for("SU2::BlockRowSpMV_warp", policy, F{values, rows, cols, x, y, nRows, R});
  return true;
}

template <class T, class Idx, int... NVs>
bool DispatchWarpSpMV(std::integer_sequence<int, NVs...>, unsigned long nv, unsigned long ne, unsigned long nRows,
                      const T* values, const unsigned long* rows, const Idx* cols, const T* x, T* y) {
  return (TryWarpSpMV<T, NVs, Idx>(nv, ne, nRows, values, rows, cols, x, y) || ...);
}

/*! \brief Warp SpMV; returns false for block sizes outside [4, 13] or non-square blocks (caller falls back). */
template <class T, class Idx>
bool BlockRowSpMVWarpDispatch(unsigned long nv, unsigned long ne, unsigned long nRows, const T* values,
                              const unsigned long* rows, const Idx* cols, const T* x, T* y) {
  if (nRows == 0) return true;
  using sizes = std::integer_sequence<int, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>;
  return DispatchWarpSpMV<T, Idx>(sizes{}, nv, ne, nRows, values, rows, cols, x, y);
}

struct KokkosSpMVExecutionMode {
  bool active = false;
  bool matrix_on_device = false;
  bool input_on_device = false;
  bool output_to_host = true;
};

thread_local KokkosSpMVExecutionMode kokkos_spmv_mode;

/*!
 * \brief Exchange CSysVector halo entries through device-resident buffers.
 *
 * The implementation intentionally uses only Kokkos memory and execution-space
 * abstractions plus standard MPI calls. Consequently, the same source supports
 * CUDA-aware MPI and SYCL/Level-Zero-aware MPI. The user must explicitly enable
 * the path and provide an MPI implementation capable of handling device USM.
 */
template <class ScalarType>
void KokkosGPUAwareHaloExchange(CSysVector<ScalarType>& vector, CGeometry* geometry, bool output_to_host) {
#ifdef HAVE_MPI
  static_assert(std::is_same_v<ScalarType, float> || std::is_same_v<ScalarType, double>,
                "Kokkos GPU-aware MPI currently supports float and double vectors.");

  using execution_space = Kokkos::DefaultExecutionSpace;
  using memory_space = typename execution_space::memory_space;
  using index_view = Kokkos::View<unsigned long*, memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using value_view = Kokkos::View<ScalarType*, memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using range_policy = Kokkos::RangePolicy<execution_space, Kokkos::IndexType<unsigned long>>;

  const auto n_var = vector.GetNVar();
  const auto send_points = geometry->nP2PSend > 0
                               ? static_cast<unsigned long>(geometry->nPoint_P2PSend[geometry->nP2PSend])
                               : 0ul;
  const auto recv_points = geometry->nP2PRecv > 0
                               ? static_cast<unsigned long>(geometry->nPoint_P2PRecv[geometry->nP2PRecv])
                               : 0ul;
  const auto send_value_count = send_points * n_var;
  const auto recv_value_count = recv_points * n_var;

  vector.PrepareKokkosMPIBuffers(send_points, recv_points);
  index_view send_indices(vector.GetKokkosMPISendIndices(), send_points);
  index_view recv_indices(vector.GetKokkosMPIRecvIndices(), recv_points);
  value_view send_values(vector.GetKokkosMPISendBuffer(), send_value_count);
  value_view recv_values(vector.GetKokkosMPIRecvBuffer(), recv_value_count);

  /*--- Halo point maps are geometry metadata: uploaded once per index buffer and geometry (EnsureHaloIndices). ---*/
  EnsureHaloIndices(vector.GetKokkosMPISendIndices(), geometry->Local_Point_P2PSend, send_points, geometry);
  EnsureHaloIndices(vector.GetKokkosMPIRecvIndices(), geometry->Local_Point_P2PRecv, recv_points, geometry);

  const auto mpi_datatype = std::is_same_v<ScalarType, float> ? MPI_FLOAT : MPI_DOUBLE;

  /*--- Receives can be posted before packing the send buffer. ---*/
  for (int i_recv = 0; i_recv < geometry->nP2PRecv; ++i_recv) {
    const auto offset = static_cast<unsigned long>(geometry->nPoint_P2PRecv[i_recv]) * n_var;
    const auto count = static_cast<unsigned long>(geometry->nPoint_P2PRecv[i_recv + 1] -
                                                  geometry->nPoint_P2PRecv[i_recv]) *
                       n_var;
    if (count > static_cast<unsigned long>(std::numeric_limits<int>::max()))
      SU2_MPI::Error("Kokkos GPU-aware MPI receive count exceeds MPI's int limit.", CURRENT_FUNCTION);

    const auto source = geometry->Neighbors_P2PRecv[i_recv];
    SU2_MPI::Irecv(recv_values.data() + offset, static_cast<int>(count), mpi_datatype, source, source + 1,
                   SU2_MPI::GetComm(), &geometry->GetP2PRecvReq<ScalarType>()[i_recv]);
  }

  if (send_value_count > 0) {
    const auto device_vector = vector.GetDevicePointer();
    Kokkos::parallel_for(
        "SU2::PackKokkosMPIHalo", range_policy(0ul, send_value_count), KOKKOS_LAMBDA(const unsigned long i) {
          const auto point = i / n_var;
          const auto variable = i % n_var;
          send_values(i) = device_vector[send_indices(point) * n_var + variable];
        });
    /*--- This fence also completes the preceding SpMV because both kernels use
     * the default execution space and are ordered on the same execution stream. ---*/
    Kokkos::fence("SU2::Kokkos MPI send buffer ready");
  }

  for (int i_send = 0; i_send < geometry->nP2PSend; ++i_send) {
    const auto offset = static_cast<unsigned long>(geometry->nPoint_P2PSend[i_send]) * n_var;
    const auto count = static_cast<unsigned long>(geometry->nPoint_P2PSend[i_send + 1] -
                                                  geometry->nPoint_P2PSend[i_send]) *
                       n_var;
    if (count > static_cast<unsigned long>(std::numeric_limits<int>::max()))
      SU2_MPI::Error("Kokkos GPU-aware MPI send count exceeds MPI's int limit.", CURRENT_FUNCTION);

    SU2_MPI::Isend(send_values.data() + offset, static_cast<int>(count), mpi_datatype,
                   geometry->Neighbors_P2PSend[i_send], SU2_MPI::GetRank() + 1, SU2_MPI::GetComm(),
                   &geometry->GetP2PSendReq<ScalarType>()[i_send]);
  }

  if (geometry->nP2PRecv > 0) {
    SU2_MPI::Waitall(geometry->nP2PRecv, geometry->GetP2PRecvReq<ScalarType>(), MPI_STATUSES_IGNORE);
  }

  if (recv_value_count > 0) {
    const auto device_vector = vector.GetDevicePointer();
    Kokkos::parallel_for(
        "SU2::UnpackKokkosMPIHalo", range_policy(0ul, recv_value_count), KOKKOS_LAMBDA(const unsigned long i) {
          const auto point = i / n_var;
          const auto variable = i % n_var;
          device_vector[recv_indices(point) * n_var + variable] = recv_values(i);
        });
    Kokkos::fence("SU2::Kokkos MPI receive buffer consumed");
  }

  if (geometry->nP2PSend > 0) {
    SU2_MPI::Waitall(geometry->nP2PSend, geometry->GetP2PSendReq<ScalarType>(), MPI_STATUSES_IGNORE);
  }
#endif

  if (output_to_host) vector.DtHTransfer();
}

/*!
 * \brief Exchange only halo entries through host-staged MPI buffers.
 *
 * The full CSysVector remains device resident. Device gather/scatter kernels
 * operate on the persistent Kokkos halo buffers already owned by CSysVector.
 * Only the compact send/receive halo buffers cross the device-host boundary.
 */
template <class ScalarType>
void KokkosHostStagedHaloExchange(CSysVector<ScalarType>& vector,
                                  CGeometry* geometry,
                                  bool output_to_host) {
#ifdef HAVE_MPI
  static_assert(std::is_same_v<ScalarType, float> ||
                    std::is_same_v<ScalarType, double>,
                "Kokkos host-staged halo exchange supports float and double vectors.");

  using execution_space = Kokkos::DefaultExecutionSpace;
  using memory_space = typename execution_space::memory_space;

  using index_view =
      Kokkos::View<unsigned long*, memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using value_view =
      Kokkos::View<ScalarType*, memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using host_value_view =
      Kokkos::View<ScalarType*, Kokkos::HostSpace,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  using range_policy =
      Kokkos::RangePolicy<execution_space,
                          Kokkos::IndexType<unsigned long>>;

  const auto n_var = vector.GetNVar();

  const auto send_points =
      geometry->nP2PSend > 0
          ? static_cast<unsigned long>(
                geometry->nPoint_P2PSend[geometry->nP2PSend])
          : 0ul;

  const auto recv_points =
      geometry->nP2PRecv > 0
          ? static_cast<unsigned long>(
                geometry->nPoint_P2PRecv[geometry->nP2PRecv])
          : 0ul;

  const auto send_value_count = send_points * n_var;
  const auto recv_value_count = recv_points * n_var;

  vector.PrepareKokkosMPIBuffers(send_points, recv_points);

  index_view send_indices(vector.GetKokkosMPISendIndices(), send_points);
  index_view recv_indices(vector.GetKokkosMPIRecvIndices(), recv_points);

  value_view device_send(vector.GetKokkosMPISendBuffer(), send_value_count);
  value_view device_recv(vector.GetKokkosMPIRecvBuffer(), recv_value_count);

  /* Same index cache as the direct device-MPI path. */
  EnsureHaloIndices(vector.GetKokkosMPISendIndices(), geometry->Local_Point_P2PSend, send_points, geometry);
  EnsureHaloIndices(vector.GetKokkosMPIRecvIndices(), geometry->Local_Point_P2PRecv, recv_points, geometry);

  /*
   * Persistent host buffers per execution thread. They grow only when the halo
   * grows, avoiding allocation in every Krylov/preconditioner application.
   */
  /*--- Refinement A (2026-12-01): the buffers are pinned (Kokkos::SharedHostPinnedSpace; HostSpace on Serial/OpenMP)
   *    so the two compact copies are DMA transfers instead of pageable staging. Same values -> bitwise neutral. ---*/
  auto& host_send = PinnedHaloBuffer<ScalarType>(0, send_value_count);
  auto& host_recv = PinnedHaloBuffer<ScalarType>(1, recv_value_count);

  const auto mpi_datatype =
      std::is_same_v<ScalarType, float> ? MPI_FLOAT : MPI_DOUBLE;

  /* Post host receives first so communication can begin immediately. */
  for (int i_recv = 0; i_recv < geometry->nP2PRecv; ++i_recv) {
    const auto offset =
        static_cast<unsigned long>(geometry->nPoint_P2PRecv[i_recv]) * n_var;

    const auto count =
        static_cast<unsigned long>(
            geometry->nPoint_P2PRecv[i_recv + 1] -
            geometry->nPoint_P2PRecv[i_recv]) *
        n_var;

    if (count > static_cast<unsigned long>(std::numeric_limits<int>::max()))
      SU2_MPI::Error(
          "Kokkos host-staged MPI receive count exceeds MPI int limit.",
          CURRENT_FUNCTION);

    const auto source = geometry->Neighbors_P2PRecv[i_recv];

    SU2_MPI::Irecv(
        host_recv.data() + offset,
        static_cast<int>(count),
        mpi_datatype,
        source,
        source + 1,
        SU2_MPI::GetComm(),
        &geometry->GetP2PRecvReq<ScalarType>()[i_recv]);
  }

  /* Gather only send-halo entries on the GPU. */
  if (send_value_count > 0) {
    const auto device_vector = vector.GetDevicePointer();

    Kokkos::parallel_for(
        "SU2::PackKokkosHostStagedHalo",
        range_policy(0ul, send_value_count),
        KOKKOS_LAMBDA(const unsigned long i) {
          const auto point = i / n_var;
          const auto variable = i % n_var;

          device_send(i) =
              device_vector[send_indices(point) * n_var + variable];
        });

    /* Copies only the compact halo send buffer. */
    Kokkos::deep_copy(
        host_value_view(host_send.data(), send_value_count),
        device_send);
    KokkosTransferLedger::Add(KokkosTransferLedger::HALO_D2H, double(send_value_count) * sizeof(ScalarType));
  }

  for (int i_send = 0; i_send < geometry->nP2PSend; ++i_send) {
    const auto offset =
        static_cast<unsigned long>(geometry->nPoint_P2PSend[i_send]) * n_var;

    const auto count =
        static_cast<unsigned long>(
            geometry->nPoint_P2PSend[i_send + 1] -
            geometry->nPoint_P2PSend[i_send]) *
        n_var;

    if (count > static_cast<unsigned long>(std::numeric_limits<int>::max()))
      SU2_MPI::Error(
          "Kokkos host-staged MPI send count exceeds MPI int limit.",
          CURRENT_FUNCTION);

    SU2_MPI::Isend(
        host_send.data() + offset,
        static_cast<int>(count),
        mpi_datatype,
        geometry->Neighbors_P2PSend[i_send],
        SU2_MPI::GetRank() + 1,
        SU2_MPI::GetComm(),
        &geometry->GetP2PSendReq<ScalarType>()[i_send]);
  }

  if (geometry->nP2PRecv > 0) {
    SU2_MPI::Waitall(
        geometry->nP2PRecv,
        geometry->GetP2PRecvReq<ScalarType>(),
        MPI_STATUSES_IGNORE);
  }

  if (recv_value_count > 0) {
    /* Copies only the compact halo receive buffer. */
    Kokkos::deep_copy(
        device_recv,
        host_value_view(host_recv.data(), recv_value_count));
    KokkosTransferLedger::Add(KokkosTransferLedger::HALO_H2D, double(recv_value_count) * sizeof(ScalarType));

    const auto device_vector = vector.GetDevicePointer();

    Kokkos::parallel_for(
        "SU2::UnpackKokkosHostStagedHalo",
        range_policy(0ul, recv_value_count),
        KOKKOS_LAMBDA(const unsigned long i) {
          const auto point = i / n_var;
          const auto variable = i % n_var;

          device_vector[recv_indices(point) * n_var + variable] =
              device_recv(i);
        });

    Kokkos::fence("SU2::Kokkos host-staged halo unpack complete");
  }

  if (geometry->nP2PSend > 0) {
    SU2_MPI::Waitall(
        geometry->nP2PSend,
        geometry->GetP2PSendReq<ScalarType>(),
        MPI_STATUSES_IGNORE);
  }
#endif

  if (output_to_host) vector.DtHTransfer();
}

#ifdef HAVE_MPI
/*--- R3 (2026-12-01): split vector halo exchange, so independent device work can run while MPI progresses.
 *    Same buffers, indices, tags and copies as KokkosGPUAwareHaloExchange / KokkosHostStagedHaloExchange (which stay
 *    the reference path); Begin posts the receives, packs the send rows (which must already be final), stages them
 *    (host-staged mode) and posts the sends; End waits, unpacks into the halo rows and completes the sends. ---*/
template <class ScalarType>
struct VectorHaloPending {
  CSysVector<ScalarType>* vector = nullptr;
  CGeometry* geometry = nullptr;
  bool gpuAware = false;
  unsigned long n_var = 0, send_points = 0, recv_points = 0;
  ScalarType* host_recv = nullptr;
};

template <class ScalarType>
VectorHaloPending<ScalarType> KokkosVectorHaloBegin(CSysVector<ScalarType>& vector, CGeometry* geometry, bool gpuAware) {
  using execution_space = Kokkos::DefaultExecutionSpace;
  using range_policy = Kokkos::RangePolicy<execution_space, Kokkos::IndexType<unsigned long>>;
  VectorHaloPending<ScalarType> st;
  st.vector = &vector;
  st.geometry = geometry;
  st.gpuAware = gpuAware;
  st.n_var = vector.GetNVar();
  st.send_points = geometry->nP2PSend > 0 ? static_cast<unsigned long>(geometry->nPoint_P2PSend[geometry->nP2PSend]) : 0ul;
  st.recv_points = geometry->nP2PRecv > 0 ? static_cast<unsigned long>(geometry->nPoint_P2PRecv[geometry->nP2PRecv]) : 0ul;
  const auto n_var = st.n_var;
  const auto send_count = st.send_points * n_var, recv_count = st.recv_points * n_var;
  vector.PrepareKokkosMPIBuffers(st.send_points, st.recv_points);
  EnsureHaloIndices(vector.GetKokkosMPISendIndices(), geometry->Local_Point_P2PSend, st.send_points, geometry);
  EnsureHaloIndices(vector.GetKokkosMPIRecvIndices(), geometry->Local_Point_P2PRecv, st.recv_points, geometry);
  ScalarType* send_base = vector.GetKokkosMPISendBuffer();
  ScalarType* recv_base = vector.GetKokkosMPIRecvBuffer();
  if (!gpuAware) {
    send_base = PinnedHaloBuffer<ScalarType>(0, send_count).data();
    recv_base = PinnedHaloBuffer<ScalarType>(1, recv_count).data();
  }
  st.host_recv = recv_base;
  const auto mpi_datatype = std::is_same_v<ScalarType, float> ? MPI_FLOAT : MPI_DOUBLE;
  for (int i = 0; i < geometry->nP2PRecv; ++i) {
    const auto offset = static_cast<unsigned long>(geometry->nPoint_P2PRecv[i]) * n_var;
    const auto count = static_cast<unsigned long>(geometry->nPoint_P2PRecv[i + 1] - geometry->nPoint_P2PRecv[i]) * n_var;
    if (count > static_cast<unsigned long>(std::numeric_limits<int>::max()))
      SU2_MPI::Error("Kokkos MPI receive count exceeds MPI's int limit.", CURRENT_FUNCTION);
    const auto source = geometry->Neighbors_P2PRecv[i];
    SU2_MPI::Irecv(recv_base + offset, static_cast<int>(count), mpi_datatype, source, source + 1, SU2_MPI::GetComm(),
                   &geometry->GetP2PRecvReq<ScalarType>()[i]);
  }
  if (send_count > 0) {
    const auto device_vector = vector.GetDevicePointer();
    const auto send_indices = vector.GetKokkosMPISendIndices();
    const auto device_send = vector.GetKokkosMPISendBuffer();
    Kokkos::parallel_for("SU2::PackKokkosHaloBegin", range_policy(0ul, send_count), KOKKOS_LAMBDA(const unsigned long i) {
      device_send[i] = device_vector[send_indices[i / n_var] * n_var + i % n_var];
    });
    if (gpuAware) {
      Kokkos::fence("SU2::Kokkos MPI send buffer ready (Begin)");
    } else {
      Kokkos::deep_copy(Kokkos::View<ScalarType*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(send_base, send_count),
                        Kokkos::View<const ScalarType*, Kokkos::DefaultExecutionSpace::memory_space,
                                     Kokkos::MemoryUnmanaged>(device_send, send_count));
      KokkosTransferLedger::Add(KokkosTransferLedger::HALO_D2H, double(send_count) * sizeof(ScalarType));
    }
  }
  for (int i = 0; i < geometry->nP2PSend; ++i) {
    const auto offset = static_cast<unsigned long>(geometry->nPoint_P2PSend[i]) * n_var;
    const auto count = static_cast<unsigned long>(geometry->nPoint_P2PSend[i + 1] - geometry->nPoint_P2PSend[i]) * n_var;
    if (count > static_cast<unsigned long>(std::numeric_limits<int>::max()))
      SU2_MPI::Error("Kokkos MPI send count exceeds MPI's int limit.", CURRENT_FUNCTION);
    SU2_MPI::Isend(send_base + offset, static_cast<int>(count), mpi_datatype, geometry->Neighbors_P2PSend[i],
                   SU2_MPI::GetRank() + 1, SU2_MPI::GetComm(), &geometry->GetP2PSendReq<ScalarType>()[i]);
  }
  return st;
}

template <class ScalarType>
void KokkosVectorHaloEnd(const VectorHaloPending<ScalarType>& st) {
  using execution_space = Kokkos::DefaultExecutionSpace;
  using range_policy = Kokkos::RangePolicy<execution_space, Kokkos::IndexType<unsigned long>>;
  auto& vector = *st.vector;
  CGeometry* geometry = st.geometry;
  const auto n_var = st.n_var;
  const auto recv_count = st.recv_points * n_var;
  if (geometry->nP2PRecv > 0) SU2_MPI::Waitall(geometry->nP2PRecv, geometry->GetP2PRecvReq<ScalarType>(), MPI_STATUSES_IGNORE);
  if (recv_count > 0) {
    const auto device_recv = vector.GetKokkosMPIRecvBuffer();
    if (!st.gpuAware) {
      Kokkos::deep_copy(Kokkos::View<ScalarType*, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryUnmanaged>(
                            device_recv, recv_count),
                        Kokkos::View<const ScalarType*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(st.host_recv, recv_count));
      KokkosTransferLedger::Add(KokkosTransferLedger::HALO_H2D, double(recv_count) * sizeof(ScalarType));
    }
    const auto device_vector = vector.GetDevicePointer();
    const auto recv_indices = vector.GetKokkosMPIRecvIndices();
    Kokkos::parallel_for("SU2::UnpackKokkosHaloEnd", range_policy(0ul, recv_count), KOKKOS_LAMBDA(const unsigned long i) {
      device_vector[recv_indices[i / n_var] * n_var + i % n_var] = device_recv[i];
    });
    Kokkos::fence("SU2::Kokkos halo unpack complete (End)");
  }
  if (geometry->nP2PSend > 0) SU2_MPI::Waitall(geometry->nP2PSend, geometry->GetP2PSendReq<ScalarType>(), MPI_STATUSES_IGNORE);
}
#endif  // HAVE_MPI

/*! \brief SU2_KOKKOS_SPMV_OVERLAP=1 (R3): row SpMV with the halo exchange overlapped by the interior rows. */
inline bool SpMVOverlapEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("SU2_KOKKOS_SPMV_OVERLAP");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}

}  // namespace

#ifdef HAVE_MPI
/*! \brief Called by CSysVector before it frees / reallocates a device halo index buffer. */
void KokkosHaloIndexCacheInvalidate(const void* device_indices) {
  if (device_indices == nullptr) return;
  std::lock_guard<std::mutex> lock(HaloIndexMutex());
  HaloIndexCache().erase(device_indices);
}
#endif

namespace KokkosSpMVControl {
void Begin(bool matrix_on_device, bool input_on_device, bool output_to_host) {
  kokkos_spmv_mode.active = true;
  kokkos_spmv_mode.matrix_on_device = matrix_on_device;
  kokkos_spmv_mode.input_on_device = input_on_device;
  kokkos_spmv_mode.output_to_host = output_to_host;
}

void End() { kokkos_spmv_mode = KokkosSpMVExecutionMode{}; }
}  // namespace KokkosSpMVControl

/*--- KOKKOS JACOBI DEVICE STORAGE ---------------------------------------------*/
template <class ScalarType>
void CSysMatrix<ScalarType>::SyncKokkosJacobiPreconditioner() {
  if (invM == nullptr || nPointDomain == 0) return;

  const auto count = nPointDomain * nVar * nVar;

  if (d_invM == nullptr)
    d_invM = GPUMemoryAllocation::gpu_alloc<ScalarType>(
        count * sizeof(ScalarType));

  Kokkos::deep_copy(
      DeviceView<ScalarType>(d_invM, count),
      HostView<const ScalarType>(invM, count));
  KokkosTransferLedger::Add(KokkosTransferLedger::PRECOND_H2D, double(count) * sizeof(ScalarType));
}

template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosComputeJacobiPreconditioner(
    const CSysVector<ScalarType>& vec,
    CSysVector<ScalarType>& prod,
    CGeometry* geometry,
    const CConfig* config) const {

  if (d_invM == nullptr)
    SU2_MPI::Error(
        "Kokkos Jacobi device storage is not initialized.",
        CURRENT_FUNCTION);

  using execution_space = Kokkos::DefaultExecutionSpace;
  using range_policy =
      Kokkos::RangePolicy<execution_space,
                          Kokkos::IndexType<unsigned long>>;

  execution_space exec;

  const auto inv_diag = d_invM;
  const auto input = vec.GetDevicePointer();
  const auto output = prod.GetDevicePointer();

  const auto block_size = nVar;
  const auto block_entries = nVar * nVar;
  const auto domain_points = nPointDomain;

  Kokkos::parallel_for(
      "SU2::KokkosJacobiApply",
      range_policy(exec, 0ul, domain_points),
      KOKKOS_LAMBDA(const unsigned long i) {
        const auto offset = i * block_size;
        const auto block = inv_diag + i * block_entries;

        for (unsigned long i_var = 0;
             i_var < block_size; ++i_var) {
          ScalarType value = 0;

          for (unsigned long j_var = 0;
               j_var < block_size; ++j_var)
            value +=
                block[i_var * block_size + j_var] *
                input[offset + j_var];

          output[offset + i_var] = value;
        }
      });

  exec.fence("SU2::Kokkos Jacobi apply complete");

  if (config->GetKokkosGPUAwareMPI()) {
    KokkosGPUAwareHaloExchange(prod, geometry, false);
  } else {
    /*--- Step 6: only the compact halo rows cross the host boundary (was a full DtoH + host comms + HtoD;
     *    the exchanged halo values and every other entry are the same). ---*/
    KokkosHostStagedHaloExchange(prod, geometry, false);
  }
}

/*--- KOKKOS ILU DEVICE STORAGE ------------------------------------------------
 * Keep CPU factorization semantics unchanged. The completed factors are
 * mirrored after each BuildILUPreconditioner(); sparse and level metadata are
 * allocated/copied only once because the matrix graph is immutable. ---*/
template <class ScalarType>
void CSysMatrix<ScalarType>::SyncKokkosILUPreconditioner() {
  if (ILU_matrix == nullptr || nnz_ilu == 0 || levels_ilu.empty()) return;

  EnsureKokkosILUStructure();
  const auto factor_count = nnz_ilu * nVar * nEqn;
  Kokkos::deep_copy(DeviceView<ScalarType>(d_ILU_matrix, factor_count),
                    HostView<const ScalarType>(ILU_matrix, factor_count));
  ++ilu_factor_version;
  KokkosTransferLedger::Add(KokkosTransferLedger::PRECOND_H2D, double(factor_count) * sizeof(ScalarType));
}

template <class ScalarType>
void CSysMatrix<ScalarType>::EnsureKokkosILUStructure() {
  const auto block_size = nVar * nEqn;
  const auto factor_count = nnz_ilu * block_size;
  const auto level_count = levels_ilu.getOuterSize();
  const auto level_rows = levels_ilu.getNumNonZeros();

  if (d_ILU_matrix == nullptr)
    d_ILU_matrix = GPUMemoryAllocation::gpu_alloc<ScalarType>(factor_count * sizeof(ScalarType));

  if (d_row_ptr_ilu == nullptr)
    d_row_ptr_ilu = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(
        row_ptr_ilu, (nPoint + 1) * sizeof(unsigned long));
  if (d_dia_ptr_ilu == nullptr)
    d_dia_ptr_ilu = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(
        dia_ptr_ilu, nPoint * sizeof(unsigned long));
  if (d_col_ind_ilu == nullptr)
    d_col_ind_ilu = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(
        col_ind_ilu, nnz_ilu * sizeof(unsigned long));
  if (d_ilu_level_ptr == nullptr)
    d_ilu_level_ptr = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(
        levels_ilu.outerPtr(), (level_count + 1) * sizeof(unsigned long));
  if (d_ilu_level_rows == nullptr)
    d_ilu_level_rows = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(
        levels_ilu.innerIdx(), level_rows * sizeof(unsigned long));

  /*--- 4.6 ILU(n>0) device build: InitIluRow's merge of the ILU row with the matrix row, as a fixed map (built once,
   *    the patterns are immutable). Same result as the CPU walk: a matching column copies the matrix block, any other
   *    ILU column (fill-in) is zeroed. ---*/
  if (ilu_fill_in != 0 && d_ilu_to_mat == nullptr) {
    std::vector<long> map(nnz_ilu, -1l);
    for (unsigned long iPoint = 0; iPoint < nPoint; ++iPoint) {
      auto indexMat = row_ptr[iPoint];
      const auto endMat = row_ptr[iPoint + 1];
      for (auto index = row_ptr_ilu[iPoint]; index < row_ptr_ilu[iPoint + 1];) {
        const auto jPoint = col_ind_ilu[index];
        if (indexMat == endMat || jPoint < col_ind[indexMat]) {
          ++index;
        } else {
          if (jPoint == col_ind[indexMat]) {
            map[index] = static_cast<long>(indexMat);
            ++index;
          }
          ++indexMat;
        }
      }
    }
    d_ilu_to_mat = GPUMemoryAllocation::gpu_alloc_cpy<const long>(map.data(), nnz_ilu * sizeof(long));
  }

  /*--- Refinement E: persistent ILU update map (symbolic BuildIluRow, built once; patterns are immutable).
   *    For every lower entry index = (i, j) of a domain row i, in BuildIluRow's index_ order: the U entries
   *    index_ = (j, k), k < nPointDomain, whose block (i, k) exists in row i, with that block's position s
   *    (GetBlock_ILUMatrix). Unmatched (j, k) do nothing on the CPU, so they are left out. 32-bit pairs; if the
   *    ILU pattern does not fit (nnz_ilu >= 2^32) the build keeps the search path (automatic fallback). ---*/
  if (!ilu_upd_checked) {
    ilu_upd_checked = true;
    const char* e = std::getenv("SU2_KOKKOS_ILU_UPDMAP");
    const bool wanted = !(e != nullptr && std::string(e) == "0");
    const bool fits = nnz_ilu < static_cast<unsigned long>(std::numeric_limits<std::uint32_t>::max());
    if (wanted && fits) {
      std::vector<unsigned long> ptr(nnz_ilu + 1, 0);
      std::vector<std::uint32_t> pairs;
      for (unsigned long iPoint = 0; iPoint < nPointDomain; ++iPoint) {
        for (auto index = row_ptr_ilu[iPoint]; index < dia_ptr_ilu[iPoint]; ++index) {
          const auto jPoint = col_ind_ilu[index];
          for (auto index_ = dia_ptr_ilu[jPoint] + 1; index_ < row_ptr_ilu[jPoint + 1]; ++index_) {
            const auto kPoint = col_ind_ilu[index_];
            if (kPoint >= nPointDomain) break;
            const auto sBeg = (kPoint < iPoint) ? row_ptr_ilu[iPoint] : dia_ptr_ilu[iPoint];
            const auto sEnd = (kPoint < iPoint) ? dia_ptr_ilu[iPoint] : row_ptr_ilu[iPoint + 1];
            for (auto s = sBeg; s < sEnd; ++s) {
              if (col_ind_ilu[s] == kPoint) {
                pairs.push_back(static_cast<std::uint32_t>(index_));
                pairs.push_back(static_cast<std::uint32_t>(s));
                break;
              }
            }
          }
          ptr[index + 1] = pairs.size() / 2;
        }
        /*--- entries that are not lower entries of a domain row keep an empty range ---*/
        for (auto index = dia_ptr_ilu[iPoint]; index < row_ptr_ilu[iPoint + 1]; ++index) ptr[index + 1] = pairs.size() / 2;
      }
      for (auto index = row_ptr_ilu[nPointDomain]; index < nnz_ilu; ++index) ptr[index + 1] = pairs.size() / 2;
      d_ilu_upd_ptr = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(ptr.data(), ptr.size() * sizeof(unsigned long));
      d_ilu_upd_pair = DeviceCopyNonEmpty(pairs); /*--- R3: no read past an empty pairs vector ---*/
    }
    if (SU2_MPI::GetRank() == MASTER_NODE)
      std::cout << "[KOKKOS] ILU update map: " << (d_ilu_upd_ptr ? "ON" : (wanted ? "OFF (32-bit overflow)" : "OFF (SU2_KOKKOS_ILU_UPDMAP=0)"))
                << std::endl;
  }
}

/*--- KOKKOS DEVICE ILU APPLY --------------------------------------------------
 * CPU BuildILUPreconditioner() remains unchanged.  Its completed factors are
 * mirrored by SyncKokkosILUPreconditioner(); this routine applies those factors
 * using dependency levels. Rows in one level are independent, while levels are
 * fenced to preserve the exact triangular dependency ordering portably across
 * CUDA, HIP, and SYCL execution spaces. ---*/
/*--- Refinement D (2026-12-01): hybrid level-scheduled ILU apply. ---*/
namespace {
void SegmentLevels(const std::vector<unsigned long>& ptr, unsigned long nLev, unsigned long wide,
                   std::vector<unsigned long>& seg); /*--- defined with the LU_SGS apply below ---*/
unsigned long CountWide(const std::vector<unsigned long>& seg);

/*! \brief SU2_KOKKOS_ILU_APPLY=persistent (default, reference) | hybrid; SU2_KOKKOS_ILU_WIDE=<rows> (default 256). */
/*! \brief Threshold value meaning "auto-tune" (R3): SU2_KOKKOS_ILU_WIDE=auto, the default of the hybrid apply. */
constexpr unsigned long ILU_WIDE_AUTO = std::numeric_limits<unsigned long>::max();

unsigned long ILUApplyWideThreshold() {
  static const unsigned long wide = [] {
    const char* mode = std::getenv("SU2_KOKKOS_ILU_APPLY");
    /*--- R3 review: hybrid is the default (bitwise identical to persistent, 3-5 % faster on the V100 gates);
     *    SU2_KOKKOS_ILU_APPLY=persistent keeps the single-team reference kernel. SU2_KOKKOS_ILU_APPLY=jacobi
     *    (approximate, opt-in) runs KokkosILUApplyJacobi instead; 0 here makes its exact fallback the
     *    persistent reference. ---*/
    if (mode != nullptr && (std::string(mode) == "persistent" || std::string(mode) == "jacobi")) return 0ul;
    if (mode == nullptr) {
      const char* w0 = std::getenv("SU2_KOKKOS_ILU_WIDE");
      if (w0 == nullptr || std::string(w0) == "auto") return ILU_WIDE_AUTO;
      const long v0 = std::atol(w0);
      return static_cast<unsigned long>(v0 < 1 ? 1 : v0);
    }
    if (std::string(mode) != "hybrid")
      SU2_MPI::Error("SU2_KOKKOS_ILU_APPLY must be persistent, hybrid or jacobi.", CURRENT_FUNCTION);
    const char* w = std::getenv("SU2_KOKKOS_ILU_WIDE");
    if (w == nullptr || std::string(w) == "auto") return ILU_WIDE_AUTO;
    const long v = std::atol(w);
    return static_cast<unsigned long>(v < 1 ? 1 : v);
  }();
  return wide;
}

/*! \brief GPU ILU (2026-12-01): number of Jacobi sweeps per triangular solve for SU2_KOKKOS_ILU_APPLY=jacobi,
 *         0 when the mode is not jacobi. SU2_KOKKOS_ILU_SWEEPS=<n> (default 3, clamped to 1..50). */
/*! \brief Strict integer env parsing for the Jacobi ILU switches: unset -> def; anything that is not a whole
 *         base-10 integer in [lo, hi] is an error (no silent clamping or atoi defaults). */
int ILUJacobiEnvInt(const char* name, int def, int lo, int hi) {
  const char* s = std::getenv(name);
  if (s == nullptr || *s == '\0') return def;
  char* end = nullptr;
  errno = 0;
  const long v = std::strtol(s, &end, 10);
  if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi)
    SU2_MPI::Error(std::string(name) + "=" + s + " is invalid: expected an integer in [" + std::to_string(lo) + ", " +
                   std::to_string(hi) + "].", CURRENT_FUNCTION);
  return static_cast<int>(v);
}

int ILUJacobiSweeps() {
  static const int sweeps = [] {
    const char* mode = std::getenv("SU2_KOKKOS_ILU_APPLY");
    if (mode == nullptr || std::string(mode) != "jacobi") return 0;
    const char* s = std::getenv("SU2_KOKKOS_ILU_SWEEPS");
    if (s != nullptr && std::string(s) == "auto") /*--- adaptive: start at the minimum ---*/
      return ILUJacobiEnvInt("SU2_KOKKOS_ILU_SWEEPS_MIN", 1, 1, 50);
    return ILUJacobiEnvInt("SU2_KOKKOS_ILU_SWEEPS", 3, 1, 50);
  }();
  return sweeps;
}

/*! \brief Adaptive Jacobi ILU settings: SU2_KOKKOS_ILU_SWEEPS=auto, SU2_KOKKOS_ILU_SWEEPS_MIN (1), _MAX (8). */
struct ILUJacobiAutoCfg { bool on = false; int min = 1, max = 8; };
ILUJacobiAutoCfg ILUJacobiAuto() {
  static const ILUJacobiAutoCfg c = [] {
    ILUJacobiAutoCfg r;
    const char* s = std::getenv("SU2_KOKKOS_ILU_SWEEPS");
    r.on = (s != nullptr && std::string(s) == "auto");
    r.min = ILUJacobiEnvInt("SU2_KOKKOS_ILU_SWEEPS_MIN", 1, 1, 50);
    r.max = ILUJacobiEnvInt("SU2_KOKKOS_ILU_SWEEPS_MAX", std::max(8, r.min), 1, 50); /*--- default never below min ---*/
    if (r.max < r.min) SU2_MPI::Error("SU2_KOKKOS_ILU_SWEEPS_MAX must be >= SU2_KOKKOS_ILU_SWEEPS_MIN.", CURRENT_FUNCTION);
    return r;
  }();
  return c;
}

constexpr unsigned long ILU_MAX_BLOCK = 20; /*--- rhs size of the persistent backward kernel ---*/

/*! \brief Forward row of the ILU apply: statements of KokkosILUForwardPersistent's row body. */
template <class T, class Idx>
KOKKOS_INLINE_FUNCTION void DeviceILUForwardRow(unsigned long i, const T* factors, const unsigned long* rows,
                                                const unsigned long* diagonal, const Idx* columns,
                                                const T* input, T* output, unsigned long block_size,
                                                unsigned long block_entries) {
  const auto out_i = i * block_size;
  for (unsigned long i_var = 0; i_var < block_size; ++i_var) output[out_i + i_var] = input[out_i + i_var];
  for (auto index = rows[i]; index < diagonal[i]; ++index) {
    const unsigned long j = columns[index];
    const auto out_j = j * block_size;
    const auto block = factors + index * block_entries;
    for (unsigned long i_var = 0; i_var < block_size; ++i_var) {
      T value = 0;
      for (unsigned long j_var = 0; j_var < block_size; ++j_var) value += block[i_var * block_size + j_var] * output[out_j + j_var];
      output[out_i + i_var] -= value;
    }
  }
}

/*! \brief Backward row of the ILU apply: statements of KokkosILUBackwardPersistent's row body. */
template <class T, class Idx>
KOKKOS_INLINE_FUNCTION void DeviceILUBackwardRow(unsigned long i, const T* factors, const unsigned long* rows,
                                                 const unsigned long* diagonal, const Idx* columns, T* output,
                                                 unsigned long block_size, unsigned long block_entries,
                                                 unsigned long domain_points) {
  const auto out_i = i * block_size;
  T rhs[ILU_MAX_BLOCK];
  for (unsigned long i_var = 0; i_var < block_size; ++i_var) rhs[i_var] = output[out_i + i_var];
  for (auto index = diagonal[i] + 1; index < rows[i + 1]; ++index) {
    const unsigned long j = columns[index];
    if (j >= domain_points) break; /*--- halo columns are not part of the local triangular solve ---*/
    const auto out_j = j * block_size;
    const auto block = factors + index * block_entries;
    for (unsigned long i_var = 0; i_var < block_size; ++i_var) {
      T value = 0;
      for (unsigned long j_var = 0; j_var < block_size; ++j_var) value += block[i_var * block_size + j_var] * output[out_j + j_var];
      rhs[i_var] -= value;
    }
  }
  const auto inv_diag = factors + diagonal[i] * block_entries;
  for (unsigned long i_var = 0; i_var < block_size; ++i_var) {
    T value = 0;
    for (unsigned long j_var = 0; j_var < block_size; ++j_var) value += inv_diag[i_var * block_size + j_var] * rhs[j_var];
    output[out_i + i_var] = value;
  }
}
}  // namespace

/*! \brief Refinement H: 32-bit copies of the local column / level-row indices (built once, patterns immutable). */
template <class ScalarType>
void CSysMatrix<ScalarType>::EnsureKokkosIndex32(bool ilu) const {
  static const bool enabled = [] {
    const char* e = std::getenv("SU2_KOKKOS_INDEX32");
    return !(e != nullptr && std::string(e) == "0");
  }();
  /*--- Every local point index must fit (row / value offsets stay 64-bit, so nnz itself may exceed 2^32). ---*/
  const bool fits = nPoint < static_cast<unsigned long>(std::numeric_limits<std::uint32_t>::max());
  auto narrow = [](const unsigned long* src, unsigned long n) {
    std::vector<std::uint32_t> v(std::max<unsigned long>(n, 1), 0u);
    for (unsigned long k = 0; k < n; ++k) v[k] = static_cast<std::uint32_t>(src[k]);
    return GPUMemoryAllocation::gpu_alloc_cpy<const std::uint32_t>(v.data(), v.size() * sizeof(std::uint32_t));
  };
  if (!ilu && !index32_checked) {
    index32_checked = true;
    if (enabled && fits && col_ind != nullptr) d_col_ind32 = narrow(col_ind, nnz);
  }
  if (ilu && !index32_ilu_checked) {
    index32_ilu_checked = true;
    if (enabled && fits && col_ind_ilu != nullptr && !levels_ilu.empty()) {
      d_col_ind_ilu32 = narrow(col_ind_ilu, nnz_ilu);
      d_ilu_level_rows32 = narrow(levels_ilu.innerIdx(), levels_ilu.getNumNonZeros());
    }
  }
}

/*! \brief Refinement D/H: the hybrid ILU sweeps, templated on the column / level-row index type (free function:
 *         device lambdas are not allowed in private members for nvcc). */
template <class ScalarType, class Idx>
void ILUHybridSweeps(const std::vector<unsigned long>& ilu_apply_seg, const unsigned long* level_ptr_h,
                     const ScalarType* factors, const unsigned long* rows, const unsigned long* diagonal,
                     const Idx* columns, const unsigned long* level_ptr, const Idx* level_rows, const ScalarType* input,
                     ScalarType* output, unsigned long bsz, unsigned long bent, unsigned long nPD) {
  using execution_space = Kokkos::DefaultExecutionSpace;
  using team_policy = Kokkos::TeamPolicy<execution_space>;
  using member_type = typename team_policy::member_type;
  using range_policy = Kokkos::RangePolicy<execution_space, Kokkos::IndexType<unsigned long>>;
  execution_space exec;
  const int team_size = static_cast<int>(std::min<long>(64, static_cast<long>(exec.concurrency())));
  /*--- Forward sweep: segments in level order on one execution-space instance (stream order = level order). ---*/
  for (size_t s = 0; s + 2 < ilu_apply_seg.size(); s += 3) {
    const unsigned long l0 = ilu_apply_seg[s], l1 = ilu_apply_seg[s + 1];
    if (ilu_apply_seg[s + 2]) {
      for (auto level = l0; level < l1; ++level)
        Kokkos::parallel_for("SU2::KokkosILUForwardLevel", range_policy(exec, level_ptr_h[level], level_ptr_h[level + 1]),
                             KOKKOS_LAMBDA(const unsigned long k) {
                               DeviceILUForwardRow(level_rows[k], factors, rows, diagonal, columns, input, output, bsz, bent);
                             });
    } else {
      Kokkos::parallel_for(
          "SU2::KokkosILUForwardSegment", team_policy(exec, 1, team_size), KOKKOS_LAMBDA(const member_type& team) {
            for (unsigned long level = l0; level < l1; ++level) {
              Kokkos::parallel_for(Kokkos::TeamThreadRange(team, level_ptr[level], level_ptr[level + 1]),
                                   [&](const unsigned long k) {
                                     DeviceILUForwardRow(level_rows[k], factors, rows, diagonal, columns, input, output,
                                                         bsz, bent);
                                   });
              team.team_barrier();
            }
          });
    }
  }

  /*--- Backward sweep: segments and levels in reverse order. ---*/
  for (size_t s = ilu_apply_seg.size(); s >= 3; s -= 3) {
    const unsigned long l0 = ilu_apply_seg[s - 3], l1 = ilu_apply_seg[s - 2];
    if (ilu_apply_seg[s - 1]) {
      for (auto lp1 = l1; lp1 > l0; --lp1) {
        const auto level = lp1 - 1;
        Kokkos::parallel_for("SU2::KokkosILUBackwardLevel", range_policy(exec, level_ptr_h[level], level_ptr_h[level + 1]),
                             KOKKOS_LAMBDA(const unsigned long k) {
                               DeviceILUBackwardRow(level_rows[k], factors, rows, diagonal, columns, output, bsz, bent, nPD);
                             });
      }
    } else {
      Kokkos::parallel_for(
          "SU2::KokkosILUBackwardSegment", team_policy(exec, 1, team_size), KOKKOS_LAMBDA(const member_type& team) {
            for (unsigned long lp1 = l1; lp1 > l0; --lp1) {
              const auto level = lp1 - 1;
              Kokkos::parallel_for(Kokkos::TeamThreadRange(team, level_ptr[level], level_ptr[level + 1]),
                                   [&](const unsigned long k) {
                                     DeviceILUBackwardRow(level_rows[k], factors, rows, diagonal, columns, output, bsz,
                                                          bent, nPD);
                                   });
              team.team_barrier();
            }
          });
    }
  }
  exec.fence("SU2::Kokkos hybrid ILU triangular solve complete");
}

/*!
 * \brief Refinement D: hybrid ILU apply. Levels with >= wide rows run as one RangePolicy launch each (all SMs);
 *        runs of consecutive narrow levels run in one single-team launch with team barriers (as the persistent
 *        kernel). Backward: the same segments in reverse order, levels reversed inside each segment. Rows of a level
 *        are independent and each row executes the persistent kernel's statements -> bitwise identical results.
 *        Public member (encloses KOKKOS_LAMBDA, nvcc rule).
 */
template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosILUApplyHybrid(const CSysVector<ScalarType>& vec, CSysVector<ScalarType>& prod) const {

  if (nVar != nEqn || nVar > ILU_MAX_BLOCK)
    SU2_MPI::Error("Kokkos hybrid ILU apply needs square blocks <= 20.", CURRENT_FUNCTION);

  const unsigned long n_levels = levels_ilu.getOuterSize();
  const unsigned long* level_ptr_h = levels_ilu.outerPtr();
  EnsureKokkosIndex32(true);
  const unsigned long bsz = nVar, bent = nVar * nVar, nPD = nPointDomain;
  const bool idx32 = (d_col_ind_ilu32 != nullptr && d_ilu_level_rows32 != nullptr);
  auto sweeps = [&](const std::vector<unsigned long>& seg) {
    if (idx32)
      ILUHybridSweeps<ScalarType, std::uint32_t>(seg, level_ptr_h, d_ILU_matrix, d_row_ptr_ilu, d_dia_ptr_ilu,
                                                 d_col_ind_ilu32, d_ilu_level_ptr, d_ilu_level_rows32,
                                                 vec.GetDevicePointer(), prod.GetDevicePointer(), bsz, bent, nPD);
    else
      ILUHybridSweeps<ScalarType, unsigned long>(seg, level_ptr_h, d_ILU_matrix, d_row_ptr_ilu, d_dia_ptr_ilu,
                                                 d_col_ind_ilu, d_ilu_level_ptr, d_ilu_level_rows,
                                                 vec.GetDevicePointer(), prod.GetDevicePointer(), bsz, bent, nPD);
  };

  if (ilu_apply_seg.empty() && n_levels > 0) {
    const std::vector<unsigned long> ptr(level_ptr_h, level_ptr_h + n_levels + 1);
    unsigned long wide = ILUApplyWideThreshold();
    std::ostringstream tuneReport;
    if (wide == ILU_WIDE_AUTO) {
      /*--- R3 auto-tuning: every threshold gives bitwise identical results (rows of a level are independent and
       *    each row keeps its statements), so the first apply times a few candidates on the actual factors and
       *    keeps the fastest. Adapts to the device (launch latency vs. single-team throughput: V100, GH200,
       *    Intel GPUs) and to the level-width distribution of the mesh. 1 = every level launched, 2^62 = every
       *    level in single-team segments (the persistent schedule). Each candidate: best of 2 (first = warm-up). ---*/
      /*--- R3 review: 5 candidates, 1 timed apply each after one warm-up (was 9 x 2): the tuning overhead showed in
       *    the 3.5 s gate runs (auto 3.38 s vs fixed 256 3.31 s). ---*/
      const unsigned long cand[] = {1ul, 64ul, 256ul, 1024ul, 1ul << 62};
      double best = 1e300;
      tuneReport << " auto:";
      for (const auto c : cand) {
        std::vector<unsigned long> seg;
        SegmentLevels(ptr, n_levels, c, seg);
        double t = 1e300;
        if (c == cand[0]) sweeps(seg); /*--- one warm-up for the whole tuning ---*/
        for (int rep = 0; rep < 1; ++rep) {
          Kokkos::Timer timer;
          sweeps(seg); /*--- fenced inside ---*/
          t = std::min(t, timer.seconds());
        }
        tuneReport << " " << (c == (1ul << 62) ? std::string("inf") : std::to_string(c)) << "=" << t * 1e6 << "us";
        if (t < best) { best = t; wide = c; }
      }
    }
    SegmentLevels(ptr, n_levels, wide, ilu_apply_seg);
    static bool reported = false;
    if (!reported && SU2_MPI::GetRank() == MASTER_NODE) {
      reported = true;
      std::cout << "[KOKKOS] ILU device apply: hybrid (wide >= "
                << (wide == (1ul << 62) ? std::string("inf") : std::to_string(wide)) << " rows; levels=" << n_levels
                << " wide=" << CountWide(ilu_apply_seg) << " segments=" << ilu_apply_seg.size() / 3 << ")"
                << tuneReport.str() << std::endl;
    }
  }
  sweeps(ilu_apply_seg);
}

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
  int rows = 2;    /*--- rows per team (team size); 2 x 16 fastest on V100 (0.5M AIR-5 benchmark) ---*/
  int vec = 16;    /*--- vector length (power of 2) ---*/
};

/*! \brief Perf (opt-in): SU2_KOKKOS_ILU_JAC_FP32=1 -> the Jacobi apply reads an FP32 copy of the ILU factors
 *         (arithmetic and accumulation stay in the working precision). */
bool ILUJacobiFP32() {
  static const bool on = ILUJacobiEnvInt("SU2_KOKKOS_ILU_JAC_FP32", 0, 0, 1) == 1;
  return on;
}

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
    r.rows = ILUJacobiEnvInt("SU2_KOKKOS_ILU_JAC_ROWS", r.rows, 1, 1024);
    r.vec = ILUJacobiEnvInt("SU2_KOKKOS_ILU_JAC_VEC", r.vec, 1, 1024);
    /*--- launch configuration: valid on the backend (CUDA/HIP warps, SYCL sub-groups), checked before any launch ---*/
    const int vmax = static_cast<int>(Kokkos::TeamPolicy<Kokkos::DefaultExecutionSpace>::vector_length_max());
    if ((r.vec & (r.vec - 1)) != 0 || r.vec > vmax)
      SU2_MPI::Error("SU2_KOKKOS_ILU_JAC_VEC must be a power of 2 <= " + std::to_string(vmax) + " on this backend.",
                     CURRENT_FUNCTION);
    if (r.kernel == 2 && r.rows * r.vec > 1024)
      SU2_MPI::Error("SU2_KOKKOS_ILU_JAC_ROWS * SU2_KOKKOS_ILU_JAC_VEC must be <= 1024 (team size limit).",
                     CURRENT_FUNCTION);
    return r;
  }();
  return t;
}

/*! \brief One row of a forward sweep, thread-per-row; NB > 0 compile-time block size, NB == 0 runtime (bsz). */
template <class T, class FT, class Idx, int NB>
KOKKOS_INLINE_FUNCTION void JacFwdRow(unsigned long i, const FT* factors, const unsigned long* rows,
                                      const unsigned long* diag, const Idx* cols, const T* b,
                                      const T* yo, T* yn, T* z, unsigned long bsz_rt) {
  constexpr unsigned long CAP = NB > 0 ? NB : ILU_MAX_BLOCK;
  const unsigned long bsz = NB > 0 ? NB : bsz_rt, bent = bsz * bsz;
  T acc[CAP];
  for (unsigned long a = 0; a < bsz; ++a) acc[a] = b[i * bsz + a];
  for (auto idx = rows[i]; idx < diag[i]; ++idx) {
    const unsigned long j = cols[idx];
    const FT* blk = factors + idx * bent;
    for (unsigned long a = 0; a < bsz; ++a) {
      T v = 0;
      for (unsigned long c = 0; c < bsz; ++c) v += blk[a * bsz + c] * yo[j * bsz + c];
      acc[a] -= v;
    }
  }
  for (unsigned long a = 0; a < bsz; ++a) yn[i * bsz + a] = acc[a];
  if (z != nullptr) { /*--- fused x^0 = Dinv y ---*/
    const FT* dinv = factors + diag[i] * bent;
    for (unsigned long a = 0; a < bsz; ++a) {
      T v = 0;
      for (unsigned long c = 0; c < bsz; ++c) v += dinv[a * bsz + c] * acc[c];
      z[i * bsz + a] = v;
    }
  }
}

/*! \brief One row of a backward sweep, thread-per-row. */
template <class T, class FT, class Idx, int NB>
KOKKOS_INLINE_FUNCTION void JacBwdRow(unsigned long i, const FT* factors, const unsigned long* rows,
                                      const unsigned long* diag, const Idx* cols, const T* y,
                                      const T* xo, T* xn, unsigned long nPD, unsigned long bsz_rt) {
  constexpr unsigned long CAP = NB > 0 ? NB : ILU_MAX_BLOCK;
  const unsigned long bsz = NB > 0 ? NB : bsz_rt, bent = bsz * bsz;
  T rhs[CAP];
  for (unsigned long a = 0; a < bsz; ++a) rhs[a] = y[i * bsz + a];
  for (auto idx = diag[i] + 1; idx < rows[i + 1]; ++idx) {
    const unsigned long j = cols[idx];
    if (j >= nPD) break; /*--- halo columns are not part of the local triangular solve ---*/
    const FT* blk = factors + idx * bent;
    for (unsigned long a = 0; a < bsz; ++a) {
      T v = 0;
      for (unsigned long c = 0; c < bsz; ++c) v += blk[a * bsz + c] * xo[j * bsz + c];
      rhs[a] -= v;
    }
  }
  const FT* dinv = factors + diag[i] * bent;
  for (unsigned long a = 0; a < bsz; ++a) {
    T v = 0;
    for (unsigned long c = 0; c < bsz; ++c) v += dinv[a * bsz + c] * rhs[c];
    xn[i * bsz + a] = v;
  }
}

/*! \brief Complete Jacobi ILU apply for one block size (NB == 0: runtime). */
template <class T, class FT, class Idx, int NB>
void ILUJacobiApplyNB(const FT* factors, const unsigned long* rows, const unsigned long* diag,
                      const Idx* cols, const T* b, T* out, T* tmp, unsigned long nPD,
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
        JacFwdRow<T, FT, Idx, NB>(i, factors, rows, diag, cols, b, yo, yn, zz, bsz);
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
              const FT* blk = factors + idx * bent + a * bsz;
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
              const FT* dinv = factors + diag[i] * bent + a * bsz;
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
        JacBwdRow<T, FT, Idx, NB>(i, factors, rows, diag, cols, y, xo, xn, nPD, bsz);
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
              const FT* blk = factors + idx * bent + a * bsz;
              T v = 0;
              for (unsigned long c = 0; c < (NB > 0 ? NB : bsz); ++c) v += blk[c] * xo[j * bsz + c];
              rhs -= v;
            }
            sh(tr * bsz + a) = rhs;
          });
          m.team_barrier();
          Kokkos::parallel_for(Kokkos::ThreadVectorRange(m, bsz), [&](const unsigned long a) {
            if (!active) return;
            const FT* dinv = factors + diag[i] * bent + a * bsz;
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
template <class T, class FT, class Idx>
void ILUJacobiKernels(const FT* factors, const unsigned long* rows, const unsigned long* diag,
                      const Idx* cols, const T* b, T* out, T* tmp, unsigned long nPD,
                      unsigned long bsz, int nsweep, const ILUJacobiTuning& tune) {
#define SU2_ILUJAC_CASE(N) case N: ILUJacobiApplyNB<T, FT, Idx, N>(factors, rows, diag, cols, b, out, tmp, nPD, bsz, nsweep, tune); return;
  if (tune.kernel != 0) {
    switch (bsz) {
      SU2_ILUJAC_CASE(5) SU2_ILUJAC_CASE(6) SU2_ILUJAC_CASE(7) SU2_ILUJAC_CASE(8) SU2_ILUJAC_CASE(9)
      SU2_ILUJAC_CASE(10) SU2_ILUJAC_CASE(11) SU2_ILUJAC_CASE(12) SU2_ILUJAC_CASE(13)
      default: break;
    }
  }
#undef SU2_ILUJAC_CASE
  ILUJacobiApplyNB<T, FT, Idx, 0>(factors, rows, diag, cols, b, out, tmp, nPD, bsz, nsweep, tune);
}
}  // namespace

namespace {
/*! \brief Perf: FP64 -> FP32 copy of the ILU factors for SU2_KOKKOS_ILU_JAC_FP32. */
template <class T>
void ILUJacobiToFP32(const T* src, float* dst, unsigned long count) {
  Kokkos::parallel_for("ILUJacobiToFP32", Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace>(0, count),
                       KOKKOS_LAMBDA(const unsigned long k) { dst[k] = static_cast<float>(src[k]); });
}
}  // namespace

template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosILUApplyJacobi(const CSysVector<ScalarType>& vec, CSysVector<ScalarType>& prod) const {
  if (nVar != nEqn || nVar > ILU_MAX_BLOCK)
    SU2_MPI::Error("Kokkos Jacobi ILU apply needs square blocks <= 20.", CURRENT_FUNCTION);
  const unsigned long bsz = nVar, nPD = nPointDomain, n = nPD * nVar;
  if (ilu_jacobi_tmp_size < 3 * n) {
    GPUMemoryAllocation::gpu_free(d_ilu_jacobi_tmp);
    d_ilu_jacobi_tmp = GPUMemoryAllocation::gpu_alloc<ScalarType>(std::max<unsigned long>(3 * n, 1) * sizeof(ScalarType));
    ilu_jacobi_tmp_size = 3 * n;
  }
  if (ilu_jac_sweeps == 0) ilu_jac_sweeps = ILUJacobiSweeps();
  const int nsweep = ilu_jac_sweeps;
  static bool reported = false;
  if (!reported && SU2_MPI::GetRank() == MASTER_NODE) {
    reported = true;
    const auto t = ILUJacobiTune();
    std::cout << "[KOKKOS] ILU device apply: jacobi (sweeps=" << nsweep << " per triangular solve; kernel="
              << (t.kernel == 0 ? "row" : t.kernel == 1 ? "rowt" : "team") << " rows/team=" << t.rows
              << " vector=" << t.vec << "; approximate, " << levels_ilu.getOuterSize()
              << " exact levels replaced)" << std::endl;
  }
  /*--- 32-bit local column indices (refinement H infrastructure, SU2_KOKKOS_INDEX32=0 disables) ---*/
  EnsureKokkosIndex32(true);
  const bool idx32 = (d_col_ind_ilu32 != nullptr);
  const bool fp32 = ILUJacobiFP32();
  if (fp32 && ilu_f32_version != ilu_factor_version) {
    const unsigned long count = nnz_ilu * nVar * nVar;
    if (ilu_f32_size < count) {
      GPUMemoryAllocation::gpu_free(d_ilu_f32);
      d_ilu_f32 = GPUMemoryAllocation::gpu_alloc<float>(std::max<unsigned long>(count, 1) * sizeof(float));
      ilu_f32_size = count;
    }
    ILUJacobiToFP32(d_ILU_matrix, d_ilu_f32, count);
    ilu_f32_version = ilu_factor_version;
  }
  static bool reportedPerf = false;
  if (!reportedPerf && SU2_MPI::GetRank() == MASTER_NODE) {
    reportedPerf = true;
    std::cout << "[KOKKOS] ILU jacobi: factors " << (fp32 ? "FP32 copy" : "FP64") << ", columns "
              << (idx32 ? "32-bit" : "64-bit") << std::endl;
  }
  const auto* b_ = vec.GetDevicePointer();
  auto* x_ = prod.GetDevicePointer();
  const auto tune = ILUJacobiTune();
  if (fp32 && idx32)
    ILUJacobiKernels<ScalarType, float, std::uint32_t>(d_ilu_f32, d_row_ptr_ilu, d_dia_ptr_ilu, d_col_ind_ilu32, b_, x_,
                                                       d_ilu_jacobi_tmp, nPD, bsz, nsweep, tune);
  else if (fp32)
    ILUJacobiKernels<ScalarType, float, unsigned long>(d_ilu_f32, d_row_ptr_ilu, d_dia_ptr_ilu, d_col_ind_ilu, b_, x_,
                                                       d_ilu_jacobi_tmp, nPD, bsz, nsweep, tune);
  else if (idx32)
    ILUJacobiKernels<ScalarType, ScalarType, std::uint32_t>(d_ILU_matrix, d_row_ptr_ilu, d_dia_ptr_ilu, d_col_ind_ilu32,
                                                            b_, x_, d_ilu_jacobi_tmp, nPD, bsz, nsweep, tune);
  else
    ILUJacobiKernels<ScalarType, ScalarType, unsigned long>(d_ILU_matrix, d_row_ptr_ilu, d_dia_ptr_ilu, d_col_ind_ilu,
                                                            b_, x_, d_ilu_jacobi_tmp, nPD, bsz, nsweep, tune);
}

/*--- Adaptive Jacobi ILU (2026-12-01): more sweeps when the Krylov solve misses its tolerance, fewer after
 *    5 consecutive easy solves (<= half the iteration limit), exact ILU for the rest of the run after 3
 *    consecutive failures at the maximum. Inputs are global (MPI-reduced norms), so all ranks agree. ---*/
template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosILUJacobiFeedback(unsigned long iterations, unsigned long max_iter,
                                                      bool converged) const {
  const auto a = ILUJacobiAuto();
  if (!a.on || ilu_jac_fallback || ILUJacobiSweeps() == 0) return;
  if (ilu_jac_sweeps == 0) ilu_jac_sweeps = ILUJacobiSweeps();
  const int before = ilu_jac_sweeps;
  if (!converged) {
    ilu_jac_good = 0;
    if (ilu_jac_sweeps < a.max) { ilu_jac_sweeps = std::min(2 * ilu_jac_sweeps, a.max); ilu_jac_fail = 0; }
    else if (++ilu_jac_fail >= 3) ilu_jac_fallback = true;
  } else {
    ilu_jac_fail = 0;
    if (2 * iterations <= max_iter) {
      if (++ilu_jac_good >= 5 && ilu_jac_sweeps > a.min) { --ilu_jac_sweeps; ilu_jac_good = 0; }
    } else {
      ilu_jac_good = 0;
    }
  }
  if (SU2_MPI::GetRank() == MASTER_NODE) {
    if (ilu_jac_fallback)
      std::cout << "[KOKKOS] ILU jacobi auto: " << a.max << " sweeps failed 3 solves in a row -> exact ILU apply" << std::endl;
    else if (ilu_jac_sweeps != before)
      std::cout << "[KOKKOS] ILU jacobi auto: sweeps " << before << " -> " << ilu_jac_sweeps << " (last solve "
                << iterations << "/" << max_iter << (converged ? " converged)" : " NOT converged)") << std::endl;
  }
}

template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosComputeILUPreconditioner(const CSysVector<ScalarType>& vec,
                                                            CSysVector<ScalarType>& prod,
                                                            CGeometry* geometry,
                                                            const CConfig* config) const {
  if (d_ILU_matrix == nullptr || d_row_ptr_ilu == nullptr || d_dia_ptr_ilu == nullptr ||
      d_col_ind_ilu == nullptr || d_ilu_level_ptr == nullptr || d_ilu_level_rows == nullptr ||
      levels_ilu.empty()) {
    SU2_MPI::Error("Kokkos ILU device storage is not initialized.", CURRENT_FUNCTION);
  }

#ifndef NDEBUG
  if (vec.GetNVar() != nVar || prod.GetNVar() != nVar)
    SU2_MPI::Error("Incompatible vector dimensions in Kokkos ILU apply.", CURRENT_FUNCTION);
#endif

  /*--- GPU ILU (2026-12-01): SU2_KOKKOS_ILU_APPLY=jacobi (approximate, opt-in). ---*/
  if (ILUJacobiSweeps() > 0 && !ilu_jac_fallback) {
    KokkosILUApplyJacobi(vec, prod);
    if (config->GetKokkosGPUAwareMPI()) KokkosGPUAwareHaloExchange(prod, geometry, false);
    else KokkosHostStagedHaloExchange(prod, geometry, false);
    return;
  }

  /*--- Refinement D: SU2_KOKKOS_ILU_APPLY=hybrid (this persistent kernel stays the default reference). ---*/
  if (ILUApplyWideThreshold() > 0) {
    KokkosILUApplyHybrid(vec, prod);
    if (config->GetKokkosGPUAwareMPI()) KokkosGPUAwareHaloExchange(prod, geometry, false);
    else KokkosHostStagedHaloExchange(prod, geometry, false);
    return;
  }

  using execution_space = Kokkos::DefaultExecutionSpace;
  using team_policy = Kokkos::TeamPolicy<execution_space>;
  using member_type = typename team_policy::member_type;

  execution_space exec;

  /*--- 64 threads was tuned for V100. Cap by backend concurrency so host
   * backends (Serial: max team size 1) remain valid. ---*/
  const int ilu_team_size = static_cast<int>(
      std::min<long>(64, static_cast<long>(exec.concurrency())));

  const auto factors = d_ILU_matrix;
  const auto rows = d_row_ptr_ilu;
  const auto diagonal = d_dia_ptr_ilu;
  const auto columns = d_col_ind_ilu;
  const auto level_ptr = d_ilu_level_ptr;
  const auto level_rows = d_ilu_level_rows;

  const auto input = vec.GetDevicePointer();
  const auto output = prod.GetDevicePointer();

  const auto block_size = nVar;
  const auto block_entries = nVar * nVar;
  const auto n_levels = levels_ilu.getOuterSize();
  const auto domain_points = nPointDomain;

  /*--- Persistent level-scheduled forward substitution.
   *
   * There is deliberately one league team.  Rows within a dependency level
   * execute in parallel through TeamThreadRange, then the complete team
   * synchronizes before advancing to the next level.  This preserves the
   * triangular level ordering while avoiding one kernel launch per level.
   * ---*/
  Kokkos::parallel_for(
      "SU2::KokkosILUForwardPersistent",
      team_policy(exec, 1, ilu_team_size),
      KOKKOS_LAMBDA(const member_type& team) {
        for (unsigned long level = 0; level < n_levels; ++level) {
          const auto begin = level_ptr[level];
          const auto end = level_ptr[level + 1];

          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, begin, end),
              [&](const unsigned long k) {
                const auto i = level_rows[k];
                const auto out_i = i * block_size;

                for (unsigned long i_var = 0; i_var < block_size; ++i_var)
                  output[out_i + i_var] = input[out_i + i_var];

                for (auto index = rows[i]; index < diagonal[i]; ++index) {
                  const auto j = columns[index];
                  const auto out_j = j * block_size;
                  const auto block = factors + index * block_entries;

                  for (unsigned long i_var = 0; i_var < block_size; ++i_var) {
                    ScalarType value = 0;
                    for (unsigned long j_var = 0; j_var < block_size; ++j_var)
                      value += block[i_var * block_size + j_var] *
                               output[out_j + j_var];

                    output[out_i + i_var] -= value;
                  }
                }
              });

          /*--- All rows in this dependency level must finish before any row
           * in the following level starts.  Since league_size == 1 this team
           * barrier synchronizes the complete persistent solve kernel. ---*/
          team.team_barrier();
        }
      });

  /*--- Persistent level-scheduled backward substitution.
   *
   * Same dependency levels are traversed in reverse.  Halo columns are
   * excluded exactly as in the validated CPU/device implementation.
   * ---*/
  Kokkos::parallel_for(
      "SU2::KokkosILUBackwardPersistent",
      team_policy(exec, 1, ilu_team_size),
      KOKKOS_LAMBDA(const member_type& team) {
        for (unsigned long level_plus_one = n_levels;
             level_plus_one > 0; --level_plus_one) {
          const auto level = level_plus_one - 1;
          const auto begin = level_ptr[level];
          const auto end = level_ptr[level + 1];

          Kokkos::parallel_for(
              Kokkos::TeamThreadRange(team, begin, end),
              [&](const unsigned long k) {
                const auto i = level_rows[k];
                const auto out_i = i * block_size;

                ScalarType rhs[20];

                for (unsigned long i_var = 0; i_var < block_size; ++i_var)
                  rhs[i_var] = output[out_i + i_var];

                for (auto index = diagonal[i] + 1;
                     index < rows[i + 1]; ++index) {
                  const auto j = columns[index];

                  /*--- Match CPU BackwardSolve(iPoint,nPointDomain).
                   * Halo columns are not part of the local triangular solve. ---*/
                  if (j >= domain_points) break;

                  const auto out_j = j * block_size;
                  const auto block = factors + index * block_entries;

                  for (unsigned long i_var = 0; i_var < block_size; ++i_var) {
                    ScalarType value = 0;

                    for (unsigned long j_var = 0; j_var < block_size; ++j_var)
                      value += block[i_var * block_size + j_var] *
                               output[out_j + j_var];

                    rhs[i_var] -= value;
                  }
                }

                const auto inv_diag =
                    factors + diagonal[i] * block_entries;

                for (unsigned long i_var = 0; i_var < block_size; ++i_var) {
                  ScalarType value = 0;

                  for (unsigned long j_var = 0; j_var < block_size; ++j_var)
                    value +=
                        inv_diag[i_var * block_size + j_var] * rhs[j_var];

                  output[out_i + i_var] = value;
                }
              });

          team.team_barrier();
        }
      });

  /*--- Forward and backward kernels use the same execution-space instance and
   * are therefore ordered on the same backend queue.  Synchronize once before
   * MPI or host communication consumes the completed triangular solve. ---*/
  exec.fence("SU2::Kokkos persistent ILU triangular solve complete");

  /*--- Preserve existing ILU halo semantics. ---*/
  if (config->GetKokkosGPUAwareMPI()) {
    KokkosGPUAwareHaloExchange(prod, geometry, false);
  } else {
    /* Keep the complete preconditioned vector resident. Only compact halo
     * buffers are staged through host memory for non-GPU-aware MPI. */
    KokkosHostStagedHaloExchange(prod, geometry, false);
  }
}

template <class ScalarType>
void CSysMatrix<ScalarType>::HtDTransfer(bool trigger) const {
  if (!trigger || nnz == 0) return;
  const auto count = nnz * nVar * nEqn;
  Kokkos::deep_copy(DeviceView<ScalarType>(d_matrix, count), HostView<const ScalarType>(matrix, count));
  KokkosTransferLedger::Add(KokkosTransferLedger::MATRIX_H2D, double(count) * sizeof(ScalarType));
}

template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosValuesToHost() {
  if (nnz == 0) return;
  const auto count = nnz * nVar * nEqn;
  Kokkos::deep_copy(HostView<ScalarType>(matrix, count), DeviceView<const ScalarType>(d_matrix, count));
  KokkosTransferLedger::Add(KokkosTransferLedger::MATRIX_D2H, double(count) * sizeof(ScalarType));
}

/*! \brief R3: split the domain rows into "sent to a neighbour" and "interior" (once per geometry). */
template <class ScalarType>
void CSysMatrix<ScalarType>::EnsureKokkosSpMVRowSplit(const CGeometry* geometry) const {
  if (spmv_split_geometry == static_cast<const void*>(geometry)) return;
  GPUMemoryAllocation::gpu_free(d_spmv_bnd_rows);
  GPUMemoryAllocation::gpu_free(d_spmv_int_rows);
  std::vector<char> sent(nPointDomain, 0);
  const auto nSend = geometry->nP2PSend > 0 ? static_cast<unsigned long>(geometry->nPoint_P2PSend[geometry->nP2PSend]) : 0ul;
  for (unsigned long k = 0; k < nSend; ++k) {
    const auto p = geometry->Local_Point_P2PSend[k];
    if (p < nPointDomain) sent[p] = 1;
  }
  std::vector<unsigned long> bnd, in;
  for (unsigned long p = 0; p < nPointDomain; ++p) (sent[p] ? bnd : in).push_back(p);
  spmv_n_bnd = bnd.size();
  spmv_n_int = in.size();
  d_spmv_bnd_rows = DeviceCopyNonEmpty(bnd);
  d_spmv_int_rows = DeviceCopyNonEmpty(in);
  spmv_split_geometry = geometry;
}

template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosMatrixVectorProduct(const CSysVector<ScalarType>& vec,
                                                       CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                       const CConfig* config) const {
#ifndef NDEBUG
  if ((nEqn != vec.GetNVar()) || (nVar != prod.GetNVar()) || (nPoint != prod.GetNBlk()))
    SU2_MPI::Error("Incompatible matrix and vector dimensions in Kokkos SpMV.", CURRENT_FUNCTION);
#endif

  const bool matrix_on_device = kokkos_spmv_mode.active && kokkos_spmv_mode.matrix_on_device;
  const bool input_on_device = kokkos_spmv_mode.active && kokkos_spmv_mode.input_on_device;
  const bool output_to_host = !kokkos_spmv_mode.active || kokkos_spmv_mode.output_to_host;

  /*--- Device-authoritative values (SetKokkosValuesOnDevice) are never overwritten from the stale host copy. ---*/
  if (!matrix_on_device && !kokkos_values_on_device) HtDTransfer();
  if (!input_on_device) vec.HtDTransfer();

  const auto values = d_matrix;
  const auto row_offsets = d_row_ptr;
  const auto columns = d_col_ind;
  const auto input = vec.GetDevicePointer();
  const auto output = prod.GetDevicePointer();
  const auto block_rows = nPointDomain;
  const auto block_size_out = nVar;
  const auto block_size_in = nEqn;

  using execution_space = Kokkos::DefaultExecutionSpace;
  using team_policy = Kokkos::TeamPolicy<execution_space>;
  using member_type = typename team_policy::member_type;
#ifdef HAVE_MPI
  /*--- R3 overlap (SU2_KOKKOS_SPMV_OVERLAP=1, row kernel): rows sent to other ranks first, start the halo exchange,
   *    compute the interior rows while MPI progresses, finish the exchange. Each row is computed by the same code as
   *    in the one-launch kernel -> bitwise identical output; only the launch order changes. ---*/
  if (SelectedSpMVKernel() == KokkosSpMVKernel::ROW && SpMVOverlapEnabled() &&
      (geometry->nP2PSend > 0 || geometry->nP2PRecv > 0)) {
    EnsureKokkosIndex32(false);
    EnsureKokkosSpMVRowSplit(geometry);
    auto rowsOf = [&](unsigned long n, const unsigned long* list) {
      if (d_col_ind32 != nullptr)
        BlockRowSpMV<ScalarType>(block_size_out, block_size_in, n, values, row_offsets, d_col_ind32, input, output, list);
      else
        BlockRowSpMV<ScalarType>(block_size_out, block_size_in, n, values, row_offsets, columns, input, output, list);
    };
    rowsOf(spmv_n_bnd, d_spmv_bnd_rows);
    const auto pending = KokkosVectorHaloBegin(prod, geometry, config->GetKokkosGPUAwareMPI());
    rowsOf(spmv_n_int, d_spmv_int_rows);
    KokkosVectorHaloEnd(pending);
    if (output_to_host) prod.DtHTransfer();
    return;
  }
#endif
  if (SelectedSpMVKernel() == KokkosSpMVKernel::ROW) {
    EnsureKokkosIndex32(false); /*--- refinement H: 32-bit column indices when they fit ---*/
    if (d_col_ind32 != nullptr)
      BlockRowSpMV<ScalarType>(block_size_out, block_size_in, block_rows, values, row_offsets, d_col_ind32, input, output);
    else
      BlockRowSpMV<ScalarType>(block_size_out, block_size_in, block_rows, values, row_offsets, columns, input, output);
  } else if (SelectedSpMVKernel() == KokkosSpMVKernel::WARP &&
             [&] {
               EnsureKokkosIndex32(false);
               return d_col_ind32 != nullptr
                          ? BlockRowSpMVWarpDispatch<ScalarType>(block_size_out, block_size_in, block_rows, values,
                                                                 row_offsets, d_col_ind32, input, output)
                          : BlockRowSpMVWarpDispatch<ScalarType>(block_size_out, block_size_in, block_rows, values,
                                                                 row_offsets, columns, input, output);
             }()) {
    /*--- done (warp kernel) ---*/
  } else
  Kokkos::parallel_for(
      "SU2::BlockCrsSpMV", team_policy(block_rows * block_size_out, Kokkos::AUTO),
      KOKKOS_LAMBDA(const member_type& team) {
        const unsigned long flat_row = team.league_rank();
        const unsigned long row = flat_row / block_size_out;
        const unsigned long block_row = flat_row % block_size_out;
        const unsigned long first_block = row_offsets[row];
        const unsigned long work_count = (row_offsets[row + 1] - first_block) * block_size_in;
        ScalarType sum = 0.0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, work_count),
            [=](const unsigned long work, ScalarType& local_sum) {
              const unsigned long block = first_block + work / block_size_in;
              const unsigned long block_col = work % block_size_in;
              const unsigned long value_offset =
                  block * block_size_out * block_size_in + block_row * block_size_in + block_col;
              const unsigned long vector_offset = columns[block] * block_size_in + block_col;
              local_sum += values[value_offset] * input[vector_offset];
            },
            sum);
        Kokkos::single(Kokkos::PerTeam(team), [=]() { output[flat_row] = sum; });
      });

  if (config->GetKokkosGPUAwareMPI()) {
    KokkosGPUAwareHaloExchange(prod, geometry, output_to_host);
  } else {
    /* Keep the full SpMV result device resident. Only the compact halo
     * send/receive buffers are staged through host memory. */
    KokkosHostStagedHaloExchange(prod, geometry, output_to_host);
  }
}


/*============================== Step 6: device preconditioner builds ==============================*/
namespace {

/*--- RegularizePivot of CSysMatrix.cpp: "const float eps = 1e-12", compared and copysign'ed in the promoted type. ---*/
template <class T>
KOKKOS_INLINE_FUNCTION void DeviceRegularizePivot(T& pivot) {
  using P = std::common_type_t<float, T>;
  const float eps = 1e-12;
  if (Kokkos::abs(pivot) < eps) pivot = Kokkos::copysign(static_cast<P>(eps), static_cast<P>(pivot));
}

/*--- CSysMatrix::MatrixInverse (non-MKL path), same statement order. A is destroyed, M = inv(A). ---*/
template <class T>
KOKKOS_INLINE_FUNCTION void DeviceMatrixInverse(unsigned long nVar, T* A_, T* M_) {
#define A(I, J) A_[(I)*nVar + (J)]
#define M(I, J) M_[(I)*nVar + (J)]
  for (unsigned long iVar = 0; iVar < nVar; iVar++)
    for (unsigned long jVar = 0; jVar < nVar; jVar++) M(iVar, jVar) = T(iVar == jVar);

  for (unsigned long iVar = 1; iVar < nVar; iVar++) {
    for (unsigned long jVar = 0; jVar < iVar; jVar++) {
      DeviceRegularizePivot(A(jVar, jVar));
      T weight = A(iVar, jVar) / A(jVar, jVar);
      for (auto kVar = jVar; kVar < nVar; kVar++) A(iVar, kVar) -= weight * A(jVar, kVar);
      for (unsigned long kVar = 0; kVar <= jVar; kVar++) M(iVar, kVar) -= weight * M(jVar, kVar);
    }
  }
  for (auto iVar = nVar; iVar > 0ul;) {
    iVar--;
    for (auto jVar = iVar + 1; jVar < nVar; jVar++)
      for (unsigned long kVar = 0; kVar < nVar; kVar++) M(iVar, kVar) -= A(iVar, jVar) * M(jVar, kVar);
    DeviceRegularizePivot(A(iVar, iVar));
    for (unsigned long kVar = 0; kVar < nVar; kVar++) M(iVar, kVar) /= A(iVar, iVar);
  }
#undef A
#undef M
}

/*--- gemm_impl of CSysMatrix.inl. ---*/
template <class T>
KOKKOS_INLINE_FUNCTION void DeviceGemm(unsigned long n, const T* a, const T* b, T* c) {
  for (unsigned long i = 0; i < n; i++) {
    for (unsigned long j = 0; j < n; j++) {
      c[i * n + j] = 0.0;
      for (unsigned long k = 0; k < n; k++) c[i * n + j] += a[i * n + k] * b[k * n + j];
    }
  }
}

bool PrecondVerifyEnabled() {
  static const bool on = [] {
    const char* env = std::getenv("SU2_KOKKOS_PRECOND_VERIFY");
    return env != nullptr && std::atoi(env) != 0;
  }();
  return on;
}

template <class T>
unsigned long CountNonBitwise(const T* a, const T* b, size_t n) {
  unsigned long bad = 0;
  for (size_t k = 0; k < n; ++k) bad += (std::memcmp(&a[k], &b[k], sizeof(T)) != 0);
  return bad;
}

}  // namespace

template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosBuildJacobiPreconditioner() {
  if (invM == nullptr || nPointDomain == 0) return;
  if (nVar != nEqn) SU2_MPI::Error("Kokkos Jacobi build needs square blocks.", CURRENT_FUNCTION);
  Kokkos::Timer timer;
  const auto count = nPointDomain * nVar * nVar;
  if (d_invM == nullptr) d_invM = GPUMemoryAllocation::gpu_alloc<ScalarType>(count * sizeof(ScalarType));
  if (d_dia_ptr == nullptr)
    d_dia_ptr = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(dia_ptr, nPointDomain * sizeof(unsigned long));

  using range_policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<unsigned long>>;
  const auto values = d_matrix;
  const auto diag = d_dia_ptr;
  const auto inv = d_invM;
  const unsigned long nv = nVar, bs = nVar * nVar;
  /*--- InverseDiagonalBlock: copy the block (MatrixInverse destroys its input), invert. ---*/
  Kokkos::parallel_for(
      "SU2::KokkosJacobiBuild", range_policy(0ul, nPointDomain), KOKKOS_LAMBDA(const unsigned long i) {
        ScalarType block[MAXNVAR * MAXNVAR];
        const auto* src = values + diag[i] * bs;
        for (unsigned long k = 0; k < bs; ++k) block[k] = src[k];
        DeviceMatrixInverse(nv, block, inv + i * bs);
      });
  Kokkos::fence("SU2::Kokkos Jacobi build complete");
  kokkos_device_builds++;

  if (PrecondVerifyEnabled()) {
    /*--- A/B: host build from the downloaded values (also re-syncs d_invM from the host result). ---*/
    std::vector<ScalarType> dev(count);
    Kokkos::deep_copy(HostView<ScalarType>(dev.data(), count), DeviceView<const ScalarType>(d_invM, count));
    KokkosValuesToHost();
    kokkos_force_host_build = true;
    BuildJacobiPreconditioner();
    kokkos_force_host_build = false;
    kokkos_verify_builds++;
    kokkos_verify_nonbitwise += CountNonBitwise(invM, dev.data(), count);
  }
  kokkos_build_seconds += timer.seconds();
}

template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosBuildILUPreconditioner() {
  if (ILU_matrix == nullptr || nnz_ilu == 0 || levels_ilu.empty()) return;
  if (nVar != nEqn) SU2_MPI::Error("Kokkos ILU build supports square blocks only.", CURRENT_FUNCTION);
  Kokkos::Timer timer;
  EnsureKokkosILUStructure();

  /*--- Perf (opt-in): SU2_KOKKOS_ILU_REUSE=N refactorizes only every N-th build and keeps the previous factors
   *    otherwise (preconditioner from a slightly older Jacobian; the Krylov solve uses the current matrix).
   *    N = 1 (default) is the unchanged behaviour; disabled under SU2_KOKKOS_PRECOND_VERIFY. ---*/
  {
    static const int reuse = ILUJacobiEnvInt("SU2_KOKKOS_ILU_REUSE", 1, 1, 1000);
    static bool reportedReuse = false;
    if (reuse > 1 && !reportedReuse && SU2_MPI::GetRank() == MASTER_NODE) {
      reportedReuse = true;
      std::cout << "[KOKKOS] ILU factor reuse: refactorize every " << reuse << " builds" << std::endl;
    }
    if (reuse > 1 && ilu_factors_valid && !PrecondVerifyEnabled() && (++ilu_reuse_count % reuse) != 0) return;
  }

  using range_policy = Kokkos::RangePolicy<Kokkos::DefaultExecutionSpace, Kokkos::IndexType<unsigned long>>;
  const auto values = d_matrix;
  const auto ilu = d_ILU_matrix;
  const auto rows = d_row_ptr_ilu;
  const auto diagonal = d_dia_ptr_ilu;
  const auto columns = d_col_ind_ilu;
  const auto level_rows = d_ilu_level_rows;
  const unsigned long nv = nVar, bs = nVar * nVar, end = nPointDomain;
  const bool fillIn = (ilu_fill_in != 0);
  const auto iluToMat = d_ilu_to_mat;
  const auto updPtr = d_ilu_upd_ptr;   /*--- refinement E (nullptr -> GetBlock_ILUMatrix search) ---*/
  const auto updPair = d_ilu_upd_pair;
  const bool useMap = (updPtr != nullptr);

  /*--- 4.8 perf: one team per row, block entries / (k-block, entry) pairs spread over the team's threads.
   *    Every block entry is computed by exactly the same statement sequence as the per-row kernel below
   *    (sum initialised to 0.0, k ascending, then Block_ik - sum), so on Serial the factors are bitwise equal.
   *    Within one (iPoint, jPoint) step the updated Block_ik are distinct blocks (distinct kPoint), the steps
   *    themselves stay sequential (team barriers). SU2_KOKKOS_ILU_BUILD=row selects the per-row kernel. ---*/
  static const bool teamBuild = [] {
    const char* env = std::getenv("SU2_KOKKOS_ILU_BUILD");
    return !(env && std::string(env) == "row");
  }();
  static bool reported = false;
  if (!reported && SU2_MPI::GetRank() == MASTER_NODE) {
    reported = true;
    if (fillIn)
      std::cout << "[KOKKOS] ILU(n>0) device build (fill-in " << ilu_fill_in << "): "
                << (teamBuild ? "team-per-row" : "row-per-thread") << std::endl;
    else
      std::cout << "[KOKKOS] ILU(0) device build: " << (teamBuild ? "team-per-row" : "row-per-thread") << std::endl;
  }
  if (teamBuild) {
    using execution_space = Kokkos::DefaultExecutionSpace;
    using team_policy = Kokkos::TeamPolicy<execution_space>;
    using member_type = typename team_policy::member_type;
    using scratch_view = Kokkos::View<ScalarType*, typename execution_space::scratch_memory_space, Kokkos::MemoryUnmanaged>;
    execution_space exec;
    const int team_size = static_cast<int>(std::min<long>(64, static_cast<long>(exec.concurrency())));
    const size_t scratch_bytes = 2 * scratch_view::shmem_size(bs);
    const auto lrows = levels_ilu.outerPtr();

    for (auto level = 0ul; level < levels_ilu.getOuterSize(); ++level) {
      const auto first = lrows[level];
      const auto last = lrows[level + 1];
      if (last <= first) continue;
      const bool firstLevel = (level == 0);
      Kokkos::parallel_for(
          "SU2::KokkosILU0BuildTeam",
          team_policy(exec, static_cast<int>(last - first), team_size)
              .set_scratch_size(0, Kokkos::PerTeam(scratch_bytes)),
          KOKKOS_LAMBDA(const member_type& team) {
            const auto iPoint = level_rows[first + team.league_rank()];
            scratch_view Lij(team.team_scratch(0), bs);
            scratch_view block(team.team_scratch(0), bs);
            const auto rowBeg = rows[iPoint] * bs, rowEnd = rows[iPoint + 1] * bs;

            /*--- InitIluRow (ILU0: direct copy of the row's blocks; ILUn: copy the matching matrix block or zero). ---*/
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, rowBeg, rowEnd), [&](const unsigned long idx) {
              if (!fillIn) {
                ilu[idx] = values[idx];
              } else {
                const auto m = iluToMat[idx / bs];
                ilu[idx] = (m < 0) ? ScalarType(0.0) : values[static_cast<unsigned long>(m) * bs + idx % bs];
              }
            });
            team.team_barrier();

            if (!firstLevel) {
              /*--- BuildIluRow(iPoint, 0, nPointDomain). ---*/
              for (auto index = rows[iPoint]; index < diagonal[iPoint]; ++index) {
                const auto jPoint = columns[index];
                auto* Block_ij = ilu + index * bs;
                const auto* invUjj = ilu + diagonal[jPoint] * bs;

                /*--- Lij = Block_ij * invUjj (gemm_impl, one entry per thread). ---*/
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, bs), [&](const unsigned long v) {
                  const auto i = v / nv, j = v % nv;
                  ScalarType c = 0.0;
                  for (unsigned long kk = 0; kk < nv; kk++) c += Block_ij[i * nv + kk] * invUjj[kk * nv + j];
                  Lij(v) = c;
                });
                team.team_barrier();

                if (useMap) {
                  /*--- Refinement E: precomputed (index_, s) pairs, no search. ---*/
                  const auto pBeg = updPtr[index], pEnd = updPtr[index + 1];
                  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, (pEnd - pBeg) * bs), [&](const unsigned long t) {
                    const auto p = pBeg + t / bs;
                    const auto v = t % bs;
                    ScalarType* Block_ik = ilu + static_cast<unsigned long>(updPair[2 * p + 1]) * bs;
                    const auto* Ujk = ilu + static_cast<unsigned long>(updPair[2 * p]) * bs;
                    const auto i = v / nv, j = v % nv;
                    ScalarType c = 0.0;
                    for (unsigned long kk = 0; kk < nv; kk++) c += Lij(i * nv + kk) * Ujk[kk * nv + j];
                    Block_ik[v] = Block_ik[v] - c;
                  });
                  team.team_barrier();
                  Kokkos::parallel_for(Kokkos::TeamThreadRange(team, bs),
                                       [&](const unsigned long v) { Block_ij[v] = Lij(v); });
                  team.team_barrier();
                  continue;
                }

                /*--- Range of index_ before the CPU's "if (kPoint >= end) break;". ---*/
                const auto kBeg = diagonal[jPoint] + 1;
                auto kEnd = kBeg;
                while (kEnd < rows[jPoint + 1] && columns[kEnd] < end) ++kEnd;

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, (kEnd - kBeg) * bs), [&](const unsigned long t) {
                  const auto index_ = kBeg + t / bs;
                  const auto v = t % bs;
                  const auto kPoint = columns[index_];

                  /*--- GetBlock_ILUMatrix(iPoint, kPoint). ---*/
                  ScalarType* Block_ik = nullptr;
                  const auto searchEnd = (kPoint < iPoint) ? diagonal[iPoint] : rows[iPoint + 1];
                  for (auto s = (kPoint < iPoint) ? rows[iPoint] : diagonal[iPoint]; s < searchEnd; ++s) {
                    if (columns[s] == kPoint) {
                      Block_ik = ilu + s * bs;
                      break;
                    }
                  }
                  if (Block_ik == nullptr) return;

                  const auto* Ujk = ilu + index_ * bs;
                  const auto i = v / nv, j = v % nv;
                  ScalarType c = 0.0;
                  for (unsigned long kk = 0; kk < nv; kk++) c += Lij(i * nv + kk) * Ujk[kk * nv + j];
                  Block_ik[v] = Block_ik[v] - c;
                });
                team.team_barrier();

                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, bs),
                                     [&](const unsigned long v) { Block_ij[v] = Lij(v); });
                team.team_barrier();
              }
            }

            /*--- InvertDiagonalBlockILUMatrix(iPoint). ---*/
            auto* Uii = ilu + diagonal[iPoint] * bs;
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, bs), [&](const unsigned long v) { block(v) = Uii[v]; });
            team.team_barrier();
            Kokkos::single(Kokkos::PerTeam(team), [&]() { DeviceMatrixInverse(nv, block.data(), Uii); });
          });
    }
  }

  /*--- Same per-row operations as BuildILUPreconditioner (level-scheduled branch). Rows of one level only read
   *    rows of earlier levels and write their own blocks, so the row order within a level does not matter. ---*/
  for (auto level = 0ul; level < (teamBuild ? 0ul : levels_ilu.getOuterSize()); ++level) {
    const auto first = levels_ilu.outerPtr()[level];
    const auto last = levels_ilu.outerPtr()[level + 1];
    const bool firstLevel = (level == 0);
    Kokkos::parallel_for(
        "SU2::KokkosILU0Build", range_policy(first, last), KOKKOS_LAMBDA(const unsigned long k) {
          const auto iPoint = level_rows[k];

          /*--- InitIluRow (ILU0: direct copy of the row's blocks; ILUn: copy the matching matrix block or zero). ---*/
          for (auto idx = rows[iPoint] * bs; idx < rows[iPoint + 1] * bs; ++idx) {
            if (!fillIn) {
              ilu[idx] = values[idx];
            } else {
              const auto m = iluToMat[idx / bs];
              ilu[idx] = (m < 0) ? ScalarType(0.0) : values[static_cast<unsigned long>(m) * bs + idx % bs];
            }
          }

          if (!firstLevel) {
            /*--- BuildIluRow(iPoint, 0, nPointDomain). ---*/
            ScalarType Lij[MAXNVAR * MAXNVAR], Lij_Ujk[MAXNVAR * MAXNVAR];
            for (auto index = rows[iPoint]; index < diagonal[iPoint]; ++index) {
              const auto jPoint = columns[index];
              auto* Block_ij = ilu + index * bs;
              const auto* invUjj = ilu + diagonal[jPoint] * bs;
              DeviceGemm(nv, Block_ij, invUjj, Lij);

              if (useMap) {
                /*--- Refinement E: precomputed (index_, s) pairs, no search. ---*/
                for (auto p = updPtr[index]; p < updPtr[index + 1]; ++p) {
                  ScalarType* Block_ik = ilu + static_cast<unsigned long>(updPair[2 * p + 1]) * bs;
                  const auto* Ujk = ilu + static_cast<unsigned long>(updPair[2 * p]) * bs;
                  DeviceGemm(nv, Lij, Ujk, Lij_Ujk);
                  for (unsigned long v = 0; v < bs; ++v) Block_ik[v] = Block_ik[v] - Lij_Ujk[v];
                }
                for (unsigned long v = 0; v < bs; ++v) Block_ij[v] = Lij[v];
                continue;
              }

              for (auto index_ = diagonal[jPoint] + 1; index_ < rows[jPoint + 1]; ++index_) {
                const auto kPoint = columns[index_];
                if (kPoint >= end) break;

                /*--- GetBlock_ILUMatrix(iPoint, kPoint). ---*/
                ScalarType* Block_ik = nullptr;
                const auto searchEnd = (kPoint < iPoint) ? diagonal[iPoint] : rows[iPoint + 1];
                for (auto s = (kPoint < iPoint) ? rows[iPoint] : diagonal[iPoint]; s < searchEnd; ++s) {
                  if (columns[s] == kPoint) {
                    Block_ik = ilu + s * bs;
                    break;
                  }
                }
                if (Block_ik == nullptr) continue;

                const auto* Ujk = ilu + index_ * bs;
                DeviceGemm(nv, Lij, Ujk, Lij_Ujk);
                for (unsigned long v = 0; v < bs; ++v) Block_ik[v] = Block_ik[v] - Lij_Ujk[v];
              }
              for (unsigned long v = 0; v < bs; ++v) Block_ij[v] = Lij[v];
            }
          }

          /*--- InvertDiagonalBlockILUMatrix(iPoint). ---*/
          ScalarType block[MAXNVAR * MAXNVAR];
          auto* Uii = ilu + diagonal[iPoint] * bs;
          for (unsigned long v = 0; v < bs; ++v) block[v] = Uii[v];
          DeviceMatrixInverse(nv, block, Uii);
        });
  }
  Kokkos::fence("SU2::Kokkos ILU(0) build complete");
  kokkos_device_builds++;
  ilu_factors_valid = true;
  ++ilu_factor_version;

  if (PrecondVerifyEnabled()) {
    /*--- A/B: host build from the downloaded values; the host factors are compared and then synced (run continues
     *    with the host result, identical if bitwise). ---*/
    const auto count = nnz_ilu * bs;
    std::vector<ScalarType> dev(count);
    Kokkos::deep_copy(HostView<ScalarType>(dev.data(), count), DeviceView<const ScalarType>(d_ILU_matrix, count));
    KokkosValuesToHost();
    kokkos_force_host_build = true;
    BuildILUPreconditioner();
    kokkos_force_host_build = false;
    kokkos_verify_builds++;
    /*--- Only the factorized rows (those in levels_ilu) are defined. ---*/
    unsigned long bad = 0;
    for (auto k = 0ul; k < levels_ilu.getNumNonZeros(); ++k) {
      const auto i = levels_ilu.innerIdx()[k];
      const auto b = row_ptr_ilu[i] * bs, e = row_ptr_ilu[i + 1] * bs;
      bad += CountNonBitwise(ILU_matrix + b, dev.data() + b, e - b);
    }
    kokkos_verify_nonbitwise += bad;
  }
  kokkos_build_seconds += timer.seconds();
}


/*============================== 4.6: device LU_SGS apply ==============================*/
namespace {

/*--- CSysMatrix::Gauss_Elimination(ScalarType*, ScalarType*) (non-MKL path), same statement order. A is destroyed. ---*/
template <class T>
KOKKOS_INLINE_FUNCTION void DeviceGaussElimination(unsigned long nVar, T* A_, T* vec) {
#define A(I, J) A_[(I)*nVar + (J)]
  for (unsigned long iVar = 1; iVar < nVar; iVar++) {
    for (unsigned long jVar = 0; jVar < iVar; jVar++) {
      DeviceRegularizePivot(A(jVar, jVar));
      T weight = A(iVar, jVar) / A(jVar, jVar);
      for (unsigned long kVar = jVar; kVar < nVar; kVar++) A(iVar, kVar) -= weight * A(jVar, kVar);
      vec[iVar] -= weight * vec[jVar];
    }
  }
  for (unsigned long iVar = nVar; iVar > 0ul;) {
    iVar--;
    for (unsigned long jVar = iVar + 1; jVar < nVar; jVar++) vec[iVar] -= A(iVar, jVar) * vec[jVar];
    DeviceRegularizePivot(A(iVar, iVar));
    vec[iVar] /= A(iVar, iVar);
  }
#undef A
}

/*--- One row of the forward sweep of ComputeLU_SGSPreconditioner (body of the former single-team kernel, unchanged):
 *    LowerProduct(prod, iPoint, begin, low_prod); VectorSubtraction(&vec[idx], low_prod, &prod[idx]);
 *    Gauss_Elimination(iPoint, &prod[idx]). ---*/
template <unsigned long NMAX, class T>
KOKKOS_INLINE_FUNCTION void DeviceLUSGSForwardRow(unsigned long iPoint, const T* values, const unsigned long* rows,
                                                  const unsigned long* diag, const unsigned long* cols,
                                                  const unsigned long* lbound, const T* input, T* output,
                                                  unsigned long nv, unsigned long ne, unsigned long bs) {
  const auto idx = iPoint * nv;
  T low_prod[NMAX];
  for (unsigned long iVar = 0; iVar < nv; iVar++) low_prod[iVar] = 0.0;
  for (auto index = rows[iPoint]; index < diag[iPoint]; index++) {
    const auto col_j = cols[index];
    if (col_j >= lbound[iPoint]) {
      const auto* a = values + index * bs;
      const auto* b = output + col_j * ne;
      for (unsigned long i = 0; i < nv; i++)
        for (unsigned long j = 0; j < ne; j++) low_prod[i] += a[i * ne + j] * b[j];
    }
  }
  for (unsigned long iVar = 0; iVar < nv; iVar++) output[idx + iVar] = input[idx + iVar] - low_prod[iVar];
  T block[NMAX * NMAX];
  const auto* src = values + diag[iPoint] * bs;
  for (unsigned long m = 0; m < nv * nv; ++m) block[m] = src[m];
  DeviceGaussElimination(nv, block, output + idx);
}

/*--- One row of the backward sweep (body of the former single-team kernel, unchanged): DiagonalProduct,
 *    UpperProduct (always include halos), VectorSubtraction(dia_prod, up_prod, &prod[idx]), Gauss_Elimination. ---*/
template <unsigned long NMAX, class T>
KOKKOS_INLINE_FUNCTION void DeviceLUSGSBackwardRow(unsigned long iPoint, const T* values, const unsigned long* rows,
                                                   const unsigned long* diag, const unsigned long* cols,
                                                   const unsigned long* ubound, T* output, unsigned long nv,
                                                   unsigned long ne, unsigned long bs, unsigned long nPD) {
  const auto idx = iPoint * nv;
  T up_prod[NMAX], dia_prod[NMAX];
  {
    const auto* a = values + diag[iPoint] * bs;
    const auto* b = output + iPoint * ne;
    for (unsigned long i = 0; i < nv; i++) {
      dia_prod[i] = 0.0;
      for (unsigned long j = 0; j < ne; j++) dia_prod[i] += a[i * ne + j] * b[j];
    }
  }
  for (unsigned long iVar = 0; iVar < nv; iVar++) up_prod[iVar] = 0.0;
  for (auto index = diag[iPoint] + 1; index < rows[iPoint + 1]; index++) {
    const auto col_j = cols[index];
    if (col_j < ubound[iPoint] || col_j >= nPD) {
      const auto* a = values + index * bs;
      const auto* b = output + col_j * ne;
      for (unsigned long i = 0; i < nv; i++)
        for (unsigned long j = 0; j < ne; j++) up_prod[i] += a[i * ne + j] * b[j];
    }
  }
  for (unsigned long iVar = 0; iVar < nv; iVar++) output[idx + iVar] = dia_prod[iVar] - up_prod[iVar];
  T block[NMAX * NMAX];
  const auto* src = values + diag[iPoint] * bs;
  for (unsigned long m = 0; m < nv * nv; ++m) block[m] = src[m];
  DeviceGaussElimination(nv, block, output + idx);
}

/*--- 4.8 perf: split the levels into launch segments. Level width = rows in the level. A level with width >= wide
 *    gets its own RangePolicy launch over the whole device (one thread per row); runs of narrower levels stay in
 *    one single-team launch with team barriers (launch latency would dominate them). wide == 0: one single-team
 *    segment for all levels (= the former kernel). Rows of a level are independent and every row runs the same
 *    statement sequence in both kinds of launch, so the result does not depend on the segmentation. ---*/
void SegmentLevels(const std::vector<unsigned long>& ptr, unsigned long nLev, unsigned long wide,
                   std::vector<unsigned long>& seg) {
  seg.clear();
  unsigned long l = 0;
  while (l < nLev) {
    const bool isWide = wide > 0 && ptr[l + 1] - ptr[l] >= wide;
    auto e = l + 1;
    if (!isWide) while (e < nLev && !(wide > 0 && ptr[e + 1] - ptr[e] >= wide)) ++e;
    seg.push_back(l); seg.push_back(e); seg.push_back(isWide ? 1 : 0);
    l = e;
  }
}

unsigned long LUSGSWideThreshold() {
  /*--- SU2_KOKKOS_LUSGS_APPLY=single: former single-team apply. Otherwise hybrid with
   *    SU2_KOKKOS_LUSGS_WIDE=<rows> (default 256, >= 1). ---*/
  const char* mode = std::getenv("SU2_KOKKOS_LUSGS_APPLY");
  if (mode && std::string(mode) == "single") return 0;
  const char* w = std::getenv("SU2_KOKKOS_LUSGS_WIDE");
  long v = w ? std::atol(w) : 256;
  return static_cast<unsigned long>(v < 1 ? 1 : v);
}

unsigned long CountWide(const std::vector<unsigned long>& seg) {
  unsigned long n = 0;
  for (size_t s = 0; s + 2 < seg.size(); s += 3) if (seg[s + 2]) n += seg[s + 1] - seg[s];
  return n;
}

/*--- Rows grouped by level (CSR), ascending row index inside a level. ---*/
void GroupByLevel(const std::vector<unsigned long>& lev, unsigned long nLev, std::vector<unsigned long>& ptr,
                  std::vector<unsigned long>& rows) {
  ptr.assign(nLev + 1, 0);
  for (auto l : lev) ptr[l + 1]++;
  for (unsigned long l = 0; l < nLev; ++l) ptr[l + 1] += ptr[l];
  rows.resize(lev.size());
  std::vector<unsigned long> pos(ptr.begin(), ptr.end() - 1);
  for (unsigned long i = 0; i < lev.size(); ++i) rows[pos[lev[i]]++] = i;
}

}  // namespace

template <class ScalarType>
void CSysMatrix<ScalarType>::EnsureKokkosLU_SGSStructure() const {
  if (d_lusgs_fwd_ptr != nullptr) return;
  if (d_dia_ptr == nullptr)
    d_dia_ptr = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(dia_ptr, nPointDomain * sizeof(unsigned long));

  /*--- Partition bounds of every row, exactly as the omp loop of ComputeLU_SGSPreconditioner sees them
   *    (redundant partitions with begin == end own no rows). ---*/
  std::vector<unsigned long> lb(nPointDomain, 0), ub(nPointDomain, nPointDomain);
  for (unsigned long t = 0; t < omp_num_parts; ++t) {
    const auto begin = omp_partitions[t], end = omp_partitions[t + 1];
    for (auto i = begin; i < end; ++i) { lb[i] = begin; ub[i] = end; }
  }

  /*--- Forward: row i needs the lower columns j in [lb, i). Backward: the upper domain columns j in (i, ub);
   *    halo columns are inputs (exchanged between the sweeps). ---*/
  std::vector<unsigned long> lf(nPointDomain, 0), lbk(nPointDomain, 0);
  unsigned long nf = 0, nb = 0;
  for (unsigned long i = 0; i < nPointDomain; ++i) {
    unsigned long l = 0;
    for (auto k = row_ptr[i]; k < dia_ptr[i]; ++k) {
      const auto j = col_ind[k];
      if (j >= lb[i]) l = std::max(l, lf[j] + 1);
    }
    lf[i] = l; nf = std::max(nf, l + 1);
  }
  for (unsigned long i = nPointDomain; i > 0;) {
    --i;
    unsigned long l = 0;
    for (auto k = dia_ptr[i] + 1; k < row_ptr[i + 1]; ++k) {
      const auto j = col_ind[k];
      if (j < ub[i]) l = std::max(l, lbk[j] + 1);
    }
    lbk[i] = l; nb = std::max(nb, l + 1);
  }
  if (nPointDomain == 0) nf = nb = 0;
  std::vector<unsigned long> fp, fr, bp, br;
  GroupByLevel(lf, nf, fp, fr);
  GroupByLevel(lbk, nb, bp, br);
  lusgs_n_fwd = nf;
  lusgs_n_bwd = nb;

  static const unsigned long wide = LUSGSWideThreshold();
  SegmentLevels(fp, nf, wide, lusgs_fwd_seg);
  SegmentLevels(bp, nb, wide, lusgs_bwd_seg);
  lusgs_fwd_ptr_h = fp;
  lusgs_bwd_ptr_h = bp;
  static bool reported = false;
  if (!reported && SU2_MPI::GetRank() == MASTER_NODE) {
    reported = true;
    if (wide == 0)
      std::cout << "[KOKKOS] LU_SGS device apply: single-team (fwd levels=" << nf << ", bwd levels=" << nb << ")"
                << std::endl;
    else
      std::cout << "[KOKKOS] LU_SGS device apply: hybrid (wide >= " << wide << " rows; fwd levels=" << nf
                << " wide=" << CountWide(lusgs_fwd_seg) << " segments=" << lusgs_fwd_seg.size() / 3
                << "; bwd levels=" << nb << " wide=" << CountWide(lusgs_bwd_seg)
                << " segments=" << lusgs_bwd_seg.size() / 3 << ")" << std::endl;
  }

  auto up = [](const std::vector<unsigned long>& v) {
    return DeviceCopyNonEmpty(v); /*--- R3: empty level arrays (e.g. no domain rows) ---*/
  };
  d_lusgs_fwd_ptr = up(fp);
  d_lusgs_fwd_rows = up(fr);
  d_lusgs_bwd_ptr = up(bp);
  d_lusgs_bwd_rows = up(br);
  d_lusgs_lb = up(lb);
  d_lusgs_ub = up(ub);
}

/*--- Transcription of ComputeLU_SGSPreconditioner: LowerProduct / VectorSubtraction / Gauss_Elimination per row
 *    (forward), halo exchange, DiagonalProduct / UpperProduct / VectorSubtraction / Gauss_Elimination per row
 *    (backward), halo exchange. Every row reads only rows of earlier levels (same values as the sequential sweep)
 *    and accumulates in the CPU order (gemv_impl: c[i] += a[i*m+j]*b[j], column order of the row). ---*/
template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosComputeLU_SGSPreconditioner(const CSysVector<ScalarType>& vec,
                                                               CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                               const CConfig* config) const {
  if (nVar != nEqn || nVar > MAXNVAR) SU2_MPI::Error("Kokkos LU_SGS needs square blocks <= MAXNVAR.", CURRENT_FUNCTION);
  Kokkos::Timer timer;
  EnsureKokkosLU_SGSStructure();

  const bool matrix_on_device = kokkos_spmv_mode.active && kokkos_spmv_mode.matrix_on_device;
  if (!matrix_on_device && !kokkos_values_on_device) HtDTransfer();

  using execution_space = Kokkos::DefaultExecutionSpace;
  using team_policy = Kokkos::TeamPolicy<execution_space>;
  using member_type = typename team_policy::member_type;
  execution_space exec;
  const int team_size = static_cast<int>(std::min<long>(64, static_cast<long>(exec.concurrency())));

  const auto values = d_matrix;
  const auto rows = d_row_ptr;
  const auto diag = d_dia_ptr;
  const auto cols = d_col_ind;
  const auto lbound = d_lusgs_lb;
  const auto ubound = d_lusgs_ub;
  const auto fptr = d_lusgs_fwd_ptr;
  const auto frows = d_lusgs_fwd_rows;
  const auto bptr = d_lusgs_bwd_ptr;
  const auto brows = d_lusgs_bwd_rows;
  const auto input = vec.GetDevicePointer();
  const auto output = prod.GetDevicePointer();
  const unsigned long nv = nVar, ne = nEqn, bs = nVar * nEqn, nPD = nPointDomain;

  using range_policy = Kokkos::RangePolicy<execution_space>;

  /*--- First part of the symmetric iteration: (D+L).x* = b. Segments run in order on one execution space
   *    instance (stream order = level order). ---*/
  for (size_t s = 0; s + 2 < lusgs_fwd_seg.size(); s += 3) {
    const unsigned long l0 = lusgs_fwd_seg[s], l1 = lusgs_fwd_seg[s + 1];
    if (lusgs_fwd_seg[s + 2]) {
      for (auto level = l0; level < l1; ++level) {
        Kokkos::parallel_for(
            "SU2::KokkosLUSGSForwardLevel", range_policy(exec, lusgs_fwd_ptr_h[level], lusgs_fwd_ptr_h[level + 1]),
            KOKKOS_LAMBDA(const unsigned long k) {
              DeviceLUSGSForwardRow<MAXNVAR>(frows[k], values, rows, diag, cols, lbound, input, output, nv, ne, bs);
            });
      }
    } else {
      Kokkos::parallel_for(
          "SU2::KokkosLUSGSForward", team_policy(exec, 1, team_size), KOKKOS_LAMBDA(const member_type& team) {
            for (unsigned long level = l0; level < l1; ++level) {
              Kokkos::parallel_for(Kokkos::TeamThreadRange(team, fptr[level], fptr[level + 1]),
                                   [&](const unsigned long k) {
                                     DeviceLUSGSForwardRow<MAXNVAR>(frows[k], values, rows, diag, cols, lbound, input, output,
                                                           nv, ne, bs);
                                   });
              team.team_barrier();
            }
          });
    }
  }
  exec.fence("SU2::Kokkos LU_SGS forward sweep complete");

  if (config->GetKokkosGPUAwareMPI()) KokkosGPUAwareHaloExchange(prod, geometry, false);
  else KokkosHostStagedHaloExchange(prod, geometry, false);

  /*--- Second part of the symmetric iteration: (D+U).x_(1) = D.x* ---*/
  for (size_t s = 0; s + 2 < lusgs_bwd_seg.size(); s += 3) {
    const unsigned long l0 = lusgs_bwd_seg[s], l1 = lusgs_bwd_seg[s + 1];
    if (lusgs_bwd_seg[s + 2]) {
      for (auto level = l0; level < l1; ++level) {
        Kokkos::parallel_for(
            "SU2::KokkosLUSGSBackwardLevel", range_policy(exec, lusgs_bwd_ptr_h[level], lusgs_bwd_ptr_h[level + 1]),
            KOKKOS_LAMBDA(const unsigned long k) {
              DeviceLUSGSBackwardRow<MAXNVAR>(brows[k], values, rows, diag, cols, ubound, output, nv, ne, bs, nPD);
            });
      }
    } else {
      Kokkos::parallel_for(
          "SU2::KokkosLUSGSBackward", team_policy(exec, 1, team_size), KOKKOS_LAMBDA(const member_type& team) {
            for (unsigned long level = l0; level < l1; ++level) {
              Kokkos::parallel_for(Kokkos::TeamThreadRange(team, bptr[level], bptr[level + 1]),
                                   [&](const unsigned long k) {
                                     DeviceLUSGSBackwardRow<MAXNVAR>(brows[k], values, rows, diag, cols, ubound, output, nv,
                                                            ne, bs, nPD);
                                   });
              team.team_barrier();
            }
          });
    }
  }
  exec.fence("SU2::Kokkos LU_SGS backward sweep complete");

  if (config->GetKokkosGPUAwareMPI()) KokkosGPUAwareHaloExchange(prod, geometry, false);
  else KokkosHostStagedHaloExchange(prod, geometry, false);

  kokkos_lusgs_applies++;

  if (PrecondVerifyEnabled()) {
    /*--- A/B: host apply on host copies of the device input and matrix values (debug only, full transfers). ---*/
    const auto n = prod.GetLocSize();
    std::vector<ScalarType> dev(n);
    Kokkos::deep_copy(HostView<ScalarType>(dev.data(), n), DeviceView<const ScalarType>(output, n));
    if (nnz > 0) {
      const auto count = nnz * nVar * nEqn;
      Kokkos::deep_copy(HostView<ScalarType>(matrix, count), DeviceView<const ScalarType>(d_matrix, count));
    }
    vec.DtHTransfer();
    CSysVector<ScalarType> hin(vec), hout(prod);
    ComputeLU_SGSPreconditioner(hin, hout, geometry, config);
    kokkos_lusgs_verify++;
    kokkos_lusgs_verify_nonbitwise += CountNonBitwise(&hout[0], dev.data(), n);
  }
  kokkos_lusgs_seconds += timer.seconds();
}

/*============================== 4.6-Linelet: device linelet apply ==============================*/
namespace {
/*--- gemv_impl<T, true, false, false> of CSysMatrix.inl (MatrixVectorProduct, non-MKL): c = a.b, square blocks. ---*/
template <class T>
KOKKOS_INLINE_FUNCTION void DeviceGemvLL(unsigned long n, const T* a, const T* b, T* c) {
  for (unsigned long i = 0; i < n; i++) {
    c[i] = 0.0;
    for (unsigned long j = 0; j < n; j++) c[i] += 1 * a[i * n + j] * b[j];
  }
}
}  // namespace

template <class ScalarType>
void CSysMatrix<ScalarType>::EnsureKokkosLineletStructure(CGeometry* geometry, const CConfig* config) const {
  if (ll_structure_ready) return;
  if (d_dia_ptr == nullptr)
    d_dia_ptr = GPUMemoryAllocation::gpu_alloc_cpy<const unsigned long>(dia_ptr, nPointDomain * sizeof(unsigned long));

  const auto& li = geometry->GetLineletInfo(config);
  std::vector<unsigned long> jac, ptr(1, 0), pts, lblk, ublk;
  for (unsigned long iPoint = 0; iPoint < nPointDomain; iPoint++)
    if (li.lineletIdx[iPoint] == CGeometry::CLineletInfo::NO_LINELET) jac.push_back(iPoint);
  for (const auto& line : li.linelets) {
    for (unsigned long iElem = 0; iElem < line.size(); iElem++) {
      pts.push_back(line[iElem]);
      unsigned long lo = 0, uo = 0;
      if (iElem > 0) {
        /*--- Same blocks as the host GetBlock(iPoint, im1Point) / GetBlock(im1Point, iPoint); d_matrix has the host
         *    layout, so the host offsets index it directly. ---*/
        const auto* l = GetBlock(line[iElem], line[iElem - 1]);
        const auto* u = GetBlock(line[iElem - 1], line[iElem]);
        if (l == nullptr || u == nullptr) SU2_MPI::Error("Kokkos linelet: missing off-diagonal block.", CURRENT_FUNCTION);
        lo = static_cast<unsigned long>(l - matrix);
        uo = static_cast<unsigned long>(u - matrix);
      }
      lblk.push_back(lo);
      ublk.push_back(uo);
    }
    ptr.push_back(pts.size());
  }
  ll_n_jac = jac.size();
  ll_n_linelets = li.linelets.size();
  ll_n_points = pts.size();

  auto up = [](const std::vector<unsigned long>& v) {
    return DeviceCopyNonEmpty(v); /*--- R3: empty level arrays (e.g. no domain rows) ---*/
  };
  if (jac.empty()) jac.push_back(0);
  if (pts.empty()) { pts.push_back(0); lblk.push_back(0); ublk.push_back(0); }
  d_ll_jac_pts = up(jac);
  d_ll_ptr = up(ptr);
  d_ll_pts = up(pts);
  d_ll_lblk = up(lblk);
  d_ll_ublk = up(ublk);
  const size_t np = std::max<size_t>(ll_n_points, 1);
  d_ll_invdiag = GPUMemoryAllocation::gpu_alloc<ScalarType>(np * nVar * nVar * sizeof(ScalarType));
  d_ll_vec = GPUMemoryAllocation::gpu_alloc<ScalarType>(np * nVar * sizeof(ScalarType));
  ll_structure_ready = true;

  static bool reported = false;
  if (!reported && SU2_MPI::GetRank() == MASTER_NODE) {
    reported = true;
    std::cout << "[KOKKOS] LINELET device apply: linelets=" << ll_n_linelets << " linelet points=" << ll_n_points
              << " jacobi points=" << ll_n_jac << " (rank 0)" << std::endl;
  }
}

/*--- Transcription of ComputeLineletPreconditioner: Jacobi product on the NO_LINELET domain points (invM -> d_invM),
 *    then per linelet the forward elimination (MatrixCopy / MatrixInverse / MatrixMatrixProduct x2 /
 *    MatrixSubtraction / MatrixVectorProduct / VectorSubtraction) and the backward substitution (Gauss_Elimination,
 *    MatrixVectorProduct / VectorSubtraction / MatrixVectorProduct), same statement order; the per-thread working
 *    vectors become one slot per linelet point; then the halo exchange (CSysMatrixComms on the host). ---*/
template <class ScalarType>
void CSysMatrix<ScalarType>::KokkosComputeLineletPreconditioner(const CSysVector<ScalarType>& vec,
                                                                CSysVector<ScalarType>& prod, CGeometry* geometry,
                                                                const CConfig* config) const {
  if (nVar != nEqn || nVar > MAXNVAR) SU2_MPI::Error("Kokkos LINELET needs square blocks <= MAXNVAR.", CURRENT_FUNCTION);
  if (d_invM == nullptr) SU2_MPI::Error("Kokkos LINELET: device Jacobi inverse not built.", CURRENT_FUNCTION);
  Kokkos::Timer timer;
  EnsureKokkosLineletStructure(geometry, config);

  const bool matrix_on_device = kokkos_spmv_mode.active && kokkos_spmv_mode.matrix_on_device;
  if (!matrix_on_device && !kokkos_values_on_device) HtDTransfer();

  using execution_space = Kokkos::DefaultExecutionSpace;
  using range_policy = Kokkos::RangePolicy<execution_space, Kokkos::IndexType<unsigned long>>;
  execution_space exec;

  const auto values = d_matrix;
  const auto diag = d_dia_ptr;
  const auto inv = d_invM;
  const auto jpts = d_ll_jac_pts;
  const auto lptr = d_ll_ptr;
  const auto lpts = d_ll_pts;
  const auto lblk = d_ll_lblk;
  const auto ublk = d_ll_ublk;
  const auto invdiag = d_ll_invdiag;
  const auto work = d_ll_vec;
  const auto input = vec.GetDevicePointer();
  const auto output = prod.GetDevicePointer();
  const unsigned long nv = nVar, bs = nVar * nVar;

  /*--- Jacobi preconditioning where there are no linelets. ---*/
  if (ll_n_jac > 0)
    Kokkos::parallel_for(
        "SU2::KokkosLineletJacobi", range_policy(exec, 0ul, ll_n_jac), KOKKOS_LAMBDA(const unsigned long k) {
          const auto iPoint = jpts[k];
          DeviceGemvLL(nv, inv + iPoint * bs, input + iPoint * nv, output + iPoint * nv);
        });

  /*--- Solve the tridiagonal systems for the linelets (one thread per linelet). ---*/
  if (ll_n_linelets > 0)
    Kokkos::parallel_for(
        "SU2::KokkosLineletSolve", range_policy(exec, 0ul, ll_n_linelets), KOKKOS_LAMBDA(const unsigned long iLinelet) {
          const auto p0 = lptr[iLinelet];
          const auto nElem = lptr[iLinelet + 1] - p0;
          if (nElem == 0) return;
          ScalarType* lineletVector = work + p0 * nv;
          ScalarType* lineletInvDiag = invdiag + p0 * bs;

          /*--- Initialize the solution vector with the rhs ---*/
          for (unsigned long iElem = 0; iElem < nElem; iElem++) {
            const auto iPoint = lpts[p0 + iElem];
            for (unsigned long iVar = 0; iVar < nv; iVar++) lineletVector[iElem * nv + iVar] = input[iPoint * nv + iVar];
          }

          /*--- Small temporaries. ---*/
          ScalarType aux_block[MAXNVAR * MAXNVAR], aux_vector[MAXNVAR];

          /*--- Copy diagonal block for first point in this linelet. ---*/
          {
            const auto* src = values + diag[lpts[p0]] * bs;
            for (unsigned long k = 0; k < bs; ++k) lineletInvDiag[k] = src[k];
          }

          for (unsigned long iElem = 1; iElem < nElem; iElem++) {
            const auto iPoint = lpts[p0 + iElem];
            const auto* d = values + diag[iPoint] * bs;
            const auto* l = values + lblk[p0 + iElem];
            const auto* u = values + ublk[p0 + iElem];

            auto* inv_dm1 = lineletInvDiag + (iElem - 1) * bs;
            auto* d_prime = lineletInvDiag + iElem * bs;
            auto* b_prime = lineletVector + iElem * nv;

            /*--- Invert previous modified diagonal ---*/
            for (unsigned long k = 0; k < bs; ++k) aux_block[k] = inv_dm1[k];
            DeviceMatrixInverse(nv, aux_block, inv_dm1);

            /*--- Left-multiply by lower block to obtain the weight ---*/
            DeviceGemm(nv, l, inv_dm1, aux_block);

            /*--- Multiply weight by upper block to modify current diagonal ---*/
            DeviceGemm(nv, aux_block, u, d_prime);
            for (unsigned long k = 0; k < bs; ++k) d_prime[k] = d[k] - d_prime[k];

            /*--- Update the rhs ---*/
            DeviceGemvLL(nv, aux_block, lineletVector + (iElem - 1) * nv, aux_vector);
            for (unsigned long iVar = 0; iVar < nv; iVar++) b_prime[iVar] = b_prime[iVar] - aux_vector[iVar];
          }

          /*--- x_n = d_n^{-1} * b_n ---*/
          DeviceGaussElimination(nv, lineletInvDiag + (nElem - 1) * bs, lineletVector + (nElem - 1) * nv);

          /*--- x_i = d_i^{-1}*(b_i - u_i*x_{i+1}) ---*/
          for (unsigned long iElem = nElem - 1; iElem > 0; --iElem) {
            const auto* inv_dm1 = lineletInvDiag + (iElem - 1) * bs;
            const auto* u = values + ublk[p0 + iElem];
            DeviceGemvLL(nv, u, lineletVector + iElem * nv, aux_vector);
            for (unsigned long iVar = 0; iVar < nv; iVar++)
              aux_vector[iVar] = lineletVector[(iElem - 1) * nv + iVar] - aux_vector[iVar];
            DeviceGemvLL(nv, inv_dm1, aux_vector, lineletVector + (iElem - 1) * nv);
          }

          /*--- Copy results to product vector ---*/
          for (unsigned long iElem = 0; iElem < nElem; iElem++) {
            const auto iPoint = lpts[p0 + iElem];
            for (unsigned long iVar = 0; iVar < nv; iVar++) output[iPoint * nv + iVar] = lineletVector[iElem * nv + iVar];
          }
        });
  exec.fence("SU2::Kokkos LINELET apply complete");

  /*--- MPI Parallelization ---*/
  if (config->GetKokkosGPUAwareMPI()) KokkosGPUAwareHaloExchange(prod, geometry, false);
  else KokkosHostStagedHaloExchange(prod, geometry, false);

  kokkos_linelet_applies++;

  if (PrecondVerifyEnabled()) {
    /*--- A/B: host apply on host copies of the device input and matrix values (debug only, full transfers). The host
     *    invM is valid: under SU2_KOKKOS_PRECOND_VERIFY the device Jacobi build also rebuilds it on the host. ---*/
    const auto n = prod.GetLocSize();
    std::vector<ScalarType> dev(n);
    Kokkos::deep_copy(HostView<ScalarType>(dev.data(), n), DeviceView<const ScalarType>(output, n));
    if (nnz > 0) {
      const auto count = nnz * nVar * nEqn;
      Kokkos::deep_copy(HostView<ScalarType>(matrix, count), DeviceView<const ScalarType>(d_matrix, count));
    }
    vec.DtHTransfer();
    CSysVector<ScalarType> hin(vec), hout(prod);
    ComputeLineletPreconditioner(hin, hout, geometry, config);
    kokkos_linelet_verify++;
    kokkos_linelet_verify_nonbitwise += CountNonBitwise(&hout[0], dev.data(), n);
  }
  kokkos_linelet_seconds += timer.seconds();
}

template class CSysMatrix<su2mixedfloat>;
