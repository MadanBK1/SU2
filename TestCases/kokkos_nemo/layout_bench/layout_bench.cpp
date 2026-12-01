/*!
 * \file layout_bench.cpp
 * \brief R3 (2026-12-01) GPU state-layout investigation for the NEMO port, before any solver-wide refactor.
 *        Measures the two access patterns of the dominant kernels at NEMO sizes, with the state stored
 *        point-major (LayoutRight = current SU2 layout, AoS) or variable-major (LayoutLeft, SoA):
 *          P  pointwise (Cons2Prim-like): read U(i, 0..nVar), write V(i, 0..nPrimVar)      consecutive i per thread
 *          E  edge gather/scatter (flux-like): read V(i,:), V(j,:), grad(i,:,:), grad(j,:,:),
 *             atomic add into R(i,:), R(j,:)                                               mesh-ordered i, j
 *          L  edge loop over a randomly permuted point numbering (no RCM): worst case for both
 *        Prints effective bandwidth (bytes touched / time). Decision rule: refactor a kernel's layout only if SoA wins
 *        clearly (> ~1.3x) for its pattern on the target GPU.
 *  Usage: layout_bench [nPoint (default 2e6)] [nSpecies (default 5)] [nDim (default 3)] [repeats (default 20)]
 */
#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>

using exec = Kokkos::DefaultExecutionSpace;

template <class Layout>
struct Bench {
  using V2 = Kokkos::View<double**, Layout>;
  using V3 = Kokkos::View<double***, Layout>;
  long np, ne;
  int nVar, nPrim, nDim;
  V2 U, V, R;
  V3 G;
  Kokkos::View<long* [2]> edges;

  Bench(long np_, int ns, int nd, const std::vector<long>& hedges) : np(np_), nDim(nd) {
    nVar = ns + nd + 2;
    nPrim = ns + nd + 10;
    ne = static_cast<long>(hedges.size() / 2);
    U = V2("U", np, nVar);
    V = V2("V", np, nPrim);
    R = V2("R", np, nVar);
    G = V3("G", np, nPrim, nd);
    edges = Kokkos::View<long* [2]>("edges", ne);
    auto h = Kokkos::create_mirror_view(edges);
    for (long e = 0; e < ne; ++e) { h(e, 0) = hedges[2 * e]; h(e, 1) = hedges[2 * e + 1]; }
    Kokkos::deep_copy(edges, h);
    Kokkos::deep_copy(U, 1.0);
    Kokkos::deep_copy(V, 1.0);
    Kokkos::deep_copy(G, 0.5);
  }

  double pointwise(int reps) {
    auto U_ = U; auto V_ = V; const int nv = nVar, npr = nPrim;
    Kokkos::Timer t;
    for (int r = 0; r < reps; ++r)
      Kokkos::parallel_for("P", Kokkos::RangePolicy<exec>(0, np), KOKKOS_LAMBDA(const long i) {
        double rho = 0;
        for (int k = 0; k < nv; ++k) rho += U_(i, k);
        for (int k = 0; k < npr; ++k) V_(i, k) = U_(i, k % nv) / (rho + k);
      });
    Kokkos::fence();
    return double(reps) * np * (nVar + nPrim) * 8.0 / t.seconds() / 1e9;
  }

  double edge(int reps) {
    auto V_ = V; auto G_ = G; auto R_ = R; auto E = edges; const int nv = nVar, npr = nPrim, nd = nDim;
    Kokkos::deep_copy(R, 0.0);
    Kokkos::Timer t;
    for (int r = 0; r < reps; ++r)
      Kokkos::parallel_for("E", Kokkos::RangePolicy<exec>(0, ne), KOKKOS_LAMBDA(const long e) {
        const long i = E(e, 0), j = E(e, 1);
        double f = 0;
        for (int k = 0; k < npr; ++k) {
          double gi = 0, gj = 0;
          for (int d = 0; d < nd; ++d) { gi += G_(i, k, d); gj += G_(j, k, d); }
          f += V_(i, k) - V_(j, k) + 0.5 * (gi - gj);
        }
        for (int k = 0; k < nv; ++k) {
          Kokkos::atomic_add(&R_(i, k), f);
          Kokkos::atomic_add(&R_(j, k), -f);
        }
      });
    Kokkos::fence();
    return double(reps) * ne * (2.0 * nPrim * (1 + nDim) + 4.0 * nVar) * 8.0 / t.seconds() / 1e9;
  }
};

/*! \brief Structured-like 3D edge list (i, i+1), (i, i+nx), (i, i+nx*ny) on a cube; optionally permuted numbering. */
std::vector<long> MakeEdges(long np, bool permute) {
  const long n = std::max(2L, static_cast<long>(std::cbrt(double(np))));
  const long nx = n, ny = n, nz = std::max(2L, np / (nx * ny));
  std::vector<long> perm(nx * ny * nz);
  std::iota(perm.begin(), perm.end(), 0L);
  if (permute) std::shuffle(perm.begin(), perm.end(), std::mt19937_64(42));
  std::vector<long> e;
  e.reserve(6 * perm.size());
  auto id = [&](long x, long y, long z) { return perm[(z * ny + y) * nx + x]; };
  for (long z = 0; z < nz; ++z)
    for (long y = 0; y < ny; ++y)
      for (long x = 0; x < nx; ++x) {
        if (x + 1 < nx) { e.push_back(id(x, y, z)); e.push_back(id(x + 1, y, z)); }
        if (y + 1 < ny) { e.push_back(id(x, y, z)); e.push_back(id(x, y + 1, z)); }
        if (z + 1 < nz) { e.push_back(id(x, y, z)); e.push_back(id(x, y, z + 1)); }
      }
  return e;
}

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    const long np0 = argc > 1 ? std::atol(argv[1]) : 2000000;
    const int ns = argc > 2 ? std::atoi(argv[2]) : 5;
    const int nd = argc > 3 ? std::atoi(argv[3]) : 3;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 20;
    const auto eOrd = MakeEdges(np0, false), eRnd = MakeEdges(np0, true);
    long np = 0;
    for (long v : eOrd) np = std::max(np, v + 1);
    std::printf("exec=%s nPoint=%ld nEdge=%zu nSpecies=%d nDim=%d reps=%d\n", exec::name(), np, eOrd.size() / 2, ns, nd, reps);
    std::printf("%-26s %12s %12s %8s\n", "pattern (effective GB/s)", "AoS(Right)", "SoA(Left)", "SoA/AoS");
    auto row = [&](const char* name, double a, double b) { std::printf("%-26s %12.1f %12.1f %8.2f\n", name, a, b, b / a); };
    {
      Bench<Kokkos::LayoutRight> a(np, ns, nd, eOrd);
      Bench<Kokkos::LayoutLeft> b(np, ns, nd, eOrd);
      a.pointwise(2); b.pointwise(2);  // warm-up
      row("P pointwise", a.pointwise(reps), b.pointwise(reps));
      a.edge(2); b.edge(2);
      row("E edges, mesh order", a.edge(reps), b.edge(reps));
    }
    {
      Bench<Kokkos::LayoutRight> a(np, ns, nd, eRnd);
      Bench<Kokkos::LayoutLeft> b(np, ns, nd, eRnd);
      a.edge(2); b.edge(2);
      row("L edges, random numbering", a.edge(reps), b.edge(reps));
    }
  }
  Kokkos::finalize();
  return 0;
}
