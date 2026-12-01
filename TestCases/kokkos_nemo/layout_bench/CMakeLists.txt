# R3 layout microbenchmark. Uses the in-tree Kokkos (subprojects/Kokkos).
#   cmake -S TestCases/kokkos_nemo/layout_bench -B build-layout-bench -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_VOLTA70=ON \
#         -DCMAKE_CXX_COMPILER=$PWD/subprojects/Kokkos/bin/nvcc_wrapper
#   cmake --build build-layout-bench -j20 && ./build-layout-bench/layout_bench 2000000 5 3 20
cmake_minimum_required(VERSION 3.16)
project(layout_bench CXX)
set(CMAKE_CXX_STANDARD 20)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../../subprojects/Kokkos ${CMAKE_BINARY_DIR}/kokkos)
add_executable(layout_bench layout_bench.cpp)
target_link_libraries(layout_bench Kokkos::kokkos)
