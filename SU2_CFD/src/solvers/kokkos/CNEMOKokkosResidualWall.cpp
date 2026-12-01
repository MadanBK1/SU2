/*!
 * \file CNEMOKokkosResidualWall.cpp
 * \brief Device NEMO wall / symmetry BC kernels (isothermal, heat flux, Smoluchowski-Maxwell, symmetry).
 *        Split out of CNEMOKokkosResidual.cpp to cut nvcc compile time; code verbatim (see that file for the
 *        exactness notes).
 *
 * \version 8.5.0 "Harrier"
 *
 * SU2 is free software; you can redistribute it and/or modify it under the terms of the
 * GNU Lesser General Public License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */


#ifdef HAVE_KOKKOS

#include "CNEMOKokkosResidualKernels.hpp"
#include "CNEMOKokkosResidualKernels.inl"

namespace nemo_kokkos_res {
#define SU2_NEMO_INST_KernelIsothermal_2(NSC_) template void KernelIsothermal<2, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelIsothermal_2)
#undef SU2_NEMO_INST_KernelIsothermal_2
#define SU2_NEMO_INST_KernelIsothermal_3(NSC_) template void KernelIsothermal<3, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelIsothermal_3)
#undef SU2_NEMO_INST_KernelIsothermal_3
#define SU2_NEMO_INST_KernelHeatFlux_2(NSC_) template void KernelHeatFlux<2, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelHeatFlux_2)
#undef SU2_NEMO_INST_KernelHeatFlux_2
#define SU2_NEMO_INST_KernelHeatFlux_3(NSC_) template void KernelHeatFlux<3, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelHeatFlux_3)
#undef SU2_NEMO_INST_KernelHeatFlux_3
#define SU2_NEMO_INST_KernelSmoluchowski_2(NSC_) template void KernelSmoluchowski<2, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelSmoluchowski_2)
#undef SU2_NEMO_INST_KernelSmoluchowski_2
#define SU2_NEMO_INST_KernelSmoluchowski_3(NSC_) template void KernelSmoluchowski<3, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelSmoluchowski_3)
#undef SU2_NEMO_INST_KernelSmoluchowski_3
#define SU2_NEMO_INST_KernelSymmetry_2(NSC_) template void KernelSymmetry<2, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelSymmetry_2)
#undef SU2_NEMO_INST_KernelSymmetry_2
#define SU2_NEMO_INST_KernelSymmetry_3(NSC_) template void KernelSymmetry<3, NSC_>(const ResArgs&, unsigned long, unsigned long);
SU2_NEMO_KOKKOS_FOR_EACH_CAPACITY(SU2_NEMO_INST_KernelSymmetry_3)
#undef SU2_NEMO_INST_KernelSymmetry_3
}  // namespace nemo_kokkos_res

#endif  // HAVE_KOKKOS
