| mesh | hw | iterations | process wall s | solver s (sum per-iter) | median s/iter | rms Rho0 | to -8 |
|---|---|---|---|---|---|---|---|
| c0 | gpu | 2006 | 158 | 157 | 0.0746 | -8.002323785 | yes |
| c0 | cpu | 1636 | 700 | 700 | 0.3844 | -8.000182805 | yes |
| c1 | gpu | 4077 | 398 | 395 | 0.0887 | -8.000866034 | yes |
| c1 | cpu | 2897 | 1859 | 1858 | 0.6490 | -8.000418395 | yes |

| mesh | time-to-solution speed-up (CPU wall / GPU wall) | per-iteration speed-up (median) | iterations GPU / CPU |
|---|---|---|---|
| c0 | 4.4x | 5.2x | 2006 / 1636 |
| c1 | 4.7x | 7.3x | 4077 / 2897 |
