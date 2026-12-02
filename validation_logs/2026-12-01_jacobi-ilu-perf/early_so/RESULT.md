| run | gate | nodes | iters | solve s | rms Rho0 | HF | dHF vs 0.5M | maxHF | CD | dCD vs 0.5M | stand-off mm | Mach L1 vs 0.5M | T L1 vs 0.5M | Mach L1 vs prev | dHF prev | dCD prev | d stand-off prev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5M reference | ACCEPT | 501501 | 3771 | 1511 | -8.00 | 1298.5 | +0.0% | 26504 | 0.12494 | +0.00% | 35.485 | 5.35e-17 | 4.87e-17 | - | - | - | - |
| base 1st order | ACCEPT | 100651 | 2006 | 608 | -8.00 | 1060.3 | -18.3% | 18785 | 0.12634 | +1.12% | 36.321 | 3.82e-03 | 4.11e-03 | - | - | - | - |
| base 2nd order | REJECT: log contains 'Error Exit' | 100651 | 5099 | 436 | 13.31 | 202515.2 | +15496.4% | 206492751 | 0.23908 | +91.35% | 0.225 | 6.27e-01 | 3.23e+01 | 6.24e-01 | +1.90e+02 | +8.92e-01 | -9.94e-01 |
| adapted (early) 2nd order | REJECT: log contains 'Error Exit' | 100939 | 4260 | 421 | 12.96 | 34214.9 | +2535.0% | 2428597 | 0.33302 | +166.54% | nan | 6.57e-01 | 8.59e+00 | 1.24e-01 | -8.31e-01 | +3.93e-01 | - |
