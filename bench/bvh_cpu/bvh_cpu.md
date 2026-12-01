# CPU BVH benchmark results

- **Date:** 2026-12-01T06:54:34-05:00
- **CPU:** AMD Ryzen 7 9700X 8-Core Processor
- **System:** Linux-7.0.0-44-generic-x86_64-with-glibc2.43
- **Mojo:** `Mojo 1.3.0.dev2026120105 (20bd6b04)`
- **Embree:** `Embree 4.4.0`; compiler: `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0`
- **TinyBVH:** `TinyBVH 1.9.1`; compiler: `Ubuntu clang version 21.1.8 (6ubuntu1)`
- **C++ flags:** Embree harness `-O3 -DNDEBUG -march=native`; TinyBVH harness additionally `-ffast-math -mavx2 -mfma`
- **Build thread modes:** `1` and `all`
- **All-thread affinity:** `0-15` (16 logical CPUs)
- **Traversal:** one calling thread; timings use the `threads=1` run
- **Raw data:** CSV/TXT retain both build-thread runs
- **Build timing:** median of three builds after one untimed warm-up per configuration
- **Correctness gate:** triangle/instance/ray counts must match; hit counts must agree within 50 ppm (minimum two boundary rays)
- **Interpretation:** negative `Bajo vs competitor` means Bajo is slower; positive means faster

## Workload comparisons

Each workload has one table. Best rows select the fastest traversal per implementation; Scalar rows restrict all implementations to one ray at a time. The vs Bajo percentage compares rows with the same selection. Differences within 2% are treated as parity.

### Regular-grid closest-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | bajo | hploc | bvh16 | packet16 | 16 | 2.046 | 1.068 | 5.792 | 45.261 | 0.000 |
| Best | tinybvh | sah | bvh4 | scalar1 | 1 | 4.555 | 2.382 | 8.317 | 31.517 | -30.366 |
| Best | embree | medium | native | inc-packet8 | 8 | 12.017 | 1.972 | 10.413 | 25.175 | -44.378 |
| Scalar | tinybvh | sah | bvh4 | scalar1 | 1 | 4.555 | 2.382 | 8.317 | 31.517 | 21.993 |
| Scalar | bajo | lbvh | bvh16 | scalar1 | 1 | 1.308 | 0.582 | 10.147 | 25.835 | 0.000 |
| Scalar | embree | medium | native | scalar1 | 1 | 12.017 | 1.972 | 16.779 | 15.623 | -39.528 |

### Regular-grid any-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | bajo | hploc | bvh16 | coh-packet16 | 16 | 2.046 | 1.068 | 5.059 | 51.819 | 0.000 |
| Best | tinybvh | high | bvh8 | scalar1 | 1 | 5.763 | 2.965 | 5.538 | 47.335 | -8.653 |
| Best | embree | high | native | inc-packet16 | 16 | 13.410 | 2.874 | 5.980 | 43.833 | -15.411 |
| Scalar | bajo | hploc | bvh16 | scalar1 | 1 | 2.046 | 1.068 | 5.252 | 49.917 | 0.000 |
| Scalar | tinybvh | high | bvh8 | scalar1 | 1 | 5.763 | 2.965 | 5.538 | 47.335 | -5.173 |
| Scalar | embree | high | native | scalar1 | 1 | 13.410 | 2.874 | 13.057 | 20.078 | -59.777 |

### Dragon camera closest-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | bajo | hploc | bvh16 | adaptive-16-8-4-scalar | 16 | 18.415 | 7.220 | 8.464 | 69.686 | 0.000 |
| Best | embree | medium | native | coh-packet8 | 8 | 50.249 | 6.153 | 8.918 | 66.137 | -5.093 |
| Best | tinybvh | sah | bvh8 | scalar1 | 1 | 34.314 | 20.763 | 15.701 | 37.565 | -46.094 |
| Scalar | bajo | sah | bvh16 | scalar1 | 1 | 42.633 | 9.777 | 13.542 | 43.555 | 0.000 |
| Scalar | tinybvh | sah | bvh8 | scalar1 | 1 | 34.314 | 20.763 | 15.701 | 37.565 | -13.753 |
| Scalar | embree | medium | native | scalar1 | 1 | 50.249 | 6.153 | 19.114 | 30.858 | -29.152 |

### Dragon camera any-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | bajo | sah | bvh16 | coh-packet16 | 16 | 42.633 | 9.777 | 6.626 | 89.015 | 0.000 |
| Best | embree | medium | native | inc-packet16 | 16 | 50.287 | 6.646 | 6.664 | 88.503 | -0.575 |
| Best | tinybvh | high | bvh8 | scalar1 | 1 | 44.870 | 23.992 | 10.872 | 54.250 | -39.055 |
| Scalar | bajo | sah | bvh16 | scalar1 | 1 | 42.633 | 9.777 | 8.451 | 69.793 | 0.000 |
| Scalar | tinybvh | high | bvh8 | scalar1 | 1 | 44.870 | 23.992 | 10.872 | 54.250 | -22.270 |
| Scalar | embree | high | native | scalar1 | 1 | 264.398 | 28.030 | 16.499 | 35.748 | -48.780 |

### Dragon shuffled closest-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | embree | high | native | inc-packet8 | 8 | 265.066 | 31.424 | 14.672 | 40.201 | 12.015 |
| Best | tinybvh | high | bvh8 | scalar1 | 1 | 44.609 | 23.001 | 16.391 | 35.984 | 0.265 |
| Best | bajo | sah | bvh16 | scalar1 | 1 | 42.633 | 9.777 | 16.435 | 35.889 | 0.000 |
| Scalar | tinybvh | high | bvh8 | scalar1 | 1 | 44.609 | 23.001 | 16.391 | 35.984 | 0.265 |
| Scalar | bajo | sah | bvh16 | scalar1 | 1 | 42.633 | 9.777 | 16.435 | 35.889 | 0.000 |
| Scalar | embree | high | native | scalar1 | 1 | 265.066 | 31.424 | 19.959 | 29.551 | -17.660 |

Traversal gap: Bajo is 10.726% slower than embree.

### Dragon shuffled any-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | embree | high | native | inc-packet16 | 16 | 267.241 | 29.479 | 10.134 | 58.200 | 3.362 |
| Best | bajo | sah | bvh16 | scalar1 | 1 | 42.633 | 9.777 | 10.475 | 56.307 | 0.000 |
| Best | tinybvh | sah | bvh8 | scalar1 | 1 | 35.358 | 23.323 | 14.298 | 41.252 | -26.737 |
| Scalar | bajo | sah | bvh16 | scalar1 | 1 | 42.633 | 9.777 | 10.475 | 56.307 | 0.000 |
| Scalar | tinybvh | sah | bvh8 | scalar1 | 1 | 35.358 | 23.323 | 14.298 | 41.252 | -26.737 |
| Scalar | embree | high | native | scalar1 | 1 | 267.241 | 29.479 | 17.393 | 33.912 | -39.773 |

Traversal gap: Bajo is 3.253% slower than embree.

### Instanced Dragon closest-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | embree | medium | native | inc-packet8 | 8 | 49.621 | 6.672 | 1.899 | 77.636 | 3.352 |
| Best | bajo | sah | bvh4 | packet16 | 16 | 44.222 | 9.204 | 1.963 | 75.118 | 0.000 |
| Best | tinybvh | sah | bvh8 | scalar1 | 1 | 34.826 | 21.999 | 3.206 | 45.995 | -38.770 |
| Scalar | bajo | sah | bvh4 | scalar1 | 1 | 44.222 | 9.204 | 3.137 | 47.010 | 0.000 |
| Scalar | tinybvh | sah | bvh8 | scalar1 | 1 | 34.826 | 21.999 | 3.206 | 45.995 | -2.159 |
| Scalar | embree | medium | native | scalar1 | 1 | 49.621 | 6.672 | 4.139 | 35.629 | -24.210 |

Traversal gap: Bajo is 3.243% slower than embree.

### Instanced Dragon any-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | bajo | sah | bvh4 | packet16 | 16 | 44.222 | 9.204 | 1.219 | 120.979 | 0.000 |
| Best | embree | high | native | inc-packet16 | 16 | 264.843 | 28.703 | 1.460 | 101.003 | -16.512 |
| Best | tinybvh | high | bvh8 | scalar1 | 1 | 45.672 | 24.406 | 2.807 | 52.524 | -56.584 |
| Scalar | bajo | sah | bvh4 | scalar1 | 1 | 44.222 | 9.204 | 2.102 | 70.138 | 0.000 |
| Scalar | tinybvh | high | bvh8 | scalar1 | 1 | 45.672 | 24.406 | 2.807 | 52.524 | -25.113 |
| Scalar | embree | high | native | scalar1 | 1 | 264.843 | 28.703 | 3.737 | 39.458 | -43.742 |

### Instanced triangle closest-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | bajo | lbvh | bvh4 | packet16 | 16 | 0.008 | 0.008 | 0.657 | 224.363 | 0.000 |
| Best | embree | high | native | coh-packet8 | 8 | 0.037 | 0.057 | 0.823 | 179.195 | -20.132 |
| Scalar | bajo | lbvh | bvh4 | scalar1 | 1 | 0.008 | 0.008 | 2.929 | 50.350 | 0.000 |
| Scalar | embree | high | native | scalar1 | 1 | 0.037 | 0.057 | 3.850 | 38.300 | -23.932 |

### Instanced triangle any-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | bajo | lbvh | bvh4 | packet16 | 16 | 0.008 | 0.008 | 0.377 | 390.797 | 0.000 |
| Best | embree | high | native | inc-packet16 | 16 | 0.038 | 0.060 | 0.570 | 258.618 | -33.823 |
| Scalar | bajo | lbvh | bvh4 | scalar1 | 1 | 0.008 | 0.008 | 1.899 | 77.639 | 0.000 |
| Scalar | embree | medium | native | scalar1 | 1 | 0.037 | 0.054 | 3.376 | 43.675 | -43.746 |

### Flattened triangle grid closest-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | embree | medium | native | coh-packet8 | 8 | 0.011 | 0.014 | 0.699 | 210.917 | 7.234 |
| Best | bajo | sah | bvh16 | packet16 | 16 | 0.005 | 0.005 | 0.750 | 196.689 | 0.000 |
| Scalar | bajo | sah | bvh16 | scalar1 | 1 | 0.005 | 0.005 | 2.276 | 64.775 | 0.000 |
| Scalar | embree | medium | native | scalar1 | 1 | 0.011 | 0.014 | 3.345 | 44.089 | -31.935 |

Traversal gap: Bajo is 6.746% slower than embree.

### Flattened triangle grid any-hit

| Selection | Implementation | Build | Layout | Traversal | Ray width | Build ms (1) | Build ms (all) | Trace ms | MRay/s | vs Bajo (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Best | embree | high | native | coh-packet16 | 16 | 0.017 | 0.031 | 0.495 | 297.747 | 11.993 |
| Best | bajo | sah | bvh16 | packet16 | 16 | 0.005 | 0.005 | 0.555 | 265.863 | 0.000 |
| Scalar | bajo | sah | bvh16 | scalar1 | 1 | 0.005 | 0.005 | 1.289 | 114.368 | 0.000 |
| Scalar | embree | high | native | scalar1 | 1 | 0.017 | 0.031 | 2.968 | 49.680 | -56.561 |

Traversal gap: Bajo is 10.708% slower than embree.

## Fastest build per geometry and implementation

### dragon

| Implementation | Build | Layout | Build ms (1) | Build ms (all) |
| --- | --- | --- | --- | --- |
| tinybvh | sah | bvh2 | 18.420 | 2.935 |
| bajo | lbvh | bvh16 | 9.162 | 4.081 |
| embree | medium | native | 50.249 | 6.153 |

Build gap (threads=all): tinybvh is using 28.081% less build time than Bajo.

### dragon-instances

| Implementation | Build | Layout | Build ms (1) | Build ms (all) |
| --- | --- | --- | --- | --- |
| tinybvh | sah | bvh2 | 19.193 | 3.025 |
| bajo | lbvh | bvh4 | 9.798 | 3.824 |
| embree | medium | native | 49.621 | 6.672 |

Build gap (threads=all): tinybvh is using 20.895% less build time than Bajo.

### grid

| Implementation | Build | Layout | Build ms (1) | Build ms (all) |
| --- | --- | --- | --- | --- |
| bajo | lbvh | bvh16 | 1.308 | 0.582 |
| tinybvh | sah | bvh2 | 3.334 | 0.995 |
| embree | medium | native | 11.073 | 1.414 |

### triangle-grid

| Implementation | Build | Layout | Build ms (1) | Build ms (all) |
| --- | --- | --- | --- | --- |
| bajo | sah | bvh16 | 0.005 | 0.005 |
| embree | medium | native | 0.011 | 0.014 |

### triangle-instances

| Implementation | Build | Layout | Build ms (1) | Build ms (all) |
| --- | --- | --- | --- | --- |
| bajo | lbvh | bvh4 | 0.008 | 0.008 |
| embree | medium | native | 0.037 | 0.054 |

Full configuration matrix and checksums: [CSV](latest.csv), [raw output](latest.txt). Core traversal uses best-of-three; Bajo/Embree instance diagnostics use median-of-three repetitions.