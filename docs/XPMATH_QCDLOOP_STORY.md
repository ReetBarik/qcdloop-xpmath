# `xpmath` arithmetic in QCDLoop: precision and GPU performance

*All numbers below are measured on the current pin: accuracy at 100,000 points × 21 box integrals, and GPU kernel times at batch 12,800,000 on NVIDIA B300 and B200.*

## What QCDLoop is, and why extra precision matters here

**QCDLoop** evaluates one-loop scalar Feynman integrals. This study uses the Kokkos port and the 21 box integrals `B1`–`B16` and `BIN0`–`BIN4`. Each integral is a different kinematic configuration. The published result is a Laurent expansion in the dimensional regulator: three complex coefficients per point. Those coefficients are consumed by other event generators downstream, so a few lost digits in the box evaluation become someone else’s input error.

Native double carries about 16 decimal digits. On some of these configurations that is not enough. The accuracy audit below finds double results with only about **8 correct digits** on the real part of the leading coefficient — roughly half of double’s nominal precision. That is why a higher-precision evaluation is wanted. The historical high-precision path was fp128: host `quadmath` on serial CPU, and CUDA device fp128 on NVIDIA GPUs. Neither path is portable, unlike the one provided by xpmath, which is made available on all architectures supported by Kokkos.

**[xpmath-kokkos](https://github.com/ReetBarik/xpmath-kokkos)** supplies extra steps on the precision ladder, as Kokkos-callable types:

| Backend | Arithmetic | Median correct digits, coeff1 real |
|---|---|---:|
| double | native FP64 | 15.3 |
| `ff` / `ff_fast` | 2×FP32 | 13.8 |
| `tf` / `tf_fast` | 3×FP32 | 21.6 |
| `qf` / `qf_fast` | 4×FP32 | 28.6 |
| `dd` / `dd_fast` | 2×FP64 | 30.9 |

`ff` is the low rung of that ladder. `tf`, `qf`, and `dd` are the backends that actually buy more digits than double.

---

## The port

The box algorithm did not change. `ql::BO` was already a template on the output, mass, and scale types. The double driver calls `ql::BO<Kokkos::complex<double>, double, double>`; an xpmath driver calls the same function with the backend real and complex types.

The work was in the surrounding code. Kokkos `complex` exists only for builtin floating-point types, so each backend uses xpmath’s own complex struct. The `ql::` math wrappers needed overloads for those types. A few double-only habits had to be rewritten: unary plus, a sign stored in an `int`, and integer literals that became ambiguous constructors. Strict and fast tiers are selected at build time. The vendored tree records these changes with the pinned source.

---

## Accuracy

The 100,000 inputs per integral were generated from ranges that make sense for the physics. The same inputs were used to generate the ground truth, which used `quadmath` on CPU through the original serial CPU QCDLoop code.

![Coeff1-real precise digits versus the FP128 reference](../figures/CPU/coeff1_real_digit_histograms.png)

*Figure: Precise decimal digits of the real part of the leading coefficient, versus `Box_true.txt`, for 2,100,000 points per backend. Strict series are solid; fast series are dashed. Fast and strict curves lie on top of each other.*

Double’s median is **15.3** digits, close to the FP64 ceiling, but the lower tail reaches **8.2** digits. That tail is the reason a physicist reaches for fp128.

The extra-precision backends move the whole distribution up:

- `tf` / `tf_fast`: median **21.6** digits
- `qf` / `qf_fast`: median **28.6** digits
- `dd` / `dd_fast`: median **30.9** digits

`ff` / `ff_fast` stay near **13.8** digits, slightly below double. They are useful as a float-based rung, not as the accuracy upgrade. No backend produced a zero or a non-finite value in this audit.

---

## Performance on two NVIDIA GPUs

The timed quantity is kernel launch plus fence, at batch 12,800,000, one run per backend. A sweep of batch sizes showed that almost all integrals were filling out the GPU at that batch size. Only the fast xp tiers were timed: strict and fast accuracy curves were almost identical. Each integral is its own kernel.

![Per-integral GPU time ratios on B300 and B200](../figures/GPU/box_kernel_time_ratios.png)

*Figure: Top, `ff_fast / double`. Middle, `tf_fast / dd_fast`. Bottom, `qf_fast / dd_fast`. Blue is B300; orange is B200. The dashed line is equal time.*

`ff` is compared with double because `ff` is the float-based neighbour of native FP64, not an accuracy upgrade. `tf` and `qf` are compared with `dd` because the study is about buying more precision than double. Double is the insufficient baseline for that ranking. `dd` is the top extra-precision rung, about 31 digits, and is the peer against which the middle and upper float-based rungs should be judged.

On the FP32-advantaged B300, some of those comparisons are speedups:

- `ff_fast` is faster than double on **9 of 21** integrals: `B1`, `B2`, `B4`, `B6`, `B7`, `B8`, `B9`, `B11`, `B14`. The largest win is `B1`, at **0.36×** the double time.
- `tf_fast` is faster than `dd_fast` on **16 of 21** integrals. The largest win is `B6`, at **0.19×** the `dd_fast` time.
- `qf_fast` is faster than `dd_fast` on **2 of 21** integrals: `B1` and `B6`, both about **0.75×**.

On B200, none of these three comparisons is a speedup. B200 has full-rate FP64, so the float-based backends do not get the same arithmetic headroom.

### Why B300’s FP32 advantage is not a blanket speedup

B300’s achieved FP32/FP64 scalar throughput ratio is about **51×**. That headroom is real, and it is why some B300 integrals do speed up. It does not make every FP32-based kernel faster than its double-based baseline.

The extra-precision kernels do not reach the FP32 pipe peak that a brochure ratio assumes. Nsight on B300 finds double using about **83%** of the FP64 pipe, while `ff_fast` uses about **21%** of the FP32 pipe. The heavier configurations sit lower still: BIN `ff_fast` uses about **6%** of the FP32 pipe, averages about **202** registers per thread, and runs at about **11%** occupancy, with heavy spill traffic. `qf_fast` sits near the 255-register ceiling. Cheap FP32 arithmetic does not help a kernel that cannot keep that pipe busy.

---

## Bottom line

QCDLoop is a case where native double can lose almost half its digits, and where the coefficients are reused downstream. xpmath adds portable rungs on the precision ladder — `tf`, `qf`, and `dd` above double — through Kokkos. A direct integration already produces some B300 speedups: `ff_fast` versus double on several `B1`–`B16` integrals, and `tf_fast` versus `dd_fast` on most integrals. Closing the remaining gap on FP32-advantaged hardware requires a bit more involved engineering on the side of QCDLoop kernels, with strategies including keeping fewer multi-limb temporaries live in the leaves and splitting the heaviest configurations so the FP32 pipe can stay busy.
