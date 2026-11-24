# fp4-cost-model

Measuring how much kernel configuration matters for FP4 block-scaled kernels on
consumer Blackwell (sm_120), and whether a wave-aware cost model can pick
near-optimal configs from a few measurements. The study covers three kernel
backends: **Triton** (in place), **CUTLASS** (planned, the CUDA reference point)
and **hand-written CUDA** (planned), see below.

This is the **week 0 starter**: correct reference quantizers, Triton kernels
with their knobs exposed, a measurement harness, the week-5 spread test with
the gating rule, and a first cut of the RQ2 model comparison. It is meant to be
read, run and then rewritten as you go.

> **Status (2026-11-24): week 1 in progress on the 5060 Ti.** All quantizer
> recipes match the reference bit-for-bit on the GPU, both GEMM formats (MXFP4
> and NVFP4) pass and compile to the native block-scaled FP4 MMA
> (`OMMA.SF...4X` in SASS), and the full test suite passes on the GPU. The
> week-5 protocol (gate, noise guard, RQ2-RQ4 criteria) is committed. Not yet
> done: clock locking, the quick sweep and noise table, Nsight profiling, so
> **no timing data exists yet**.

## Layout

```
fp4cost/
  reference.py        ground truth: MXFP4/NVFP4 quantize, RN + SR, Hadamard, reference GEMM
  backends/           kernel backends: the interface (base.py) and Triton; CUTLASS and CUDA to come
  kernels/quantize.py families A + B: BF16 -> FP4 producer, optional fused Hadamard (Triton)
  kernels/gemm.py     family C: block-scaled FP4 GEMM via tl.dot_scaled (Triton)
  harness/            device info, NVML telemetry, L2 flush, timing, the sweep loop
  shapes.py           Llama-3-8B shapes + wave-boundary shapes for 36 SMs
  features.py         G, occupancy, waves, tail utilisation, roofline, L2 regime
  analysis.py         RQ1: oracle vs best static config, the gating rule, legality map
  models.py           RQ2: static / random / GBDT / GBDT+physics / wave model, leave-shapes-out
  report.py           HTML monitor: gate, spread, legality, noise, telemetry charts
  synthetic.py        toy wave-structured simulator, only for developing analysis code
scripts/
  check_env.py        day 1: GPU, versions, clocks, small correctness check
  check_native_path.py  is dot_scaled native FP4 or a BF16 emulation? (PTX/SASS + speed)
  run_spread.py       week 5: sweep shapes x configs (--backend), append to results/*.csv (resumable)
  analyze_spread.py   apply the gate, print legality + noise + spread tables
  report.py           render results/*.csv as results/report.html (charts; --demo to preview)
tests/                reference, kernels (GPU or interpreter), backends + sweep, analysis + models
```

**Recipe vs config.** Anything that changes the numbers is part of the
`Recipe` (format, rounding, Hadamard size, MXFP4 scale rule). Anything that
changes only speed is a config knob. Every config must reproduce the reference
bit-for-bit for round-to-nearest; the harness checks this on every
(shape, config) and records failures as data.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # torch >= 2.7 with CUDA 12.8+ is required for sm_120
pytest tests/                        # on the GPU
```

Without a GPU you can still run everything except timing:
`TRITON_INTERPRET=1 pytest tests/` (about a minute).

## Week 1 checklist on the 5060 Ti

1. ✅ `python scripts/check_env.py`. Expect `sm_120`, and OK for all quantizer
   recipes and both GEMM formats. Note the driver, CUDA and Triton versions in
   your run log.
2. ✅ `python scripts/check_native_path.py`. **This decides family C.**
   Result: native for both formats (block-scaled MMA in SASS, dumps in
   `results/asm/`), so family C stays on Triton.
   - `native (block_scale mma found)` and FP4 clearly faster than BF16: continue with Triton.
   - `LIKELY EMULATED`, or FP4 no faster than BF16: Triton is upcasting.
     Switch family C to CUTLASS's sm_120 block-scaled GEMM examples and expose
     the same knobs there. Families A/B are unaffected.
   - NVFP4 failing to compile is plausible (see caveats); MXFP4 alone is enough
     to start.
3. Try clock locking: `sudo nvidia-smi -lgc 2400,2400` (pick a value at or
   below your card's sustained boost), confirm with `check_env.py`, and undo
   with `sudo nvidia-smi -rgc`. If it doesn't stick, rely on the NVML filtering.
4. Quick sweep to shake out the harness:
   `python scripts/run_spread.py --family quant --quick` then
   `python scripts/analyze_spread.py results/quant_*_quick.csv`.
   Look at the noise table: if the relative IQR is near the spread you're trying
   to measure, increase `--reps` before anything else.
5. Profile 3-4 configs in Nsight Compute and compare achieved occupancy and
   DRAM throughput with `features.py`'s estimates.

## Week 5: the spread test

```bash
python scripts/run_spread.py --family quant     --recipes mxfp4-rn nvfp4-rn
python scripts/run_spread.py --family had_quant --recipes mxfp4-rn-h32 nvfp4-rn-h16
python scripts/run_spread.py --family gemm      --recipes mxfp4-rn nvfp4-rn
python scripts/analyze_spread.py results/*.csv
```

Run one family per process: a CUDA fault (illegal address) poisons the context
for the rest of the run, and runs resume where they stopped. The gate
thresholds live in `fp4cost/analysis.py` (`GATE_MEDIAN = 1.15`,
`GATE_P90 = 1.5`), next to the RQ2-RQ4 success criteria (`RQ2_*`, `RQ3_*`,
`RQ4_*`). Commit any change to them **before** the run.

Only the Llama layer shapes decide the gate; wave-boundary and probe shapes are
reported as a separate `stress` shape set. The oracle is noise-guarded: each
config's samples are split into interleaved halves (`median_a_us`,
`median_b_us`), the oracle and static default are chosen on half A and scored
on half B, and the unguarded `speedup_*_naive` numbers are printed alongside.

**Backends are analysed separately.** The gate and RQ1-RQ3 apply per backend,
and configs are never compared across backends. `run_spread.py --backend`
picks the backend (default `triton`) and writes
`results/<backend>_<family>_<gpu>.csv`; every row carries a `backend` column.

RQ3 reports a best config that is illegal under the other recipe as a separate
outcome (`share_illegal`) and leaves it out of the verdict, but keeps the
numbers: `results/rq3_detail.csv` has, per shape, the config's time under its
own recipe, the other recipe's oracle, and the best legal fallback
(`share_slower_fallback` in the summary table).

**Monitoring a run.** `python scripts/report.py` renders every CSV in
`results/` as `results/report.html`: a self-contained page (no server or
network) with the gate verdict, speedup vs the gate lines, per-shape spread,
legality map, noise histograms, and clock/temperature over the run. Re-run it
as the sweep writes rows; `--demo` previews it on toy data.

Each CSV row is one (shape, config): status (`ok`, `wrong`, `compile_error`,
`runtime_error`, `not_applicable`), median/p10/p90/IQR in microseconds, the
compiled kernel's registers, spills and shared memory, wave features, and clock,
temperature and power during its samples. The non-`ok` rows are the sm_120
legality map.

## CUDA backends (planned)

Two CUDA backends join Triton, for the same families and recipes, all measured
with the same harness and checked against the same reference:

- **`cutlass`: the reference point.** Kernels built on CUTLASS/CuTe, with their
  knobs (tile shape, stages, schedule, ...) exposed as the config space. They
  show what a mature library reaches on sm_120. Maintained with Claude.
- **`cuda`: hand-written kernels.** Designed and written by hand, partly to
  build CUDA expertise, then compared against `cutlass` and `triton` in this
  harness.

Shared plan:

1. A PyTorch extension per backend, built with `nvcc -arch=sm_120a -O3
   -lineinfo`, exposing the quantizer and GEMM launches with their knobs as
   runtime or template parameters (one instantiation per config).
2. `fp4cost/backends/cutlass.py` and `fp4cost/backends/cuda.py` implementing
   the `Backend` interface: config space, launches, grid size, and
   registers/spills/shared memory from `cudaFuncGetAttributes` (or
   `cuobjdump --dump-resource-usage`).
3. The same checks as Triton: bit-for-bit against `reference.py` for
   round-to-nearest, every config checked before it is timed.
4. **Quantizer first** (families A/B: simplest, memory-bound), then the
   block-scaled GEMM (family C). CUTLASS's sm_120 block-scaled GEMM examples
   cover family C directly; for the quantizer, the `cutlass` reference is a
   CuTe-based kernel, since CUTLASS ships FP4 quantization mainly inside GEMM
   epilogues rather than as a stand-alone kernel (to confirm against the
   installed CUTLASS version).

**New research question (RQ5, draft):** does what we learn about one backend
transfer to the others? For example, a cost model fit on Triton configs
reaching near-oracle CUTLASS/CUDA configs with few measurements, and whether the
same shapes are config-sensitive on every backend. The exact wording and
success criterion (`RQ5_*` in `fp4cost/analysis.py`) must be fixed **before any
CUTLASS or CUDA timing data**.

## Weeks 6-9: models

`fp4cost.models.evaluate(df)` runs leave-shapes-out cross-validation and
reports regret at budget k, the share of shapes within `RQ2_REGRET` of the
oracle (`share_within`), and Kendall tau for each method. Try it now on toy data:

```python
from fp4cost.synthetic import synthetic_gemm_sweep
from fp4cost.models import evaluate
print(evaluate(synthetic_gemm_sweep()))
```

The toy simulator exists only so the analysis code can be developed before
real data. Its numbers say nothing about the 5060 Ti.

## Known caveats and open decisions

- **NVFP4 GEMM in Triton (resolved).** `tl.dot_scaled` with E4M3 scales and
  16-value groups works on sm_120 with Triton 3.9. Scales are passed as raw
  uint8 and bitcast to E4M3 in the kernel, because Triton can't fill masked
  lanes of an fp8 load with integer 0. It lowers to native `OMMA.SF...UE4M3.4X`.
- **Interpreter artifacts** (CPU testing only, not kernel bugs): the
  interpreter rounds FP32 -> E4M3 incorrectly when a carry crosses a power of
  two, miscomputes BF16 `tl.dot`, and decodes `dot_scaled` scales as E8M0 only.
  The tests account for all three. On the GPU, tests require exact matches.
- **Hadamard as a TF32 dot.** Exact for BF16 inputs, but slower than a BF16 dot
  and much slower than an in-register butterfly. It is fine as a first version
  of family B; a faster transform is a legitimate config dimension later.
- **MXFP4 scale rule.** `ocp` (spec, clips the block tail) vs `ceil` (never
  clips). OCP plus stochastic rounding is biased downward at the top of each
  block (`tests/test_kernels.py` shows it), so the recipe matters for RQ3.
- **Timing resolution.** Single-launch CUDA events are coarse below ~5 us, and
  many quantizer shapes will sit there. If the noise table says so, switch to
  CUDA graphs or CUPTI for small shapes.
- **Occupancy** in `features.py` is an analytic estimate; validate it in Nsight
  (week 1, step 5). `MAX_CTAS_PER_SM` for sm_120 should be confirmed with
  `deviceQuery`.
- **The wave model** in `models.py` is a simplified per-config wave-linear
  model, not a reproduction of WaveTune. Read the paper's piecewise-bilinear
  formulation and extend it once real data is in.

## Not done yet (in plan order)

- [ ] Column-wise (transposed) quantizer output for Wgrad, and the tensor-amax pass for NVFP4
- [x] Backend interface and `backend` CSV column (Triton is the first backend)
- [ ] `cutlass` backend: quantizers (families A/B), then block-scaled GEMM (family C)
- [ ] `cuda` backend (hand-written): quantizers first, then GEMM
- [ ] RQ5 wording and success criterion, fixed before CUTLASS/CUDA timing data
- [ ] Split-K and persistent scheduling knobs for the GEMM
- [ ] Fused quantize -> GEMM prologue (stretch)
- [ ] Transfer pilot script: reuse a model fit on one GPU with k measurements on another
- [ ] Plots for the write-up
