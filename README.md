# fp4-cost-model

Measuring how much kernel configuration matters for FP4 block-scaled kernels on
consumer Blackwell (sm_120), and whether a wave-aware cost model can pick
near-optimal configs from a few measurements. The study covers three kernel
backends: **Triton** (in place), **CUTLASS + QuTLASS** (planned, the CUDA
reference point) and **hand-written CUDA** (planned), see below. The plan is
the "Revised Plan" doc (Nov 2, 2026); the timeline below follows it.
Decisions and the reasoning behind them are logged in
[`docs/decision-log.md`](docs/decision-log.md).

This is the **week 0 starter**: correct reference quantizers, Triton kernels
with their knobs exposed, a measurement harness, the week-5 spread test with
the gating rule, and a first cut of the RQ2 model comparison. It is meant to be
read, run and then rewritten as you go.

> **Status (2026-12-03): Triton GEMM swept on the 5060 Ti; the GEMM family
> fails the gate.** The overnight run (2026-12-02 23:13 to 2026-12-03 14:18,
> 15.1 h of the 21 h budget) timed both recipes on all 52 shapes: mxfp4-rn
> 108,160 configs, nvfp4-rn 110,031, no shape rejected by the clock rule.
> Gate (swz pipeline, 40 Llama shapes): best static config vs per-shape oracle
> median 1.109x / p90 1.162x (MXFP4) and 1.022x / 1.167x (NVFP4), against
> median >= 1.15 or p90 >= 1.5, so **GEMM: FAIL**, reported as a negative
> result. The overall verdict waits on the quantizer families (`quant`,
> `had_quant`), which are not swept yet. One nvfp4 config was lost to a
> one-off GPU hang (Xid 8); it was re-timed with `--retime-lost` (D48) on
> 2026-12-06: ok on 10 inputs, 10.42 ms, clean clocks, gate numbers unchanged.
> Earlier: the first overnight run (2026-12-01) was OOM-killed; its partial
> CSV is in `results/archive/` (D44).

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
  analysis.py         RQ1: oracle vs best static config, the gating rule, legality map; layout pipelines
  models.py           RQ2: static / random / GBDT / GBDT+physics / wave model, held-out shapes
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

**Scale layout is a pipeline, not a pooled knob (D45).** Whoever writes the
scales (the quantizer) fixes their layout, and the GEMM must read what it is
given. So the layout pipeline, `row` or `swz`, is a context like the recipe:
the gate, oracle, static default, random-at-k and RQ1-RQ5 are all taken within
one pipeline, never across. `swz_atom` is a load-method knob inside the `swz`
pipeline (same layout, loaded as whole atoms). The sweep itself is unchanged
(it still measures `LAYOUT` = `row`, `swz`, `swz_atom`; D41); the `pipeline`
column is derived from `cfg_LAYOUT`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # torch >= 2.7 with CUDA 12.8+ is required for sm_120
pytest tests/                        # on the GPU
```

Without a GPU you can still run everything except timing:
`TRITON_INTERPRET=1 pytest tests/` (about a minute).

## Timeline

Twelve weeks, six phases, one gate (from the plan). **Go deep before wide:** the
MXFP4 GEMM (family C) goes through the gate and the models first, since that is
where spread is most likely; families A/B and the other recipes join once that
pipeline works end to end.

| Weeks | Phase | Status |
|---|---|---|
| 1-2 | Setup and native-path check | done for Triton; QuTLASS/CUTLASS not built |
| 3-4 | Knobs and harness | mostly in place (from week 0) |
| 5 | Spread test, then the **gate** | GEMM swept 2026-12-03: FAIL; quantizer families next |
| 6-9 | Dataset and models | analysis code ready, no data |
| 10-11 | Transfer pilot (first thing to cut) | not started |
| 12 | Write-up | not started |

### Weeks 1-2: setup and native-path check

1. ✅ `python scripts/check_env.py`. Expect `sm_120`, and OK for all quantizer
   recipes and both GEMM formats. Note the driver, CUDA and Triton versions in
   your run log.
2. ✅ `python scripts/check_native_path.py`: SASS check plus FP4 vs BF16 speed.
   Native for both formats (block-scaled MMA in SASS, dumps in `results/asm/`),
   so family C stays on Triton. Still to record: the FP4 vs BF16 speed with
   clocks locked. (Had it said `LIKELY EMULATED`, family C would have moved to
   CUTLASS's sm_120 block-scaled GEMM.)
3. ✅ FP4 vs BF16 correctness: every quantizer recipe bit-for-bit, both GEMMs
   within tolerance of the reference.
4. ✅ Clocks: **every GPU runs unlocked** (decision D13 in the decision log).
   Rented GPUs usually can't be locked, and locking fixes the SM clock but not
   the memory clock, which shifts the compute/memory balance. Locking with
   `sudo nvidia-smi -lgc` and `--locked-clock` is kept for diagnostics only.
   Each run records the card's maximum clocks and power limit, and
   `run_spread.py` warns if the power limit is below the default.
5. Quick sweep to shake out the harness:
   `python scripts/run_spread.py --family quant --quick`, then
   `python scripts/analyze_spread.py results/triton_quant_*_quick.csv` and
   `python scripts/report.py`. Look at the noise table: if the relative IQR is
   near the spread you're trying to measure, increase `--reps`.
   Before the full GEMM sweep, run the cost/drift pilot (D38, ~15-30 min, tmux):
   `python scripts/pilot_cost.py run`, then `python scripts/pilot_cost.py summarize`.
   It decides chunking (D34) and whether the full EVICT cross stays (D36), by
   rules fixed in the decision log; it prints no speedups.
6. Build QuTLASS and CUTLASS for sm_120 (`-arch=sm_120a`) and run their
   sm_120 FP4 examples: the starting point for the `cutlass` backend.
7. Profile 3-4 configs in Nsight Compute and compare achieved occupancy and
   DRAM throughput with `features.py`'s estimates.

### Weeks 3-4: knobs and harness

Knobs for the MXFP4 GEMM first, then families A and B.

- ✅ Harness: L2 flush, NVML logging (one reading per sample), randomized
  (config, repetition) order, correctness on every config before timing.
- ✅ Protocol: split-half noise guard, Llama shapes gate / wave shapes as
  stress test, L2 regimes (breakdown only, D35), clock rule, thresholds and RQ criteria frozen in
  `fp4cost/analysis.py`.
- ✅ GEMM knobs: tile M/N/K, stages, warps, swizzle (`GROUP_M`), `EVICT`, and
  the scale layout `LAYOUT` (D41), read as a pipeline contract (D45).
- ❌ GEMM knob: split-K.
- ✅ Quantizer knobs: block size, rows per CTA, warps. ❌ Vector width.
- Validate `features.py`'s occupancy estimate in Nsight on a handful of configs
  before relying on it.

### Week 5: the spread test

MXFP4 GEMM first, both L2 regimes; then the other families and recipes.

The GEMM sweep is overnight (~16.5 h for both recipes): it runs under a 21 h
budget rule (decision D41) that starts the next recipe only if the time left
exceeds 1.2x its estimate; a recipe that resumes with shapes already timed has
its hours scaled up to the whole recipe before that estimate (D44). The first
run (2026-12-01) was OOM-killed on its third shape; its partial CSV is in
`results/archive/`, and the full run finished on 2026-12-03 (15.1 h). Start
it in tmux, inside a user scope that survives an out-of-memory kill of one
process (D44; systemd's default stops the whole scope, and the budget runner
then logs the killed child and retries):

```bash
systemd-run --user --scope -p OOMPolicy=continue \
    python scripts/run_gemm_budget.py > results/logs/gemm_budget_$(date +%F).log 2>&1
# configs that killed the CUDA context on a finished shape: re-time them alone (D48)
python scripts/run_spread.py --family gemm --recipes nvfp4-rn --retime-lost
python scripts/run_spread.py --family quant     --recipes mxfp4-rn nvfp4-rn
python scripts/run_spread.py --family had_quant --recipes mxfp4-rn-h32 nvfp4-rn-h16
python scripts/analyze_spread.py results/*.csv
```

Clocks stay unlocked. Long runs go in tmux with output to `results/logs/`.
`run_spread.py` times each shape in its own child process (D44), which frees
the memory the compiler keeps; `--in-process` turns that off. Shapes run in one
fixed order (a seeded permutation, kept on resume), each block has its own
sample-order seed, and the run's lowest temperature (T_base, below) is carried
from child to child. Kernel times are read from the profiler's raw Kineto
events, bit-identical to the old path and far lighter on RAM. A shape that
cannot be set up (e.g. it does not fit in GPU memory) is skipped and the run
goes on.

Run one family per process: a CUDA fault (illegal address) poisons the context
for the rest of the run, and runs resume where they stopped. The gate
thresholds live in `fp4cost/analysis.py` (`GATE_MEDIAN = 1.15`,
`GATE_P90 = 1.5`), next to the RQ2-RQ4 success criteria (`RQ2_*`, `RQ3_*`,
`RQ4_*`). Commit any change to them **before** the run.

Only the Llama layer shapes decide the gate; wave-boundary and probe shapes are
reported as a separate `stress` shape set. The gate pools all Llama shapes of a
(backend, family, recipe, **pipeline**), every L2 regime together: 40 GEMM
shapes, 20 quantizer shapes (D45). The thresholds are unchanged. The **`swz`
pipeline decides the week-5 gate**; the `row` pipeline is reported with the
same numbers. (A group with no `swz` rows at all, i.e. pre-D41 data, is decided
by what it has.) A family passes if either recipe does. The best `swz` vs best
`row` config per shape is also printed, descriptive only: how much the layout
matters, kept out of every verdict. The token counts are
M = 1, 16, 32, 64 (decode, D37) and 128 to 8192 (prefill). A breakdown by L2
regime is always printed next to it, descriptive only (D35). The oracle is noise-guarded: each
config's samples are split into interleaved halves (`median_a_us`,
`median_b_us`), the oracle and static default are chosen on half A and scored
on half B, and the unguarded `speedup_*_naive` numbers are printed alongside.

**Timing.** Each sample is one call, L2 flushed before it in cold mode. The
flush reads a buffer of at least 2x L2 that is never written, so the timed
kernel finds no useful data in L2 and no dirty lines to write back (D33;
`flush_mode` column). Its time
is the sum of the CUPTI kernel durations of the kernels it launched (`timer`
column; CUDA events are recorded alongside as `median_event_us`). A timed call
must launch only the kernels being measured: wrappers cache dummy tensors and
the NVFP4 GEMM's `alpha` is precomputed per input.

**Warm-up and clock rule** (fixed before data: `CLOCK_DROP`, `CLOCK_FLOOR`
and `THROTTLE_BAD` in `fp4cost/analysis.py`). While a shape's configs compile,
the GPU drops to its idle state (P8, about 220 MHz on the 5060 Ti) and needs
about 0.4 s of load to ramp back up, longer than a small shape's whole timing.
Before warm-up, a cooldown guard waits (idle) until the GPU is within 5 C of
the coolest temperature seen in the run (T_base), at most 45 s, or until it
reaches the warm-idle plateau (the temperature fell less than 1 C over the last
10 s; the fans stop below about 50-55 C, so T_base + 5 can be out of reach), so
every shape starts from a similar thermal state (D34, D46; `cooldown_s`,
`temp_timing_start`). The CSV records what ended the wait (`cooldown_stop`:
target, plateau, cap, cool, off, no_nvml), `temp_after_cooldown` and
`fan_pct_before_cooldown`. Then,
before timing each shape, the sweep keeps the GPU busy with that shape's
kernels for at least 1 s and until NVML reports P0-P2 (10 s cap). All configs
of a shape are then timed together as one block. A block is invalid if, during
its timed samples, NVML reported power-cap, thermal or hardware slowdown
throttling, or the lowest SM clock fell more than 5% below the run's median
clock, or below 65% of the card's maximum SM clock (which catches a run that is
slow throughout, or stuck partway up its ramp). Every NVML reading counts:
NVML's "idle" flag doesn't track the GPU's power state. At the end of the sweep each invalid shape is re-timed once
(`attempt` 2). A shape that is still invalid stays in the CSV, flagged, and is
left out of the gate and the models. `analyze_spread.py` prints how many shapes
were re-timed or excluded, and repeats the gate without the rule as a
robustness check.

**Backends are analysed separately.** The gate and RQ1-RQ3 apply per backend,
and configs are never compared across backends or across layout pipelines. `run_spread.py --backend`
picks the backend (default `triton`) and writes
`results/<backend>_<family>_<gpu>.csv`; every row carries a `backend` column.

RQ3 compares recipes within a pipeline. It reports a best config that is illegal under the other recipe as a separate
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

### Weeks 6-9: dataset and models

From the plan: an early two-hour check on a rented RTX 5090 in week 6 (do the
wave features carry over to a different SM count?), the recipe sweep (RQ3),
and the model comparison (RQ2): best static, tritonBLAS-style analytic (k = 0),
random at budget k, WaveTune-style piecewise bilinear, GBDT with and without
wave/byte features, exhaustive oracle. Post an early dataset or blog post by
week 8 (scoop risk). Metrics: speedup over static (median, p90), regret at
top-k, measurements to within 5% of the oracle, Kendall tau, decision latency
(us per shape); per-shape Triton autotuning reported as cost in GPU-seconds.


`fp4cost.models.evaluate(df)` runs cross-validation over held-out shapes and
reports regret at budget k, the share of shapes within `RQ2_REGRET` of the
oracle (`share_within`), and Kendall tau for each method. It runs two splits
and prints both tables (decision D23): GroupKFold over (M, N, K) shapes, which
decides the RQ2 verdict (`RQ2_SPLIT`), and right under it leave-one-(N, K)-out,
a robustness check for layers never seen that does not affect the verdict. Each
(family, recipe, pipeline, L2 mode, GPU, shape) is scored on its own, so pooled
recipes and pipelines are never mixed (decisions D32, D45): each unit has its
own oracle and static default, and the RQ2 verdict pools the units of both
pipelines, as it pools recipes. Models train on every shape, but the main columns
score the held-out Llama shapes only, like the gate; the stress shapes are
reported on the side (`share_within_other`, decision D40). Try it now on toy data:

```python
from fp4cost.synthetic import synthetic_gemm_sweep
from fp4cost.models import evaluate
print(evaluate(synthetic_gemm_sweep()))
```

The toy simulator exists only so the analysis code can be developed before
real data. Its numbers say nothing about the 5060 Ti.

### Weeks 10-11: transfer pilot (RQ4)

3-4 rented sm_120 cards with different SM counts and L2 sizes: how many
measurements on a new GPU reach within 5% of the oracle, compared with starting
from scratch. The first thing to cut if the schedule slips. "Within 5%" is
RQ2's criterion (decision D40): at least 80% of the held-out Llama shapes
within 5% at k <= 4. The measurements counted are calibration shapes on the
new card (decision D42): N_cal shapes fully swept, separate from the per-shape
selection budget k. The transfer source is trained only on the target's
pipeline (D45). `models.evaluate_transfer` runs the transfer and scratch
arms over N_cal; `transfer_result` / `transfer_verdict` return pass, fail,
inconclusive, not_reached or no_room. Median regret and the curve over k are
diagnostics.

### Week 12: write-up

End-to-end check (one full linear layer, forward and backward, selected configs
vs defaults, so the kernel-level gains are shown to survive), public repo with
one-command reproduction, open dataset with NVML logs, the sm_120 legality map,
blog post. Check whether vLLM issue #21014 (Triton NVFP4 GEMM fallback for
sm_120) is still open and offer a PR with the tuned GEMM.

## CUDA backends (planned)

Two CUDA backends join Triton, for the same families and recipes, all measured
with the same harness and checked against the same reference:

- **`cutlass`: the reference point.** Existing sm_120 kernels with their knobs
  exposed as the config space, as the plan recommends ("the contribution is the
  knobs, the harness and the dataset, not the kernels"): CUTLASS's sm_120
  block-scaled GEMM examples for family C, and QuTLASS's `fusedQuantize` and
  fused Hadamard kernels (built on CUTLASS) for families A and B. They show what
  a mature library reaches on sm_120. Maintained with Claude.
- **`cuda`: hand-written kernels.** Designed and written by hand to build CUDA
  expertise, then compared against `cutlass` and `triton` in this harness. Off
  the critical path: it feeds RQ5 and never delays the week-5 gate.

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
4. **GEMM first** (family C, MXFP4 then NVFP4), following the plan's depth-first
   order, then the quantizers (families A/B).

**RQ5 (decision D42):** do physics- and wave-aware cost models transfer across
kernel implementations on the same GPU? Source = the Triton sweep, target =
CUTLASS or the hand-written CUDA backend (two separate verdicts), GEMM first.
- (b) Transfer, primary: the RQ4 setup with "card" replaced by "backend".
  Models use backend-agnostic features only (`models.common_features`: shape,
  output tile, waves, occupancy, resources, bytes, roofline). The source is
  restricted to the target's pipeline: a CUTLASS target reads `swz` scales, so
  it never sees a `row` Triton config (D45). Transfer = the
  Triton model plus a residual fit on N_cal calibration shapes, added only on
  test shapes in a phase the calibration covers (D47). Scratch = the same model
  kind fit on those shapes only. The GBDT pair decides; a ridge pair is
  reported alongside. Verdict on the smallest N_cal
  reaching RQ2's criterion; transfer must also beat random-at-k and the static
  default.
- (b) also has a zero-shot point: N_cal = 0.
- (a) Structure, secondary: Spearman rho of per-shape spread between the two
  backends, overall and within phase (decode M <= 64 / prefill), with a
  bootstrap interval. It passes if the within-phase lower bound is >= 0.6
  (`rq5_sensitivity`).
- `rq5_verdict` reports both parts together, e.g. `pass+no_structure`.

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
- **Timing (resolved, decision D17).** Kernels are timed with CUPTI: the GPU's
  own start and end of each kernel, about 32 ns resolution, without launch
  overhead. CUDA events, measured alongside (`median_event_us`), added about
  3.5 us per call on small kernels and stepped in about 1 us, which compressed
  config ratios toward 1. `--timer events` remains as a fallback; each row
  records the timer used and the kernels per call.
- **Occupancy** in `features.py` is theoretical occupancy, following the CUDA
  occupancy calculator and tested against the driver (decision D19). Achieved
  occupancy in Nsight is still to check (weeks 3-4).
- **Transfer at small N_cal (D47).** The GBDT residual decides RQ4/RQ5; a
  ridge residual and a ridge scratch arm (config-level features, fixed alpha)
  are reported alongside, to tell overfitting at small N_cal from a lack of
  transfer. Both residuals are phase-gated: applied only to test shapes in a
  phase (decode M <= 64 / prefill) a calibration shape covers.
- **The wave model** in `models.py` is a simplified per-config wave-linear
  model, not a reproduction of WaveTune. Read the paper's piecewise-bilinear
  formulation and extend it once real data is in.

## Not done yet (in plan order)

- [x] Backend interface and `backend` CSV column (Triton is the first backend)
- [x] Clock rule: throttle reasons + 5% clock drop, re-time once, flag
- [x] Clocks: unlocked protocol, warm-up, absolute clock floor
- [x] Noise table with correct clocks (from the full GEMM sweep; the quick sweep was superseded)
- [x] Cost/drift pilot before the full GEMM sweep (D38)
- [ ] Build QuTLASS and CUTLASS for sm_120 (week 1-2)
- [ ] Nsight check of the occupancy estimate (week 3-4)
- [x] L2 eviction-hint knob for the GEMM (`EVICT`, decision D29)
- [x] Scale layout knob, row-major vs swizzled 128x4 atoms, for both kernels (`LAYOUT`, decision D41)
- [x] Layout as a pipeline contract: gate, oracle, static default, RQ1-RQ5 per pipeline, `swz` decides the gate (D45)
- [x] Overnight OOM fixes: raw Kineto attribution, one process per shape, fixed shape order, scoped launch (D44)
- [x] Cooldown guard stops at the warm-idle plateau, new CSV columns (D46)
- [x] Overnight GEMM run: both recipes, 52 shapes each, 15.1 h (2026-12-02/03); one nvfp4 config lost to a launch timeout
- [x] GEMM gate: FAIL (median 1.109x MXFP4, 1.022x NVFP4; p90 <= 1.167x)
- [x] Lost-config re-time built (`--retime-lost`, D48)
- [x] Re-time the lost nvfp4 config (D48, 2026-12-06: ok, 10.42 ms, gate unchanged)
- [x] Driver 595.112.07 (D49): reboot, `check_env.py`, GEMM panel re-time: flag on the median test only, p90 1.53%, oracle unchanged -> accepted (D50)
- [x] Quantizer sweeps: `quant` (mxfp4-rn, nvfp4-rn) and `had_quant` (mxfp4-rn-h32, nvfp4-rn-h16), then the gate over all families (2026-12-07, driver 595.112.07: all ok, no clock re-times; gate FAIL in every family, swz/llama medians 1.004-1.109, p90s 1.029-1.167)
- [ ] Repro panel on 2-3 other nights (D43): panel built 2026-12-07 (`results/repro/panel.json`, 36 blocks, 249 configs); run `repro_panel.py run` on each night, then `compare`
- [x] Transfer at small N_cal: GBDT primary, ridge reported, phase-gated residuals (D47)
- [ ] Split-K knob for the GEMM, vector-width knob for the quantizers (week 3-4)
- [ ] `cutlass` backend: CUTLASS GEMM first, then QuTLASS quantizers
- [ ] `cuda` backend (hand-written), off the critical path
- [x] RQ5 wording and success criterion, fixed before CUTLASS/CUDA timing data (decision D42)
- [ ] tritonBLAS-style analytic baseline (k = 0) and a WaveTune-style piecewise bilinear model (week 6-9)
- [ ] Decision latency metric and autotuning cost in GPU-seconds (week 6-9)
- [ ] Column-wise (transposed) quantizer output for Wgrad, and the tensor-amax pass for NVFP4
- [ ] Persistent scheduling knob for the GEMM
- [ ] Fused quantize -> GEMM prologue (stretch)
- [ ] Transfer pilot script: reuse a model fit on one GPU with k measurements on another
- [ ] End-to-end linear-layer check (week 12)
- [ ] Figures for the write-up, exported from real data
