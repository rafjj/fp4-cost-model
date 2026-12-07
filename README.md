# fp4-cost-model

How much does kernel configuration matter for FP4 block-scaled kernels on
consumer Blackwell (sm_120)? And can a wave-aware cost model pick
near-optimal configs from a few measurements?

This repo has bit-exact reference quantizers, Triton kernels with their tuning
knobs exposed, a measurement harness built for noisy consumer GPUs, and the
analysis that decides whether configuration spread is large enough to be worth
modelling (the *gate*). The reasoning behind every protocol choice is in
[`docs/decision-log.md`](docs/decision-log.md) (decisions D1-D50).

## Status (2026-12-07)

**All three kernel families are swept on the RTX 5060 Ti, and none passes the
gate.** So the main result is negative: on this GPU, one well-chosen static
config per (family, recipe) gets close to the per-shape best. The rule fixed
before any data was taken: a family passes if its best per-shape config beats
the best single static config by a median of at least 1.15x, or by a p90 of at
least 1.5x, over the Llama-3-8B shapes.

| Family | Recipe | Shapes | Configs / shape | Median | p90 | Gate |
|---|---|---|---|---|---|---|
| GEMM (C) | MXFP4, RN | 40 | 1,060 | 1.109x | 1.162x | fail |
| GEMM (C) | NVFP4, RN | 40 | 1,096 | 1.022x | 1.167x | fail |
| Quantizer (A) | MXFP4, RN | 20 | 185 | 1.004x | 1.134x | fail |
| Quantizer (A) | NVFP4, RN | 20 | 185 | 1.006x | 1.029x | fail |
| Hadamard + quantizer (B) | MXFP4, RN, H32 | 20 | 155 | 1.046x | 1.090x | fail |
| Hadamard + quantizer (B) | NVFP4, RN, H16 | 20 | 171 | 1.008x | 1.140x | fail |

All numbers are for the `swz` scale-layout pipeline, which decides the gate
(D45); the `row` pipeline also fails everywhere. They come from
`python scripts/analyze_spread.py results/triton_*.csv` and are noise-guarded:
configs are chosen on one half of the samples and scored on the other. They
are the same with or without the clock rule. Every config passed the
correctness check on every shape, apart from one GEMM config lost to a one-off
GPU hang and re-timed (D48).

Also measured, descriptive only (not part of any verdict):
- **The scale layout matters for the GEMM:** the best swizzled-layout config
  takes 0.85x (MXFP4) and 0.90x (NVFP4) the time of the best row-major one at
  the median Llama shape.
- **The best GEMM config depends on the recipe** (RQ3): reusing one recipe's
  best config for the other is more than 5% slower on most shapes, except
  those that fit in L2. For the Hadamard quantizers it mostly does not.

**What's left:**
1. Day-to-day reproducibility: the fixed panel (`results/repro/panel.json`,
   36 blocks, 249 configs) is re-timed on 2-3 other nights (D43).
2. The final report: the spread study and the sm_120 legality map.

Because the gate failed, the modelling phases (RQ2 model comparison, RQ4
transfer across GPUs) were not run. Their analysis code is in the repo and
tested on synthetic data. The CUTLASS/QuTLASS and hand-written CUDA backends
(RQ5) were not started. The originally planned follow-up, a Triton NVFP4 GEMM
fallback for vLLM (issue #21014), is moot: that issue was closed as not
planned, and sm_120 now has CUTLASS and FlashInfer NVFP4 backends.

## Hardware and software

- **GPU:** RTX 5060 Ti 8 GB (sm_120, 36 SMs, 32 MB L2, 448 GB/s), clocks
  unlocked (D13). It is also the desktop GPU, so runs stay under ~6 GB.
- **Stack:** Triton 3.9, PyTorch 2.15 (CUDA 13.2), Python 3.14.
- **Driver:** the GEMM data is on 595.99.02. An automatic upgrade moved the
  driver to 595.112.07 before the quantizer sweeps. A re-timed GEMM panel showed
  0.5% median drift, and the fastest config was the same in all 12 blocks, so
  the GEMM data was kept (D49, D50). Every run records its driver in its
  `*_device.json`.

## Layout

```
fp4cost/
  reference.py        ground truth: MXFP4/NVFP4 quantize, RN + SR, Hadamard, reference GEMM
  backends/           backend interface (base.py) and the Triton backend
  kernels/quantize.py families A + B: BF16 -> FP4 quantizer, optional fused Hadamard (Triton)
  kernels/gemm.py     family C: block-scaled FP4 GEMM via tl.dot_scaled (Triton)
  harness/            device info, NVML telemetry, L2 flush, CUPTI timing, the sweep loop
  inputs.py           seeded test inputs
  shapes.py           Llama-3-8B shapes + wave-boundary shapes for 36 SMs
  features.py         occupancy, waves, tail utilisation, roofline, L2 regime
  analysis.py         the gate, RQ1/RQ3 tables, legality map, clock rule; thresholds frozen here
  models.py           RQ2/RQ4/RQ5: static, random-at-k, GBDT, GBDT+physics, wave model, transfer
  repro.py            day-to-day reproducibility panel and verdict (D43)
  report.py           self-contained HTML monitor
  synthetic.py        toy simulator, only for developing the analysis code
scripts/
  check_env.py        GPU, versions, clocks, correctness of every recipe
  check_native_path.py  is dot_scaled native FP4? (SASS dump + FP4 vs BF16 speed)
  run_spread.py       the sweep: shapes x configs -> results/<backend>_<family>_<gpu>.csv (resumable)
  run_gemm_budget.py  overnight GEMM sweep under a time budget (D41)
  analyze_spread.py   gate, legality, noise, clock rule, layout and RQ3 tables
  repro_panel.py      build / run / compare the reproducibility panel
  report.py           render results/*.csv as results/report.html
  make_viz_data.py    JSON data for the GEMM results dashboard
  pilot_cost.py, reps_study.py, probe_*.py, check_*.py
                      one-off protocol studies, each tied to a decision in the log
tests/                reference, kernels, backends + sweep, analysis, models, repro
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # sm_120 needs a PyTorch build with CUDA 12.8+
pytest -q                           # on the GPU; TRITON_INTERPRET=1 pytest -q runs without one
python scripts/check_env.py         # expect sm_120 and OK for every recipe
```

## Reproducing the results

Long runs belong in tmux, with output to `results/logs/`.

```bash
# family C, about 15 h for both recipes; a scope that survives one process's OOM kill (D44)
systemd-run --user --scope -p OOMPolicy=continue \
    python scripts/run_gemm_budget.py > results/logs/gemm_budget_$(date +%F).log 2>&1
python scripts/run_spread.py --family gemm --recipes nvfp4-rn --retime-lost   # only if a config was lost (D48)

# families A and B, about 3.7 h together
python scripts/run_spread.py --family quant     --recipes mxfp4-rn nvfp4-rn
python scripts/run_spread.py --family had_quant --recipes mxfp4-rn-h32 nvfp4-rn-h16

python scripts/analyze_spread.py results/triton_*.csv   # the gate and every table
python scripts/report.py                                # results/report.html

# reproducibility (D43): build once, run on other nights, then compare
python scripts/repro_panel.py build results/triton_gemm_*.csv results/triton_quant_*.csv results/triton_had_quant_*.csv
python scripts/repro_panel.py run
python scripts/repro_panel.py compare
```

The results CSVs are not in the repo (`results/` is ignored); they will be
published with the final report.

## Method

**Recipe vs config.** Anything that changes the numbers is part of the
`Recipe`: format, rounding, Hadamard size, MXFP4 scale rule. Anything that
changes only speed is a config knob. Every config must reproduce
`fp4cost/reference.py` bit-for-bit for round-to-nearest. The sweep checks this
on 10 seeded inputs per (shape, config) before timing, and records failures as
data.

**Knobs.**
- GEMM: tile M/N/K, pipeline stages, warps, `GROUP_M` swizzle, L2 eviction
  hint (`EVICT`, D29) and scale layout (`LAYOUT`, D41), about 2,100 configs
  per recipe.
- Quantizers: block size, rows per CTA, warps and `LAYOUT`.
- Not built: split-K, vector width, persistent scheduling.

**Scale layout is a pipeline, not a pooled knob (D45).** The quantizer that
writes the scales fixes their layout, and the GEMM must read what it is given.
So `row` and `swz` are contexts like the recipe: the gate, oracle, static
default and every RQ are computed within one pipeline. `swz_atom` is a load
method inside `swz`.

**Shapes and the gate.**
- Llama-3-8B layer shapes decide the gate: 40 GEMM shapes and 20 quantizer
  shapes, with token counts M = 1, 16, 32, 64 (decode, D37) and 128 to 8192
  (prefill).
- Wave-boundary and probe shapes for 36 SMs are a separate `stress` set,
  reported but never deciding.
- The gate pools all Llama shapes of a (backend, family, recipe, pipeline). A
  breakdown by L2 regime (in L2 / mixed / DRAM) is always printed and never
  decides (D35).
- The thresholds (`GATE_MEDIAN = 1.15`, `GATE_P90 = 1.5`) and the RQ success
  criteria live in `fp4cost/analysis.py` and were committed before any data.

**Timing.**
- Each sample is one call with L2 flushed before it. The flush reads a
  never-written buffer of at least 2x L2, verified with Nsight Compute (D33).
- Time is the sum of the call's kernel durations from CUPTI, read from the
  profiler's raw Kineto events (D17, D44). CUDA events, recorded alongside,
  added about 3.5 us of launch overhead.
- 30 repetitions (D18), with (config, repetition) order randomized and seeded
  per block.

**Thermal state and clocks** (rules fixed before data in `fp4cost/analysis.py`).
- Clocks stay unlocked.
- Before each shape, a cooldown guard waits until the GPU is within 5 C of the
  run's coolest temperature, or on the warm-idle plateau, at most 45 s (D34,
  D46). Then a warm-up keeps the GPU busy for at least 1 s and until NVML
  reports P0-P2.
- All configs of a shape are timed as one block. The block is invalid if NVML
  reports power, thermal or hardware throttling, or if the SM clock drops more
  than 5% below the run's median or below 65% of the card's maximum. Invalid
  blocks are re-timed once; a block still invalid is left out.
- Each shape runs in its own child process (D44), so a CUDA fault or the
  compiler's memory cannot take down the run.

**Reproducibility (D43).** A fixed panel is re-timed on other nights: per
(family, recipe, pipeline), the smallest, median and largest Llama shape, each
with its oracle config, the static default and the configs at the 10th-90th
percentiles of its times (at most 7). The day-to-day verdict compares the drift of time ratios within a run
against the within-run split-half noise (median), plus a p90 cap of 2.5%.

**Output.** One CSV row per (shape, config):
- status: `ok`, `wrong`, `compile_error`, `runtime_error` or `not_applicable`;
  the non-`ok` rows are the sm_120 legality map;
- median/p10/p90/IQR and the split-half medians, in microseconds;
- registers, spills and shared memory of the compiled kernel;
- wave features;
- clock, temperature, power and throttle state during the block.

## Known caveats

- **NVFP4 in Triton:** `tl.dot_scaled` with E4M3 scales works on sm_120 with
  Triton 3.9 once the scales are passed as raw uint8 and bitcast in the kernel
  (D1). It lowers to the native `OMMA.SF...UE4M3.4X` instruction.
- **Hadamard as a TF32 dot:** exact for BF16 inputs, but slower than an
  in-register butterfly. A faster transform would be a further config
  dimension.
- **MXFP4 scale rule:** `ocp` (the spec, clips the block tail) vs `ceil` (never
  clips). OCP plus stochastic rounding is biased downward at the top of each
  block (`tests/test_kernels.py`).
- **Occupancy** in `features.py` is theoretical occupancy (D19). It was not
  checked against achieved occupancy in Nsight.
- **Interpreter artifacts** (CPU testing only): the Triton interpreter
  mis-rounds some FP32 -> E4M3 carries, miscomputes BF16 `tl.dot` and decodes
  `dot_scaled` scales as E8M0 only. The tests account for this; on the GPU they
  require exact matches.
- **First-shape compile time:** a shape that starts a new compile class spends
  7-12 minutes compiling all configs before timing. Timing is not affected.

## Checklist

Done:
- [x] Reference quantizers and GEMM; Triton kernels for families A, B and C; native FP4 path confirmed in SASS
- [x] Harness: CUPTI timing, L2 flush, NVML telemetry, cooldown + warm-up, clock rule, per-shape processes
- [x] Protocol fixed before data: gate, split-half noise guard, layout pipelines, RQ1-RQ5 criteria (D1-D47)
- [x] GEMM sweep, both recipes, 52 shapes (2026-12-02/03, 15.1 h); lost config re-timed (D48)
- [x] Driver change check, GEMM panel on 595.112.07 (D49, D50)
- [x] Quantizer sweeps, `quant` and `had_quant`, 25 shapes each (2026-12-07)
- [x] Gate over all families: fail everywhere
- [x] Reproducibility panel built (2026-12-07)

To do:
- [ ] Reproducibility panel: `repro_panel.py run` on 2-3 other nights, then `compare`
- [ ] Final report: spread study, sm_120 legality map, figures from the real data

Not pursued after the gate failed (code exists where noted):
- RQ2 model comparison (`models.evaluate`), RQ4 transfer pilot on rented GPUs (`models.evaluate_transfer`)
- `cutlass` (CUTLASS + QuTLASS) and hand-written `cuda` backends, RQ5
- Split-K, vector-width and persistent-scheduling knobs; quantizer fused into the GEMM prologue
- Column-wise (transposed) quantizer output for Wgrad; tensor-wide amax pass for NVFP4
- Nsight occupancy check; end-to-end linear-layer check

## License

MIT, see [`LICENSE`](LICENSE).
