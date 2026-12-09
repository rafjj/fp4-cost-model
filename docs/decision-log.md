# Decision log

This file records the decisions taken in the project and the steps that led to
them, so that anyone (including us, months from now) can see **what** was
decided, **why**, and **what else was considered**.

How to read it:

- **[At a glance](#at-a-glance)** lists every decision in one line.
- Each **decision** then goes from simple to detailed: *In short* (one or two
  plain sentences), *Why* (the reasoning), *Details* (the technical specifics,
  alternatives, and where it lives in the code), and *Status*.
- **[Steps taken](#steps-taken)** is the chronological diary of the work.
- **[Open questions](#open-questions)** lists what is still to be decided.

The research plan itself is the "Revised Plan" (Nov 2, 2026). The README's
Timeline follows it; this log records where we followed it, refined it, or
departed from it.

A rule that runs through everything below: **anything that decides a result
(thresholds, filters, success criteria) is fixed in code and committed before
the data it applies to exists.** Changes are allowed only while no week-5 data
exists, and every change is recorded here.

---

## At a glance

| # | Date | Decision | Status |
|---|---|---|---|
| D1 | 2026-11-23 | Load NVFP4 scales as raw bytes so the Triton GEMM compiles on sm_120 | done `4c1740a` |
| D2 | 2026-11-23 | Keep the GEMM on Triton: it uses the native FP4 tensor-core instruction | done |
| D3 | 2026-11-23 | Only the Llama shapes decide the gate; wave-boundary shapes are a stress test | done `93f48c3` |
| D4 | 2026-11-23 | Oracle noise guard: choose on half the samples, score on the other half | done `93f48c3`, `bfa84d5` |
| D5 | 2026-11-23 | RQ2-RQ4 success criteria fixed in code before data | done `93f48c3` |
| D6 | 2026-11-24 | RQ2's threshold is read from one constant, not hardcoded | done `bfa84d5` |
| D7 | 2026-11-24 | RQ3: an illegal config is a separate outcome, but its numbers are kept | done `bfa84d5` |
| D8 | 2026-11-24 | Kernel backends behind one interface; every CSV row names its backend | done `df6b76a` |
| D9 | 2026-11-24 | Two CUDA backends: CUTLASS + QuTLASS as reference, hand-written CUDA alongside; new RQ5 | planned `ccc32f3`, `6b68cb8` |
| D10 | 2026-11-24 | Follow the plan's order: MXFP4 GEMM first, then the quantizers | done `6b68cb8` |
| D11 | 2026-11-24 | HTML monitor for results; figures for the repo only from real data | done `9d69cae` |
| D12 | 2026-11-24 | Clock rule: re-time once, then flag, shapes hit by throttling or a clock drop | done `6b68cb8`, amended by D14 |
| D13 | 2026-11-24 | Run every GPU with clocks unlocked | done |
| D14 | 2026-11-24 | Warm the GPU up before timing; absolute clock floor at 65% of max; every reading counts | done |
| D15 | 2026-11-24 | Fixed seeds; check correctness on 10 inputs per config; fuzz in pytest | done `35f9211` |
| D16 | 2026-11-24 | The NVFP4 mismatch was a reference bug: compute scales with true division | done `8f39ebe` |
| D17 | 2026-11-24 | Time kernels with CUPTI kernel durations instead of CUDA events | done `e60f747` |
| D18 | 2026-11-24 | Keep 30 repetitions per config; the split-half noise guard is enough | done |
| D19 | 2026-11-26 | Occupancy follows the CUDA occupancy calculator, checked against the driver; sm_12x caps at 24 CTAs/SM | done `7dd394d` |
| D20 | 2026-11-26 | GBDT physics features gain roofline time and intensity over ridge; new `gbdt_eff` variant predicts efficiency | done `970fef8`, `903ad35` |
| D21 | 2026-11-26 | `models.evaluate()` applies D4's split-half guard: pick and oracle on half A, regret on half B | done `9ec977e` |
| D22 | 2026-11-26 | RQ2: a static config that is not ok on a test shape is counted (`n_illegal`); `static_fb` falls back; one static ranking for gate and RQ2 | done `ec3e7fd` |
| D23 | 2026-11-26 | RQ2 verdict on GroupKFold over (M, N, K) shapes; leave-one-(N, K)-out reported right under as a robustness check | done `c60eb0d`, `a6479e6` |
| D24 | 2026-11-26 | The wave model fits relative error (rows scaled by 1/y), like the GBDTs fit log time | done `598c3f8` |
| D25 | 2026-11-26 | GBDT knob features by type: numeric as is, booleans 0/1, strings categorical | done `c49a500` |
| D26 | 2026-11-26 | GEMM correctness check adds an element-wise bound; GEMM fuzz covers 6 configs and ragged shapes | done `35ce3e5` |
| D27 | 2026-11-26 | Kernels refuse strided columns and are tested on strided/misaligned views; sweep failure handling tested; lost CUDA context stops the sweep | done `7897584` |
| D28 | 2026-11-26 | A config that kills the CUDA context gets a crash row; restart runs the rest of the shape and never that config | done `7107db5` |
| D29 | 2026-11-26 | GEMM knob EVICT: L2 eviction hints (none / keep A, stream B); doubles the GEMM config space | done `26c5155` |
| D30 | 2026-11-26 | Keep small-BLOCK_K quantizer configs despite narrow scale stores; add a scale-bytes-per-row feature; layout question opened | done `5ccfc91` |
| D31 | 2026-11-26 | Review fixes: NVML handle via the device UUID, SR seed in `Backend.quantize`, `n_regs` tested against the driver, script cleanups | done `012b2e9` |
| D32 | 2026-11-26 | Sweep checks poison output buffers and cover every GEMM tile; `evaluate()` scores each (context, shape) separately | done `4c47ecc` |
| D33 | 2026-12-01 | Clean L2 flush: read a never-written buffer >= 2x L2 instead of `zero_()`; verified with Nsight Compute | done `653717e` |
| D34 | 2026-12-01 | Cooldown guard before each shape's warm-up (T_base + 5 C, 45 s cap, from a measured cooling curve); within-block clock drift logged; chunking deferred | done `653717e` |
| D35 | 2026-12-01 | Gate pools all Llama shapes per (backend, family, recipe); per-regime breakdown always reported, never decides | done `39341f6` |
| D36 | 2026-12-01 | EVICT: top-k from a pilot rejected; full cross kept (1020 GEMM configs); fixed stratified subset documented as the fallback if the quick sweep's cost exceeds the estimate by > 3x | decided; full cross is what's built |
| D37 | 2026-12-01 | Decode-size shapes M = 1, 16, 32, 64 in the Llama set of both families (gate: 40 GEMM, 20 quantizer shapes); quick runs take smallest/median/largest | done `7795fee` |
| D38 | 2026-12-01 | Sized pilot for the D34/D36 checks: o_proj M = 1 and gate_up M = 8192, MXFP4, all 1020 configs, 30 reps, cold Triton cache; decision rules fixed before the run; quarantined from the analysis | done; chunking no, compile ok, timing over the D36 limit (revisit pending) |
| D39 | 2026-12-01 | D38 revisit: user accepts ~8.4 h for the full GEMM sweep (both recipes), 10 h ceiling; full cross kept; six options to cut time logged, none built | decided |
| D40 | 2026-12-01 | One "within 5%": RQ4 uses RQ2's share criterion (>= 80% of Llama shapes within 5%) over every k in 1..64; both RQs scored on the Llama set, stress shapes on the side; rq4_verdict has 5 explicit outcomes; median is a diagnostic | done |
| D41 | 2026-12-01 | Scale layout as a measured knob (GEMM row/swz/swz_atom: 2080/2116 configs; quantizer row/swz); overnight GEMM sweep under the user's 21 h budget rule (next recipe only if time left > 1.2 x estimate); replaces D39's 10 h ceiling | built |
| D42 | 2026-12-01 | RQ5 defined (transfer across backends over common physics features; within-phase spread rho as a secondary criterion); RQ4/RQ5 count calibration shapes N_cal separately from the selection budget k; one transfer_verdict over N_cal | built |
| D43 | 2026-12-01 | Day-to-day reproducibility: fixed panel (oracle, static, 5 time quantiles x 3 quick shapes per family/recipe) re-timed on 2-3 other nights; verdict on within-run-ratio drift vs split-half noise and p90 <= 2.5% | built |
| D44 | 2026-12-02 | Overnight GEMM run killed out of RAM; kernel attribution reads raw Kineto events (bit-identical), one process per shape (fixed shape order, per-block sample order, T_base carried), OOM-tolerant launch scope | built |
| D45 | 2026-12-02 | Scale layout is a pipeline contract: row and swz are separate contexts (gate group, oracle, static, random-at-k, RQ1-RQ5); swz_atom stays a load-method knob inside swz; the swz pipeline decides the gate, row is reported; sweep unchanged | built |
| D46 | 2026-12-02 | Cooldown guard stops at the warm-idle plateau (< 1 C drop in 10 s) as well as at T_base + 5 C; records why it stopped and the fan speed | built |
| D47 | 2026-12-02 | Transfer at small N_cal: GBDT residual stays primary (decides RQ4/RQ5), ridge residual + ridge scratch reported; residuals phase-gated (applied only to test shapes in a phase the calibration covers) | built |
| D48 | 2026-12-03 | Lost-config re-time: a config that killed the CUDA context on a finished shape is timed again on another night, alone, as attempt 3; the analysis uses it in place of the lost row only (never replaces the shape's attempt) and only if its block passes the clock rule | built |
| D49 | 2026-12-07 | Driver 595.99.02 -> 595.112.07 (unattended upgrade) accepted: GEMM data stays on 595.99.02, everything after on 595.112.07; a GEMM-only repro panel (D43 rules, own folder) re-timed on the new driver before the quantizer sweeps checks for drift | decided |
| D50 | 2026-12-07 | D49 panel outcome: flag on the median ratio test alone (0.51% vs 2 x 0.14% within-run), p90 1.53% <= 2.5%, oracle unchanged in all 12 blocks; user accepts the GEMM data on 595.112.07 and starts the quantizer sweeps. Panel runner bug fixed: one CSV per block | decided |

---

## Decisions

### D1. Load NVFP4 scales as raw bytes

**In short.** The NVFP4 GEMM failed to compile on the 5060 Ti. Passing its
scale factors as plain bytes and converting them inside the kernel fixed it.

**Why.** Without NVFP4 the GEMM family would only cover MXFP4, and the plan's
recipe question (RQ3) needs both formats.

**Details.** NVFP4 uses E4M3 (8-bit float) scales, one per 16 values. Triton
loads tiles with a mask at the edges and fills the masked lanes with a default
value; it could not fill an fp8 load with the integer 0. The kernel now loads
the scales as `uint8` and bitcasts them to `float8e4nv`. The result lowers to the
native `OMMA.SF...UE4M3.4X` instruction and all GEMM tests pass.
Code: `fp4cost/kernels/gemm.py`.

**Status.** Done, `4c1740a`.

---

### D2. Keep the GEMM on Triton

**In short.** Triton's FP4 GEMM really uses the GPU's FP4 tensor cores, so we
keep it instead of switching to CUTLASS.

**Why.** The plan's day-1 risk: Triton's `dot_scaled` can silently fall back to
converting FP4 to BF16, which gives correct results at the wrong speed. A
correct result proves nothing about speed, so we had to look at the machine
code.

**Details.** `scripts/check_native_path.py` dumps PTX and SASS for both formats
(`results/asm/`). Both contain the block-scaled MMA instruction (`OMMA.SF`), so
the path is native. Still to record: the FP4 vs BF16 speed comparison from the
same script, once the clock questions (D13, D14) are settled.

**Status.** Done. The CUTLASS GEMM still comes in, but as a reference backend
(D9), not as a replacement.

---

### D3. Only the Llama shapes decide the gate

**In short.** The week-5 gate ("does config choice matter enough to continue?")
is judged only on real Llama layer shapes. The shapes built to sit on wave
boundaries are reported separately, as a stress test.

**Why.** Wave-boundary shapes are designed to make config choice matter. Letting
them vote would make the gate pass for reasons that say little about real
workloads.

**Details.** Each shape carries a `shape_source`; `shape_set()` maps `llama*` to
`llama` and everything else to `stress`. `spread_table` groups by shape set and
sets `gate_pass` only for the Llama set. The gate thresholds stay as in the
plan: median speedup >= 1.15 or p90 >= 1.5, per family and per L2 regime.
Code: `fp4cost/analysis.py`. (Grouping changed by D35: all L2 regimes pooled.)

**Status.** Done, `93f48c3`.

---

### D4. Oracle noise guard: split halves

**In short.** The "best config" for a shape is picked on half of the
measurements and its time is read from the other half, so lucky measurements
can't make the best config look better than it is.

**Why.** The oracle is the fastest of many noisy measurements. Picking and
scoring on the same numbers rewards whichever config got a lucky sample, which
inflates the spread, and the spread is what the gate measures.

**Details.** Each config's samples are split into even and odd positions
(`median_a_us`, `median_b_us`). Samples are interleaved in time, so slow drift
affects both halves equally. Both the oracle and the static default are chosen
on half A and scored on half B; the naive numbers are printed alongside.
Alternatives from the plan: re-measure the top five configs (more GPU time), or
repeated random splits (breaks the time interleaving). We kept the single
even/odd split as cheap and already tested; the noise table from the first real
sweep will show whether it is enough.

**Status.** Done, `93f48c3`; choice confirmed `bfa84d5`.

---

### D5. Success criteria fixed in code before data

**In short.** What counts as success for RQ2, RQ3 and RQ4 is written as
constants next to the gate, before any data, so we can't move the goalposts
after seeing results.

**Why.** Same reason as for the gate: a threshold chosen after seeing the data
is no longer a test.

**Details.** `RQ2_*`, `RQ3_*`, `RQ4_*` in `fp4cost/analysis.py`, with helpers
`rq2_verdict`, `rq3_table`, `rq4_verdict`. Values are the plan's: RQ2 within 5%
of the oracle at k <= 4 on >= 80% of held-out shapes; RQ3 > 5% slower on >= 20%
of shapes; RQ4 within 5% with <= half the measurements needed from scratch.

**Status.** Done, `93f48c3`.

---

### D6. RQ2's threshold comes from one constant

**In short.** The RQ2 check used a hardcoded 5% in one place; it now always
uses the `RQ2_REGRET` constant.

**Why.** A latent bug: changing the constant would have silently changed
nothing.

**Details.** `models.evaluate()` takes `within` (default `RQ2_REGRET`) and
reports `share_within` plus the threshold used. `rq2_verdict` refuses output
computed at a different threshold.

**Status.** Done, `bfa84d5`.

---

### D7. RQ3: illegal configs are a separate outcome

**In short.** RQ3 asks whether the best config for one recipe is also good for
another. If that config doesn't even compile or run under the other recipe, we
report it on its own instead of counting it as "the recipe matters", but we
keep all its numbers.

**Why.** "Illegal" and "slower" are different findings. Counting illegal configs
as "slower" would inflate RQ3. Their performance is still interesting, so it is
kept for later analysis.

**Details.** `rq3_detail` gives one row per (recipe pair, shape): the config's
time under its own recipe, the other recipe's oracle, and the best legal
fallback with its slowdown. `rq3_table` computes `share_slower` over legal shapes
only, reports `n_illegal` and `share_illegal` separately, and adds
`share_slower_fallback` for comparison. `analyze_spread.py` writes
`results/rq3_detail.csv`. An early version counted illegal configs as slower;
it was corrected the same day after clarifying the intent.

**Status.** Done, `bfa84d5`.

---

### D8. Backends behind one interface

**In short.** Kernels now come from interchangeable "backends" (Triton today,
CUDA later), measured by the same harness and checked against the same
reference.

**Why.** We want CUDA kernels in the study (D9). Doing the plumbing before any
data meant the CSV format didn't have to change after the protocol was frozen.

**Details.** `fp4cost/backends/`: a `Backend` supplies config space, launches,
grid size and compiled-kernel resources (registers, spills, shared memory,
threads). Inputs, reference and correctness checks stay in the sweep. Every CSV
row has a `backend` column; all analysis groups by backend, so configs are
never compared across backends, and the gate applies per backend.
`models.evaluate()` refuses mixed-backend data. `run_spread.py --backend`.

**Status.** Done, `df6b76a`.

---

### D9. Two CUDA backends and RQ5

**In short.** Besides Triton, the study will include CUDA kernels from two
sources: existing library kernels (CUTLASS for the GEMM, QuTLASS for the
quantizers) as the reference point, and hand-written CUDA kernels. Comparing
them adds a new research question, RQ5.

**Why.** CUDA was part of the original idea. The library kernels show what a
mature implementation reaches on sm_120. The hand-written kernels build CUDA
expertise, which is a goal in its own right.

**Details.**
- `cutlass` backend: CUTLASS's sm_120 block-scaled GEMM examples and QuTLASS's
  `fusedQuantize` / fused Hadamard kernels, with their knobs exposed. Built and
  maintained with Claude.
- `cuda` backend: designed by hand, compared in the same harness. Kept off the
  critical path: it must never delay the week-5 gate. The plan notes that
  reusing kernels saves about two weeks and that "the contribution is the
  knobs, the harness and the dataset".
- RQ5 (draft): does what we learn on one backend transfer to the others? Its
  wording and success criterion must be fixed before any CUTLASS or CUDA timing
  data.
- Earlier the same day the README said the quantizer would come first and that
  a CuTe-based quantizer would be needed. Reading the plan corrected both: GEMM
  first (D10), and QuTLASS already provides the quantizers.

**Status.** Planned; README `ccc32f3`, corrected `6b68cb8`.

---

### D10. Follow the plan's order: MXFP4 GEMM first

**In short.** The MXFP4 GEMM goes through the spread test and the models first;
the quantizers and other recipes follow.

**Why.** The plan's "deep before wide" rule: the GEMM is where config choice is
most likely to matter, and finishing one family end to end protects against
schedule slips. The quantizers are rated likely to show little spread.

**Details.** The week-5 commands in the README run MXFP4 GEMM, then NVFP4 GEMM,
then the quantizer families. The README timeline mirrors the plan's six phases
with a status per item.

**Status.** Done, `6b68cb8`.

---

### D11. HTML monitor; repo figures only from real data

**In short.** `scripts/report.py` turns the result CSVs into one web page with
charts, to follow a run at a glance. At the end of the project, accurate
figures will go into the repo.

**Why.** Tables in a terminal are hard to scan while a run is going. The page
can also be opened remotely.

**Details.** Self-contained HTML (inline SVG and CSS, no network): gate verdict,
speedup vs the gate lines, per-shape spread, legality map, noise histograms,
clocks and temperature, RQ3 and group tables. Numbers come from
`fp4cost/analysis.py`, so they match `analyze_spread.py`. `--demo` uses the
toy simulator and says so on the page. A copy is published as a private
claude.ai page for remote viewing. Figures committed to the repo must come from
real data and state their source run (GPU, clocks, date, commit).

**Status.** Done, `9d69cae`. Figure export: later.

---

### D12. Clock rule: re-time, then flag

**In short.** If the GPU slowed down while a shape was being timed, that shape
is measured again once. If it is still bad, it stays in the data, marked, and
is left out of the analysis.

**Why.** A GPU slows itself down when hot or at its power limit. A shape timed
during a slowdown looks slower than it is. This matters most for the models
(RQ2, RQ4), which learn from absolute times across shapes. The plan says to
drop runs where clocks fall below a threshold; this makes that concrete.

**Details.**
- All configs of a shape are timed together as one block, in random order.
- One NVML reading per timed sample (it was every 10th).
- A block is invalid if NVML reported power-cap, thermal or hardware-slowdown
  throttling, or the lowest SM clock fell more than 5% below the reference (the
  locked clock if given, else the run's median clock). Readings taken while the
  GPU reports idle are ignored.
- Invalid shapes are re-timed once at the end of the sweep (`attempt` 2); still
  invalid means kept, flagged, excluded from the gate, RQ3 and the models.
- Unit: the whole shape block, never single rows. Dropping one row could remove
  the true best config and distort the spread.
- Rejected: correcting times by the clock ratio. Memory-bound kernels don't
  scale with the SM clock.
- `analyze_spread.py` prints re-timed and excluded counts and repeats the gate
  without the rule as a robustness check.
- Constants `CLOCK_DROP`, `THROTTLE_BAD` in `fp4cost/analysis.py`.

**Status.** Done, `6b68cb8`. The first real sweep exposed a gap; see D14.

---

### D13. Unlocked clocks on every GPU

**In short.** All primary measurements run with the GPU's normal, unlocked
clocks, on our card and on rented ones alike.

**Why.** Rented GPUs usually can't be locked (it needs root on the host, and
rentals are typically containers). If our card were locked and the rented ones
weren't, a difference in RQ4 could come from the lock rather than the hardware.
Locking also changes what is measured: it fixes the SM clock but not the memory
clock, which shifts the balance between compute and memory and can change which
config is best. And unlocked is how these kernels run in practice.

**Details.**
- The protocol already handles unlocked clocks: random order, split halves,
  medians, and the clock rule (D12, D14).
- `--locked-clock` stays, but only for diagnostics, for example a side
  experiment measuring how much noise locking removes.
- To add: record the power limit and maximum clocks for every run, and warn if
  clocks are locked when they shouldn't be (a rented host may have set a lock or
  lowered the power limit).
- This was the project owner's call; the first draft of the protocol assumed
  locking on the 5060 Ti.

**Status.** Done. The README protocol runs unlocked; every run records the
card's maximum clocks and power limit, and `run_spread.py` warns if the power
limit is below the default. Detecting a lock directly isn't possible through
NVML on this card (the application-clock query is "Not Supported").

---

### D14. Warm-up and an absolute clock floor

**In short.** In the first quick sweep the GPU stayed at idle speed the whole
time, and the clock rule didn't notice. Two fixes: keep the GPU busy before
timing each shape, and also compare the clock against the card's maximum, not
only against the run's own median.

**Why.** Each shape spends about a minute compiling and checking configs, during
which the GPU drops to its idle power state. The timing itself then takes under
a second, which ends before the driver raises the clocks. Every sample read
about 247 MHz instead of about 2600 MHz. The rule's reference was the run's
median clock, so when the whole run is slow the median is slow too, and
nothing looks wrong.

**Details.**
- Measured on the 5060 Ti before writing the fix:
  - after 15-30 s without GPU work (compiling takes longer than that), the
    GPU drops to P8, about 217-247 MHz;
  - NVML's "idle" throttle flag stays off in P8, so ignoring "idle" readings
    never triggered;
  - with bursty load like the sweep's, it ramps to P1 (about 2770 MHz) in
    about 0.4 s, longer than a small shape's whole timing (0.1-0.3 s);
  - under a minute of heavy load the clock drifts from 2602 to 2512 MHz while
    the card warms from 56 to 73 C and sits at its 180 W power limit, and NVML
    reports no throttle reason at all. Only the clock values show the drift.
- Warm-up: before timing a shape, its kernels run (with the L2 flush) for at
  least 1 s and until NVML reports P0-P2 and a clock above the floor, capped
  at 10 s. The time spent is recorded (`warmup_s`), as is the highest P-state
  seen during timing (`block_pstate_max`).
- Absolute floor: a block is also invalid if its lowest clock is below
  `CLOCK_FLOOR` x the card's maximum SM clock from NVML.
- The floor's value, **65% of NVML's maximum SM clock** (2008 MHz on the
  5060 Ti):
  - 80% was proposed first. NVML's "maximum" is 3090 MHz, well above what the
    card sustains: hot under full load it runs at 2512 MHz, 81% of that
    maximum. An 80% floor (2472 MHz) would flag normal operation after a few
    more degrees.
  - 50% (1545 MHz) was then proposed: far from idle (about 230 MHz) and from
    normal (2500-2770 MHz). 65% was chosen instead: it also catches a GPU stuck
    partway up its ramp (an intermediate state around 1.5-2 GHz) and still
    leaves about 500 MHz of margin to the hot sustained clock. The cost: a card
    that legitimately runs below about 2 GHz (say, a rented host with a much
    lower power limit) gets all its shapes flagged. That shows up loudly
    (everything re-timed and excluded, plus the power-limit warning), and is
    then decided explicitly.
  - No standard threshold exists in the literature. The closest precedent is
    NVIDIA's nvbench, whose `--throttle-threshold` defaults to 75% of "the
    device's default clock rate". On this card CUDA's default clock rate
    (`cudaDevAttrClockRate`) is 2602 MHz, so nvbench's default would be
    1951 MHz, close to our 2008 MHz. We don't use that attribute because newer
    CUDA versions deprecate it; NVML's maximum clock is not deprecated.
  - The two tests split the work: the floor asks "was the GPU in the right
    power state?", the 5% test asks "did it hold its speed?" against the run's
    own median, which adapts to each card.
- Every NVML reading counts. The first version of the clock rule ignored
  readings flagged "idle". That flag never appears on this card: the desktop
  (GNOME, Xwayland) runs on the GPU, so from the driver's view it is never idle,
  and dropping to P8 under light load is a power-state choice, not a "limiter",
  so no throttle reason is reported either. NVML's documentation also says the
  idle reason may be removed in later releases. On a headless rented GPU, the
  flag could appear during timing and the rule would have ignored exactly the
  readings showing the GPU running slow. Removed; the P-state (warm-up) and the
  clock floor cover the real idle case.
- Side observation: many medians were exact multiples of 1.024 us with zero
  spread, a sign of coarse timer resolution at idle clocks. To revisit once
  clocks are right (CUDA graphs for small shapes, per the README caveat).
- Allowed as a change to a pre-registered rule because no week-5 data exists.
- Validated: the quick sweep re-run after 40 s of idle (P8) timed every shape
  in P1 at 2745-2760 MHz, with 1.0 s of warm-up each (the first run: 247 MHz).

**Status.** Done. `de6cb64` (warm-up, floor, NVML limits), then the 65% value and
the removal of the idle exclusion in the commit right after it.

---

### D15. Fixed seeds, 10 correctness inputs, fuzzing

**In short.** Every input is now generated from a known seed so any failure can
be reproduced. Each config is checked for correctness on 10 different inputs,
some random and some deliberately tricky, but timed on just one. Heavy fuzzing
moves to the test suite.

**Why.** In the quick sweep, all NVFP4 configs failed the exact-match check on
one shape, and 4 fresh tries could not reproduce it, because the sweep didn't
keep its random input. Checking more inputs catches rare cases; fixed seeds
make them reproducible. Timing on 10 inputs would be pointless: a kernel's speed
barely depends on the values it processes.

**Details.**
- Seeds are derived from (shape, recipe, index), so reruns see the same inputs.
- 10 correctness seeds per config: 6 random, 4 adversarial (round-to-nearest
  ties, scales on E4M3 rounding boundaries, zero and constant blocks, outliers,
  values near saturation and near zero, negative zero). Timing uses seed 0.
- A failure on any seed marks the config `wrong`, records the seed, and saves
  the input to `results/failures/`.
- Cost, measured: on an 8192x4096 shape with 20 configs, already compiled,
  0.3 s with 1 input and 4.4 s with 10, mostly generating inputs on the CPU
  (kept on the CPU so every machine gets identical inputs). Over a full config
  space this is roughly +10-15 s per shape, against about a minute of compiling.
- A pytest fuzz test runs thousands of seeds on small shapes, without timing.
- A mismatch means the kernel and `reference.py` disagree, not that the kernel
  is wrong: debugging checks both against the format spec.

**Status.** Done, `35f9211`. Code:
`fp4cost/inputs.py`, pass 1 of `fp4cost/harness/sweep.py`, `tests/test_fuzz.py`.
1000 seeds x 5 round-to-nearest recipes x 3 configs pass bit-exact. The NVFP4
mismatch that motivated it was solved separately (D16).

---

### D16. The NVFP4 mismatch was a bug in the reference

**In short.** When NVFP4 configs disagreed with the reference, the kernel was
right and our reference was wrong. The reference now does a true division, and
the two agree on every input we tried.

**Why it matters.** The reference is the ground truth every kernel, on every
backend, is checked against. A wrong reference would have marked correct
kernels as broken (and could have hidden broken ones), and it behaved
differently on CPU and GPU, so the CPU tests could never catch it.

**Details.**
- Each NVFP4 block's scale is `amax / 6 * global_scale`, rounded to E4M3.
- On the GPU, PyTorch computes `tensor / 6` as `tensor * (1/6)`. That is
  not correctly rounded: it can be off by one step in the last bit.
- bf16 inputs have few distinct values, so that last bit often sits right on
  an E4M3 rounding tie. Example from the failing input: `27.625 / 6 * 2688/91`
  is exactly 136, halfway between the E4M3 values 128 and 144. True division
  keeps 136.0, and ties round to even, giving 128 (the kernel). The reciprocal
  gives 136.00002 and rounds up to 144 (the reference).
- How it was found: brute force over seeds with the sweep's exact setup
  reproduced it (3 failures in 76 seeds). The failing scales were all just
  above a tie. A standalone probe showed Triton's FP32 to E4M3 conversion is a
  single correct rounding, which pointed back at the reference.
- Fix: `reference.div_rn` divides by a tensor, which PyTorch does with IEEE
  division on every device. Used for the block scale and the global scale.
- Verified: 0 failures in 200 seeds, with and without Hadamard. Regression
  tests: the exact tie case on CPU and GPU, and the reference bit-for-bit equal
  on CPU and GPU for three recipes. Both tests fail on the old reference.
- Lesson: "the kernel and the reference disagree" does not tell you which one
  is wrong (D15's last point). And the reference must be device-independent,
  which is now tested.

**Status.** Done, `8f39ebe`.

---

### D17. Time kernels with CUPTI

**In short.** The harness now asks the GPU how long each kernel actually ran,
instead of timing the gap between two markers placed around the call. The old
way added a few microseconds of overhead to every measurement and rounded to
about a microsecond, which hid differences between configs.

**Why.** The spread between configs is what the gate measures. For small
kernels, CUDA events measured mostly overhead: 10.24 us for a quantizer kernel
that CUPTI times at 4.78 us. That overhead is about the same for every config,
so it squeezes every ratio toward 1 and biases the gate toward "fail". In the
second quick sweep 78% of the medians sat exactly on a 1.024 us grid.

**Details.**
- CUPTI is NVIDIA's profiling interface; it records each kernel's start and
  end on the GPU (about 32 ns resolution). We use it through `torch.profiler`.
- Each sample runs inside a named profiler range. PyTorch links ranges only to
  kernels launched through its own operators, and Triton's launcher (like C++
  extensions, so CUTLASS and hand-written CUDA too) bypasses that. So kernels
  are assigned by time: a kernel belongs to the sample whose window on the GPU
  timeline contains its start. A sample's time is the sum of its kernels'
  durations: execution only, no launch overhead. That works for any backend,
  including ones that launch several kernels per call.
- What we measure changed: kernel execution only. Launch costs are real, but
  they are about the same for every config, so they don't belong in a config
  study; the week-12 end-to-end check covers them.
- Found along the way: the wrappers launched extra kernels inside every timed
  call. The MXFP4 quantizer created a dummy `torch.ones(1)`, and the NVFP4
  GEMM recomputed `alpha = 1 / (gs_a * gs_b)`. The second one would have biased
  the MXFP4-vs-NVFP4 comparison (RQ3). Both removed: a cached dummy tensor, and
  `alpha` precomputed once per input by the harness. Each row records
  `kernels_per_call`, which must be 1 for Triton.
- CUDA events are still recorded for every sample (`median_event_us`), and
  `--timer events` is a fallback. The `timer` column says which one produced
  `median_us`.
- Validation (one shape each, 12 configs): exactly one kernel per call; CUPTI
  4.66-5.47 us for the six fastest quantizer configs, which events all timed at
  exactly 8.192 us; best-to-worst spread 2.76x with CUPTI vs 2.00x with events
  (quantizer), 2.64x vs 2.43x (NVFP4 GEMM); no medians on the 1 us grid.

**Status.** Done, `e60f747`.

---

### D18. Keep 30 repetitions per config

**In short.** We measured how precise the timings are with 5 to 60 repetitions
per config. With the default of 30, a config's median is within about 1% of
its true value, and picking the fastest config by those medians costs at most
1.7%. Doubling to 60 would not change any conclusion, so 30 stays.

**Why.** The number of repetitions sets the sweep's precision and length. It
had to be checked against the effects we care about (15% for the gate, 5% for
RQ2) before week 5.

**Details.**
- `scripts/reps_study.py`: 5 shapes (MXFP4 quantizer M = 128, 512, 4096 with
  K = 4096; MXFP4 GEMM 128x4096x4096 and 2048x4096x4096), 16 random legal
  configs each, 120 samples per config under the real harness conditions
  (correctness check, warm-up, L2 flush, random order, CUPTI). The median of
  all 120 is the reference; each config's samples are cut into consecutive
  chunks of R, as if the run had used R reps.
- At R = 30:
  - median error (chunk median vs reference): 0.66-0.93% for the small
    quantizer shapes, 0.20% for the large one, 0.03-0.24% for the GEMMs;
  - selection regret (true time of the config picked from one chunk vs the
    true best): mean 0-0.44%, worst 1.74% (the smallest quantizer shape, where
    several configs are nearly tied);
  - oracle optimism (how much faster the naive best looks than the true best):
    at most 0.26%.
- Even R = 10 keeps median errors under 1.8% and the worst regret at 1.74%.
  R = 60 halves the median error but costs twice the timing time, and the
  errors are already far below 5%.
- Timing cost per shape at R = 30 over the whole config space: about 4-5 s for
  the quantizers, 11-20 s for the GEMMs, against about a minute of compiling.
- This also answers an open question: the naive oracle is only 0.26% too
  optimistic at R = 30, so the split-half guard has little to correct. It
  stays as cheap insurance.
- Limits: noise within one run only. Day-to-day variation (another
  temperature, another boot) is not measured yet; repeating a few shapes on
  another day would cover it. Per-sample noise is higher (relative IQR 5-6%
  on small kernels), but the median of 30 averages most of it away.

**Status.** Done. `--reps 30` (the default) is kept; `--quick` keeps 10.

---

### D19. Occupancy follows the CUDA occupancy calculator

**In short.** The estimate of how many CTAs fit on one SM now uses the same
rules as NVIDIA's occupancy calculator, and a test compares it with the
driver's own answer on real compiled kernels. The old formula slightly
overestimated occupancy, and it allowed 32 CTAs per SM where sm_120 allows 24.

**Why.** Occupancy feeds the wave features (`slots`, `waves`, `tail_util`)
used by `gbdt_phys` and the wave model, so an error in it moves those
features. Raised in code review: registers are allocated per warp, not per
CTA.

**Details.**
- Ported from `cudaOccMaxBlocksPerSMRegsLimit` and
  `cudaOccMaxBlocksPerSMSmemLimit` in `cuda_occupancy.h` (CUDA 13):
  - registers go to warps in 256-register units, i.e. registers per thread
    are effectively rounded up to a multiple of 8. The old code rounded the
    whole CTA, which undercounts whenever `n_regs` is not a multiple of 8;
  - each of the 4 SM sub-partitions owns a quarter of the register file and
    is filled separately, so the floor is taken per sub-partition (up to 3
    warps fewer than flooring over the whole SM);
  - a CTA cannot launch if it needs more than 65,536 registers, if it would
    with its warp count rounded up to a multiple of 4 (the hardware's check),
    or above 256 registers per thread;
  - shared memory per CTA is rounded up to 128 bytes after the 1 KB
    reservation.
- `MAX_CTAS_PER_SM` for sm_120/121 was 32, citing the programming guide; the
  header and the driver both say 24. This was the larger error: every 1-warp
  quantizer config was affected.
- Validation: `tests/test_occupancy.py` checks `ctas_per_sm` against
  `cuOccupancyMaxActiveBlocksPerMultiprocessor` on 6 quantizer and 5 GEMM
  kernels (GEMMs cover the shared-memory limit), plus hand-worked edge
  cases. A one-off run over all 185 NVFP4 quantizer configs had 10
  mismatches before the CTA cap fix, all 1-warp configs (32 vs 24).
- On the quick-sweep CSV's 36 distinct (warps, registers) pairs, the register
  rules alone lowered 4 by one CTA (all from the per-sub-partition floor);
  the cap lowered every 1-warp config to 24.
- This is theoretical occupancy. Achieved occupancy in Nsight is still a
  separate check (README, weeks 3-4).

**Status.** Done, `7dd394d`. The derived columns in
`results/triton_quant_nvidia_geforce_rtx_5060_ti_quick.csv` were computed
with the old formula; the next sweep replaces them.

---

### D20. Roofline features for GBDT, and an efficiency-target variant

**In short.** `gbdt_phys` now also sees each shape's roofline time and its
arithmetic intensity relative to the GPU's ridge point. A new method,
`gbdt_eff`, uses the same features but predicts how far a kernel is from its
roofline instead of its raw time. Both are in the RQ2 comparison from the
first real GEMM data on.

**Why.** Raised in code review. Trees split on one column at a time, so a
rescaling of an existing column adds nothing, but a ratio (flops / bytes) or a
maximum (the roofline) of two columns is new information that trees can only
approximate with many splits. Intensity says whether a shape is memory- or
compute-bound, which is what decides which configs win. Separately, trees
cannot extrapolate: a shape larger than anything in training lands in a
boundary leaf. Predicting `log(latency / roofline)` lets the analytic formula
carry the scale and leaves the trees only the efficiency, which stays in a
narrow range across sizes.

**Details.**
- `models.roofline_features`: `log2_roofline_us` = log2 max(bytes / DRAM
  bandwidth, flops / FP4 peak), and `log2_ai_over_ridge` = log2 of (flops /
  bytes) / (peak / bandwidth), dimensionless: < 0 memory-bound, > 0
  compute-bound. Quantizers (flops = 0) get only the roofline time, which is
  then bytes / bandwidth and adds nothing over `log2_bytes`.
- Peaks are spec-sheet values in `features.DEVICE_PEAKS`, keyed by the `gpu`
  column (5060 Ti: 448 GB/s, 380 TFLOPS dense FP4). On one GPU they only shift
  the features by a constant, which trees ignore; they matter when GPUs are
  pooled (RQ4). The roofline uses DRAM bandwidth even for shapes that fit in
  L2, so it is a loose bound there.
- `GBDT(target="eff")` fits `log(median_us) - log(roofline_us)` and adds the
  roofline back at prediction. The roofline is the same for every config of a
  shape, so this changes what the trees learn, not how a perfect model would
  rank. `gbdt_phys` keeps predicting log time, so the original ablation
  (`gbdt` vs `gbdt_phys`) still answers RQ2; `gbdt_eff` is an extra method,
  not a replacement. No threshold or criterion changes.
- Synthetic GEMM sweep, 3 seeds (the generator has a max(compute, memory)
  structure, so it favours the efficiency target by construction; real data
  decides):

  | method | CV regret k=1 | CV regret k=4 | extrapolation regret k=1 | k=4 | extrapolation abs. log error |
  |---|---|---|---|---|---|
  | gbdt | 7.3% | 3.8% | 4.2% | 0.9% | 1.84 |
  | gbdt_phys, before D20 | 7.0% | 2.0% | | | |
  | gbdt_phys | 6.4% | 2.4% | 28.4% | 11.5% | 1.61 |
  | gbdt_eff | 3.9% | 0.6% | 11.3% | 5.0% | 0.10 |

  CV is leave-shapes-out (`evaluate`). Extrapolation trains on the shapes
  with below-median flops and tests on the rest. The new features alone are
  within noise. `gbdt_eff` is clearly best under CV and predicts absolute
  times far better when extrapolating, but plain `gbdt` ranks best there: its
  ranking rests on config columns alone, while out-of-range wave and size
  features send `gbdt_phys` and `gbdt_eff` into the wrong leaves. Worth
  watching on real data; an extrapolation split may deserve a place in the
  RQ2 report.

**Status.** Done: features in `970fef8`; `gbdt_eff` in `903ad35`. The table
above predates D21 (no split-half guard in `evaluate()`).

---

### D21. The RQ2 evaluation uses the split-half guard

**In short.** `models.evaluate()` now follows D4 like the rest of the
analysis: the best config for a shape, and each method's pick among the
configs it measured, are chosen on one half of the samples and scored on the
other half.

**Why.** Raised in code review. `analysis.py` (gate, RQ3) used the halves, but
`evaluate()` chose the oracle and computed regret on the same `median_us`, so
the two parts of the analysis were inconsistent, and RQ2's regret carried the
oracle's winner's curse. D18 measured that bias at 0.26% for 30 reps, small
next to the 5% threshold, but consistency is the point: every number that
compares a chosen config with the oracle is computed the same way.

**Details.**
- `picked_regret(t_sel, t_score, measured)`: keep the fastest measured config
  by half A, read its time on half B, divide by the half-B time of the config
  that is fastest on half A. Used by every method, static and random included.
  Without halves in the data it falls back to `median_us` for both, and
  `evaluate()` reports `noise_guarded` either way, as `spread_table` does.
- Regret can come out slightly negative (a method's pick beats the oracle's
  on half B). It is kept: clipping at 0 would bias regret upward.
- The guard also charges each method for its own measurement noise: with
  k > 1, a lucky half A can make it keep a config that is slower on half B.
  That cost is real for an autotuner and belongs in the score.
- Unchanged: models train on `median_us` (training shapes never include the
  held-out shape, so no selection bias reaches the score); Kendall's tau uses
  `median_us` (no winner is picked).
- The synthetic sweep now writes split-half medians (3% noise per half, about
  2-3x the real per-half noise). Over 3 seeds, guarded vs naive mean regret
  at k=1: gbdt 5.9% vs 7.5%, gbdt_phys 4.1% vs 6.1%, gbdt_eff 2.4% vs 4.3%,
  static 4.5% vs 6.5%. share_within moves both ways (up at k=1, down at k=4
  for most methods). The extra noise draws also changed the toy data, so
  these numbers are not directly comparable with D20's table.

**Status.** Done, `9ec977e`.

---

### D22. RQ2: illegal static configs are counted, with a fallback

**In short.** When the static default from the training shapes does not run
on a held-out shape, `evaluate()` now says so in its own columns instead of
leaving it to show up only as a missed shape. A second baseline, `static_fb`,
falls back to the next config in the training ranking. The gate and RQ2 now
pick the static default with the same code.

**Why.** Raised in code review. Such a shape gave static a NaN regret:
`share_within` counted it as a miss, while `regret_mean`, `regret_median` and
`regret_p90` silently skipped it, so the two views of static disagreed and
neither said why. It is the same distinction as D7 for RQ3: "illegal" and
"slow" are different findings. Also, `models.best_static` fell back to
averaging over all configs when none was legal on every training shape, so a
config that only ran on small shapes could win; the gate
(`analysis._static_default`) instead restricts to the most widely legal
configs.

**Details.**
- `evaluate()` reports `n_shapes`, `n_illegal`, `share_illegal` per (method,
  k). Illegal here means the config is not `ok` on that shape (illegal
  launch, compile error, or failed correctness check). Only `static` can be
  affected: the learned methods and `random` choose among the shape's ok rows,
  i.e. they get legality for free. That asymmetry is worth stating in the
  write-up.
- `share_within` keeps counting an illegal shape as a miss, over all shapes,
  so the RQ2 criterion's meaning is unchanged. The regret columns cover the
  shapes with a pick.
- `static_fb`: the static default, or, where it is not ok, the first config
  down the training ranking that is (like RQ3's `fallback_config`). This is
  what a deployed static default with a fallback list would do.
- `analysis.static_ranking`: most shapes legal first, then lowest geo-mean
  time/oracle where legal. `_static_default` (gate) takes its first entry,
  which gives the same choice as before; `models.static_order` uses the same
  function. A config legal on 99% of training shapes still loses to one legal
  on all of them, by design: a static default has to run everywhere it was
  seen.

**Status.** Done, `ec3e7fd`.

---

### D23. Which held-out shapes decide RQ2

**In short.** RQ2's verdict is computed with cross-validation over whole
shapes (M, N, K), as before. Every evaluation now also runs a harder split
that holds out a whole layer (all M of one N, K) and prints its table right
under the first one. That second table is a robustness check: it is always
reported but never changes the verdict.

**Why.** D5 fixed the RQ2 thresholds but not what "held-out shape" means.
Raised in code review: the Llama projections share N and K across six M
values, so with a split by shape the model usually trained on the same layer
at a neighbouring M, which is easy interpolation for trees. Both questions are
legitimate. In deployment N and K come from the weights and are known ahead of
time while M varies at run time, so "new batch size for a known layer" is the
realistic case, and the shape split also covers the wave-boundary shapes as
new shapes. "A layer never seen" is the harder claim and says how far the
models generalise. Chosen by the user before any week-5 data: the shape split
decides, the projection split is reported.

**Details.**
- `analysis.RQ2_SPLIT = "shape"`, `RQ2_ROBUSTNESS_SPLIT = "projection"`, next
  to the other RQ2 constants.
- `models.cv_groups`: `"shape"` groups by (M, N, K) and uses GroupKFold with
  `folds` (5); `"projection"` groups by (N, K) (by K for the quantizers) and
  leaves one group out at a time, which is GroupKFold with one fold per
  group. That keeps each Llama projection alone in its fold instead of
  pairing two of them. Wave-boundary shapes with the same (N, K) as a Llama
  projection are held out with it.
- `evaluate()` runs both splits and returns one table with `split` and `role`
  (`primary` first, then `robustness`), and prints both (`verbose=True`).
  `per_shape=True` returns per-shape records with split and CV group, for a
  per-projection breakdown. A robustness split with fewer than 2 groups is
  skipped with a note.
- `rq2_verdict` uses only the `RQ2_SPLIT` rows, refuses output without them,
  and adds `best_share_within_projection` as a reference column.
- What to expect from the projection split on our shapes: `o_proj` and `qkv`
  are only new combinations (N = 4096 and K = 4096 appear elsewhere), but
  `gate_up` (N = 28672, 4.7x any other N) and `down` (K = 14336, beyond every
  other K) are extrapolation, where trees do worst (D20). Read it per
  projection, not only as an average. For the quantizers, whose shapes have
  only two K values, the projection split degenerates to 2 folds; there a
  split by size (train small M, test large M) is the meaningful hard test,
  not yet built.
- Toy data (3 seeds, k = 1, mean regret, shape vs projection split):
  gbdt_eff 2.4% vs 4.5%, gbdt_phys 4.1% vs 5.8%, gbdt 5.9% vs 5.8%. Per
  projection, gbdt_phys reached 17% on `gate_up` and 12% on `down`.

**Status.** Done. Split option in `c60eb0d`; both splits, verdict rule and
printing in `a6479e6`.

---

### D24. The wave model fits relative error

**In short.** The wave model's least-squares fit now measures each shape's
error relative to its time, so a 1 us miss on a 5 us kernel counts as much as
a 400 us miss on a 2 ms kernel. Before, the largest shapes decided the fit and
the model was nearly blind on small ones.

**Why.** Raised in code review. The GBDTs fit log time, i.e. relative error,
which matches regret (a ratio). The wave model fit linear time: with
latencies spanning 5 us to 2 ms (28 us to 29 ms on the toy data), the
residuals of big shapes are hundreds of times larger and dominate the squared
error. A baseline that is weak for a fixable reason makes the comparison in
RQ2 look better for the other methods than it should.

**Details.**
- `models.rel_lstsq`: scale each row of the design matrix and the target by
  1/y and solve ordinary least squares; this minimises sum(((pred - y) / y)^2).
  In weighted-least-squares terms the weights are 1/y^2 (weights 1/y would
  minimise sum(r^2 / y), a halfway point). The model stays linear in its
  coefficients, so no change to its form or to `predict`.
- Weighting by the measured y gives a little more weight to points that came
  out fast by chance. A second pass weighted by the fitted values instead
  gave identical results on the toy data, so the simple version is kept.
- Toy GEMM sweep, 3 seeds, k = 1:

  | | before | after |
  |---|---|---|
  | shape split: mean regret | 7.9% | 0.6% |
  | shape split: share within 5% | 66.7% | 79.6% |
  | projection split: mean regret | 7.2% | 1.0% |
  | Kendall tau | 0.80 | 0.90 |
  | tau, smaller half of the shapes | 0.73 | 0.89 |

  The toy generator is close to linear in waves per config, which favours
  this model; on real data the gain should be smaller, but the reason for it
  (regret is relative) holds regardless.
- Still a simplified wave-linear model, not WaveTune's piecewise bilinear
  formulation (README caveat). The relative-error fit should carry over when
  that is built.

**Status.** Done, `598c3f8`; the weight conventions per library are in
`rel_lstsq`'s docstring (`06c2b99`).

---

### D25. Knob features by type

**In short.** The GBDTs used to take log2 of every config knob. That is
harmless for the current knobs (all ordinal numbers), but it erased boolean
knobs and would crash on named ones. Knobs are now encoded by type, and
non-numeric ones are passed to the trees as categories.

**Why.** Raised in code review, ahead of the planned knobs: persistent
scheduling (boolean), split-K (may include 0 or 1), and the CUTLASS backend's
schedule and tile names (strings, no order). Treating a non-ordinal knob as a
number invents an order that the trees then split on.

**Details.**
- The old encoding was `log2(clip(x, 1))`: True, False, 0 and 1 all became
  0, so a boolean knob was invisible; strings failed in `astype(float)`.
- `base_features` now: numeric knobs pass through unchanged (trees only see
  the order, so log2 never mattered for them); booleans become 0/1; anything
  else becomes a pandas categorical. `HistGradientBoostingRegressor` gets
  `categorical_features="from_dtype"`. Shape columns keep log2.
- Checked in sklearn 1.9.1: categories are matched by value between fit and
  predict even when the test fold has a different category list, and an
  unseen value is treated as missing instead of failing.
- An integer-coded knob without an order (an algorithm id) has to be stored
  as a string to be treated as a category; dtype is the only signal.
- On the current knobs the evaluation is identical to before (checked on
  the toy sweep: same regret, share and tau for every method).

**Status.** Done, `c49a500`.

---

### D26. Element-wise GEMM check and a wider GEMM fuzz

**In short.** The GEMM fuzz test used one config (the smallest, no swizzle,
2 stages) on one shape that every tile divides, so masking and addressing
code never ran. It now covers six configs on three shapes, including shapes
with partial tiles. Doing that exposed a weakness in the correctness check
itself: it compared whole matrices by norm, which can hide a whole wrong
tile. The check now also bounds every element.

**Why.** Raised in code review: masking and addressing bugs show up with
swizzling, deeper pipelines, asymmetric tiles and shapes that are not tile
multiples. None of the sweep shapes exercise the M/N masks either (all are
multiples of 128). Then: `check_gemm` required ||C - ref|| / ||ref|| < 1%.
In the sweep's check (256 rows x N, N up to 28672), one 16x32 output tile
left as zeros gave 0.89% and passed. The sweep could have timed a broken
kernel as correct, which CLAUDE.md's first rule exists to prevent.

**Details.**
- Fuzz (`tests/test_fuzz.py`): configs `m16_n32_k64_g1_w4_s2` (old one),
  `m64_n128_k128_g8_w4_s3` (M < N, swizzle, 3 stages),
  `m128_n64_k256_g8_w8_s3` (M > N, deep K), `m64_n32_k256_g8_w4_s4`
  (4 stages), `m32_n256_k64_g8_w8_s3` (wide N), and the default; shapes
  (64, 64, 512), (200, 136, 768) (M and N tails; 13 tile rows with
  BLOCK_M = 16 gives a partial GROUP_M = 8 group) and (13, 300, 512) (M
  below every BLOCK_M). Both formats, every input kind at least once. The
  output is pre-filled with NaN so an unwritten tile cannot pass. All pass:
  no masking bug found.
- K must be a multiple of BLOCK_K by design (the K loop has no mask); a test
  checks that the wrapper keeps refusing other K.
- `check_gemm(c, ref, abs_rows, k)`: besides the norm, every element must
  satisfy |C - ref| <= 2^-7 |ref| + K 2^-22 (|A| @ |B|^T). FP4 products and
  block scales are exact in FP32, so a correct kernel's error is FP32
  accumulation (<= K 2^-24 |A||B|) plus BF16 rounding (<= 2^-8 |ref|); the
  bound gives 4x and 2x margin. The sweep computes |A| @ |B|^T once per
  shape next to the reference (in place, so no extra FP64 copy of B).
- Validation (`scripts/check_gemm_bound.py`, run before the margin change): 40 random configs
  x 4 Llama projections (M = 128, K up to 14336) x 3 input kinds (randn,
  ties, special) x 2 formats = 960 checks of correct kernels, 0 failures;
  worst element at 0.80x of the 2^-8 version of the bound (BF16 rounding
  of values just above a power of two), hence the 2x margin on that term.
- A unit test checks that the norm check alone passes one unwritten tile in
  a 256 x 28672 output while the element-wise bound fails it, and that a
  single sign flip and a NaN fail.

**Status.** Done, `35ce3e5`.

---

### D27. Strided inputs, and failures in the sweep

**In short.** The kernels now refuse inputs whose columns are not contiguous,
which they would have handled wrongly without any error, and are tested on
padded and misaligned inputs, which they handle correctly. The sweep's
handling of failing configs is now tested, and a failure that breaks the GPU
context stops the sweep with a clear message instead of a raw traceback.

**Why.** Raised in code review. The harness only passes contiguous tensors,
but a real caller may pass a column slice of a fused buffer (padded row
stride, base pointer off the 16-byte alignment Triton specialises on). And
the sweep must record failing configs and keep going; that path had no
test.

**Details.**
- The GEMM kernel adds column offsets without a stride, so packed operands,
  scales and output must have `stride(1) == 1`; the wrapper now asserts it
  (the quantizer already did for its input and now does for its outputs).
  Row strides are supported and passed to the kernels.
- `tests/test_strides.py`: quantizer and GEMM, both formats, three layouts
  (padded rows; odd row stride with the base 1 element off; 13 extra columns
  with offset 5), several configs, M and N tails. Quantizer bit-exact; GEMM
  within the D26 bound, and the output's padding columns stay NaN (nothing
  written outside the view). All pass: no kernel change needed.
- Sweep (`tests/test_backends.py`): a backend raising an assertion, Triton's
  `OutOfResources`, `torch.cuda.OutOfMemoryError` and a plain runtime error
  on four configs gives `not_applicable`, `compile_error`, `runtime_error`,
  `runtime_error` rows with the exception in `detail`, never timed; the
  healthy config is timed on both shapes and the sweep finishes.
- Device OOM now also empties the allocator cache before continuing; it stays
  a `runtime_error` (kernels allocate nothing, so it means the GPU is short
  of memory, not that the config is illegal; the detail says so).
- Errors like an illegal memory access are sticky: every later CUDA call
  fails. Before, the handler's own synchronize raised again and the sweep
  died with a traceback. Now, after any runtime error, `_cuda_alive()`
  checks the context; if it is dead the sweep raises `CudaContextLost`
  naming the config and shape. Finished shapes are already in the CSV.
- On restart the sweep would have run the crashing config again; resolved by
  D28.

**Status.** Done, `7897584`.

---

### D28. Resuming after a config kills the CUDA context

**In short.** When a config breaks the GPU context, the sweep writes one row
for that config (status `runtime_error`, detail starting `CUDA context lost`)
and stops. On restart it finishes the shape without that config. The CSV
stays the only record: one row per (shape, config), and no rows for configs
that have not run yet.

**Why.** After D27 the sweep stopped cleanly but recorded nothing, so a
restart ran the same shape and the same config and crashed again. Chosen by
the user over a separate crash file: a single source of truth, and no
placeholder rows for configs that were never tested.

**Details.**
- `CONTEXT_LOST` in `harness/sweep.py` is the detail prefix that marks crash
  rows. The row has the shape, config, device and attempt columns; timing
  and clock columns are empty.
- `_done_shapes` returns `(done, crashed)`: a shape is done once it has any
  row that is not a crash row; `crashed` lists, per shape, the configs that
  killed the context. They are skipped on that shape in both the first pass
  and the clock-rule re-time. If another config crashes on restart, it gets
  its own crash row, so every restart makes progress.
- Crash rows have no clock data, and the clock rule judged each shape by its
  first row, so a crash row written before the shape's timed rows would have
  let a throttled shape through. `clock_filter` now prefers timed rows as the
  shape's clock block, and only timed rows decide the shape's latest attempt
  (a crash during a re-time cannot hide the first attempt's timings).
- Tests: crash, then restart (remaining configs run, the crashing one is not
  retried, one row per config), two crashing configs over three runs, and
  the clock rule with crash rows in both positions.

**Status.** Done, `7107db5`.

---

### D29. L2 eviction hints as a GEMM knob

**In short.** The GEMM can now tell the L2 cache to keep the activations (A)
and drop the weights (B) first. Whether that helps depends on the shape, so it
is a config knob (`EVICT`), not a fixed choice, and the sweep decides.

**Why.** Raised in code review: with small M, streaming the weights through
L2 could evict the activations that every CTA reuses. Measured before
deciding (Nsight Compute counters, `gate_up`: N = 28672, K = 4096, weights
~62 MB vs 32 MB of L2; tile 128x128x128, 3 stages, GROUP_M 8):

| | DRAM read | L2 hit | time under ncu |
|---|---|---|---|
| M = 128, no hints | 62.8 MB | 46.2% | 266 us |
| M = 128, A evict_last, B evict_first | 62.7 MB | 46.3% | 254 us |
| M = 2048, no hints | 129.3 MB | 88.4% | 2.73 ms |
| M = 2048, A evict_last, B evict_first | 143.6 MB | 87.8% | 2.78 ms |

At M = 128 DRAM traffic is already the compulsory minimum (B once plus A,
62.7 MB): A is small and hot, and one wave streams ~18 MB of B, less than the
L2, so A survives without help. The 4% time difference is one profiled run
(ncu locks clocks and flushes caches) and does not come from DRAM traffic;
the harness will measure it. At M = 2048 each B tile is reused by 16
M-tiles in two GROUP_M groups, and evict_first drops B before the second
group: 11% more DRAM reads. The sign flips with M, which is the kind of
shape dependence the project studies.

**Details.**
- `GemmConfig.EVICT` in {"none", "a_last_b_first"}; `EVICT_POLICIES` maps it
  to `tl.load(eviction_policy=...)` for A and its scales and for B and its
  scales. Triton emits `createpolicy.fractional.L2::evict_first/last` with
  `L2::cache_hint`, also on the pipelined `cp.async` path
  (`tests/test_kernels.py` checks the PTX for 1 and 3 stages). About half
  of the L2 read sectors carried evict_first in the measurement, so the
  hardware receives it.
- Keys are unchanged for `EVICT="none"`; hinted configs get `_ealb`. The
  knob is a string, so the GBDT treats it as categorical (D25). The CSV gains
  `cfg_EVICT`; no GEMM results file existed yet, so nothing needs migrating.
- The GEMM config space doubles (510 -> 1020): full sweeps compile twice as
  much, or `--max-configs` samples it.
- `scripts/probe_evict.py` reproduces the measurement under ncu. The fuzz
  test includes a hinted config; correctness is unaffected.
- Two tests that made a config "fastest" by halving its time broke when the
  space changed (the drawn config was more than 2x slower); they now set it to
  half the shape's fastest time.

**Status.** Done, `26c5155`.

---

### D30. Narrow scale stores: keep the configs, add a feature

**In short.** Quantizer configs with a small BLOCK_K write their block scales
one or two bytes per row at a time, which is inefficient. We keep them in the
config space so the sweep measures how much it costs, give the models a
feature for it, and record that the real cause is the scale layout, a
decision to take before the CUTLASS backend.

**Why.** Raised in code review: at BLOCK_K = 32 and BLOCK_M = 64 (MXFP4),
a CTA loads 64 B of input and writes 16 B of codes and 1 B of scales per
row, on 64 rows; the scale store touches 64 sectors for 64 useful bytes.

**Details.**
- Each CTA stores BLOCK_K / group bytes of scales per row: 1 B at BLOCK_K =
  32 (MXFP4), 8 B at 256, one full 32 B sector only at 1024. So the scale
  store is narrow across the whole space, most of all at 32 and 64.
- The cost is mostly store instructions and L2 requests, not DRAM traffic:
  the L2 is write-back, neighbouring CTAs fill the rest of each sector, and
  the scale matrix (e.g. 4096 x 128 B = 512 KB) stays in the 32 MB L2.
- Quick sweep (CUPTI, 20 random configs, M <= 1024): median time vs the
  best config 1.51x at BLOCK_K = 32, 1.27x at 64, 1.08x at 256 and 512;
  every shape's best config used BLOCK_K = 512. Consistent with the
  mechanism but confounded with BLOCK_M and num_warps; the full sweep will
  separate them.
- Why keep the configs: pruning before data hides the effect, and the gate
  is unaffected (it compares the oracle with the best fixed config, which
  is never one of these). But they make random-at-k a weaker baseline,
  which flatters the models' advantage over random in RQ2: the write-up
  must state the config space, and a comparison on a space without them is
  a sensible robustness check.
- Feature: `models.scale_bytes_per_row` = BLOCK_K / group, as
  `log2_scale_bytes_per_row` in the physics features (GBDT phys and eff).
  The group (32 MXFP4, 16 NVFP4) is not a model input, so the feature adds
  information when recipes are pooled. For the GEMM it is the per-row scale
  load width per K step, the same narrow access on the read side.
- The cause is the row-major [rows, K / group] scale layout; see the open
  question on the swizzled layout.

**Status.** Done.

---

### D31. Quick review fixes: NVML handle, SR seed, n_regs check, scripts

**In short.** Six small points from code review: two fixed as proposed, one
fixed differently, one confirmed with a test, one guarded, one left as is.

**Details.**
- **NVML handle (fixed, real bug).** `Telemetry` mapped CUDA_VISIBLE_DEVICES
  to an NVML index with `int()`, so `CUDA_VISIBLE_DEVICES=GPU-...` (common on
  cloud instances) raised, the exception was swallowed and telemetry went
  off silently. Without clocks the sweep's clock checks pass every sample
  and the clock rule has nothing to judge, so this could have voided the
  clock rule on a rented GPU without anyone noticing. `_nvml_limits` had the
  same problem (plain index, ignoring CUDA_VISIBLE_DEVICES). Both now use
  `device.nvml_handle`: the UUID CUDA reports for the device (it names the
  same GPU in CUDA and NVML), falling back to the CUDA_VISIBLE_DEVICES entry
  (numeric -> physical index, otherwise a UUID lookup). A failure now raises
  a RuntimeWarning. Checked on the 5060 Ti with the real UUID in
  CUDA_VISIBLE_DEVICES: telemetry reads 2610 MHz; before, it read -1.
- **SR seed in `Backend.quantize` (added).** `seed: int = 0`, keyword-only,
  passed through by the Triton backend. Timing does not depend on it, but
  without it the interface could not express stochastic rounding streams,
  and a CUDA backend implementing SR would have no contract to follow. Test:
  same seed gives the same codes, another seed other codes, on every backend
  with an SR quantizer.
- **Triton `n_regs` (confirmed, test added).** On Triton 3.9
  `compiled.n_regs` is populated (it is not in `.metadata`) and matches the
  driver's `CU_FUNC_ATTRIBUTE_NUM_REGS` (158, 37, 168 on three GEMM configs).
  The backend reads it with a `-1` default, so a rename in a future Triton
  would silently remove the register limit from the occupancy features; a
  test now compares `kernel_info` with the driver. The quick quant CSV has no
  `n_regs <= 0` rows.
- **`.astype(str)` in `analyze_spread.py` (not changed).** `DataFrame.compare`
  already treats NaN and None in the same place as equal (checked), and on
  pandas 3 `astype(str)` keeps missing values as NA, so it would change
  nothing. Positional alignment is safe because the clock rule only removes
  rows: equal lengths mean the same groups in the same groupby order, and
  unequal lengths print the robustness table anyway.
- **`.cubin` left in /tmp by `check_native_path.sass_of` (fixed).** The
  temporary file is removed in a `finally`.
- **`run_spread.py --quick` (guarded).** `shapes[:3]` are Llama shapes today
  (qkv at M = 128, 512, 1024), so the gate is computed, but only by the order
  of `shapes.py`. An assert now fails the quick run if none of its shapes is
  in the gate set.

**Status.** Done.

---

### D32. Correctness checks that see every tile; no mixing of recipes in RQ2

**In short.** Two bugs found in the project review. The sweep's correctness
check could pass a config that never writes part of its output, and only
looked at the first 256 rows of a GEMM. `models.evaluate()` merged rows of
different recipes (or families, L2 modes, GPUs) that share a shape. Both fixed,
each with tests that fail on the old code.

**Details.**
- **Unwritten output passed the check.** All configs of a shape share the
  output buffers, and nothing reset them between configs. A config that skips
  a tile kept the previous config's correct values there and passed. D26's
  NaN pre-fill existed only in the fuzz test. Now `check()` poisons the
  buffers before every check launch, so timed launches are unaffected:
  - the GEMM output is filled with NaN;
  - the quantizer's codes and scales get the bitwise complement of the
    reference, so every byte differs from the right answer.
- **GEMM rows past 256 were never checked.** The reference was computed for
  the first 256 rows, which is 3% of an M = 8192 output. Later GROUP_M groups
  and the M tail went unchecked. `gemm_check_rows` now checks:
  - every row up to 256;
  - beyond that, random rows in every 16-row block (the tail block too), at
    least 256 in total. 16 is the smallest tile height (the FP4 mma is 16
    rows tall), so every tile of every config has checked rows.

  The rows are seeded per (shape, recipe, input). At M = 8192, N = 28672 that
  is 512 rows: 2.1 s of reference per input and 1.9 GB peak, measured.
- **Pooled recipes in `evaluate()`.** It identified a held-out shape by
  (M, N, K) only. With two recipes in the data, both recipes' configs landed
  in one "shape": the oracle came from the faster recipe and the static pick
  could be the other recipe's row. A two-recipe toy set gave 47 "shapes"
  instead of 72 (recipe, shape) pairs and changed every number with no error.
  Now:
  - The held-out unit is one (context, shape), with context = family,
    recipe, L2 mode, GPU (`instance_ids`), each with its own oracle.
  - The static default is chosen per context, and `static_order` refuses
    mixed input.
  - A config may appear only once per unit (asserted).
  - CV groups stay at the shape level: a held-out shape is held out under
    every recipe together, so no recipe leaks that shape's timings into
    training.
  - The GBDTs get family, recipe and L2 mode as categorical features
    (`ctx_*`). A constant column in single-context data is never split on.
    Without them, a model trained on pooled recipes could not tell the
    recipes apart.
  - Per-shape records carry a `context` column.
- Checked along the way: sklearn's HistGradientBoostingRegressor matches
  pandas categoricals by value between fit and predict (a test frame holding
  only some of the categories predicts correctly), so D25's categorical knobs
  are safe.

**Status.** Done.

### D33. Clean L2 flush

**In short.** The cold-L2 flush wrote a 64 MB buffer with `zero_()`, so every
timed kernel started with an L2 full of dirty lines and paid for writing them
back. The penalty depended on the config and changed which config won. The
flush now reads a buffer that is never written, which leaves L2 clean.

**Why.** The project review measured the old flush against a clean one:
quantizer M = 1024 configs 1.08x to 1.41x slower, gate_up M = 128 GEMM configs
1.02x to 1.12x, and the best config changed. Write-back of someone else's data
is not part of a kernel's cost in a real pipeline (the previous layer's output
is the next layer's input, not unrelated garbage), and because it hits configs
unevenly it biases rankings and the spread, not just absolute times.

**Details.**
- `L2Flusher(mode="clean")` (the default): a buffer of max(2 x L2, 64 MB),
  zeroed once at construction and only read afterwards (`torch.sum` into a
  preallocated scalar). The first half of the read evicts whatever the previous
  kernel left; dirty lines are written back during the flush, outside the
  timed window. `mode="dirty"` keeps the old `zero_()` for diagnostics.
- Not "write, then read" on the same buffer: the last ~32 MB written would
  still be in L2 and dirty, and reading it would hit L2 and leave it dirty.
  The review's diagnostic used that variant, so its numbers are a lower bound
  on the bias.
- Verified with Nsight Compute (`scripts/check_flush.py`, application replay so
  every counter pass sees the same L2 state, ncu's own cache flush and clock
  locking off; `results/logs/check_flush_d33.csv`). Second launch after each
  flush:

  | case | flush | us | DRAM read MiB | DRAM write MiB |
  |---|---|---|---|---|
  | gemm M=128 gate_up (out 7 MiB) | clean | 258.9 | 59.8 | 4.9 |
  | | dirty | 274.8 | 59.9 | 13.2 |
  | same, EVICT=a_last_b_first | clean | 256.5 | 59.7 | 6.4 |
  | | dirty | 272.4 | 59.6 | 12.1 |
  | gemm M=2048 gate_up (out 112 MiB) | clean | 2396.5 | 123.3 | 109.3 |
  | | dirty | 2396.4 | 123.3 | 110.0 |
  | quant M=1024 K=4096 m16_k128_w4 | clean | 24.7 | 8.0 | 1.5 |
  | | dirty | 31.0 | 8.0 | 3.6 |
  | quant M=1024 K=4096 m64_k256_w8 | clean | 26.9 | 8.0 | 2.1 |
  | | dirty | 28.3 | 8.0 | 2.7 |

  - DRAM reads are identical for clean and dirty, and equal to the kernel's
    own inputs (quantizer: exactly its 8 MiB input, L2 read hit rate 0%).
    Nothing useful survives either flush, including lines loaded with
    `evict_last` (D29).
  - DRAM writes drop to at most the kernel's own output: the foreign
    write-back is gone (6-8 MiB in the M = 128 GEMM, 1-2 MiB in the quantizer).
  - The effect is largest where the kernel is short and its own traffic is
    small; at M = 2048 the output alone exceeds L2 and both flushes agree.
- Cost: one 64 MB read per sample instead of one 64 MB write, about the same
  DRAM time (~0.15 ms) and power. Wall-clock overhead is negligible next to
  compiling and checking.
- New column `flush_mode` (clean / dirty / none for warm L2). The column set
  changed, so older CSVs can't be appended to; the quick-sweep CSV was stale
  anyway.
- Allowed as a protocol change because no week-5 data exists.

**Status.** Done.

---

### D34. Cooldown guard before each shape; within-block drift logged

**In short.** Before a shape's warm-up, the sweep waits (idle) until the GPU
is within 5 C of the coolest temperature seen in the run, at most 45 s. The
target and the cap come from a measured cooling curve. Splitting long timing
blocks into chunks with cooldowns in between is deferred until GEMM block
data shows whether it's needed; the data to decide it is now logged.

**Why.** Heat changes the clock: under load the 5060 Ti runs about 2% slower
at 70 C than at 55 C, and D14 saw 3.5% over a minute. Within a block that
drift hits every config about equally (the (config, rep) order is shuffled),
so rankings are safe, but absolute times feed the models (RQ2, RQ4) across
shapes. A shape timed right after a hot one shouldn't start warmer than one
timed after a long compile.

**Details.**
- Proposed by the user: wait on temperature before warm-up instead of a fixed
  sleep; target max(T_base + 5, 60 C); chunk huge schedules (10 s) with
  mini cooldown/warm-up; warm-up 0.4 s; optionally cool only after a block
  that drifted 2-3%. Discussed and changed as follows.
- Temperature, not clock, is what the guard waits on: an idle GPU drops to P8
  (~230 MHz), so there is no meaningful "cool clock" to read without loading
  it. The clock stays the validity check (D12, D14).
- No per-card fixed seconds and no T_slowdown - margin target: the slowdown
  threshold (~90 C+) is a hardware safety limit and would almost never
  trigger; a target relative to the card's own idle temperature works on every
  card unchanged.
- No "only after a block that drifted" condition: it reacts after the damage,
  and the temperature check costs one NVML reading when the GPU is cool.
- Cooling curve (`scripts/probe_cooling.py`,
  `results/logs/cooling_curve_2026-12-01.csv`): idle 37 C, fans at 0%;
  sweep-like load (bf16 GEMMs with the flush, at the 180 W limit) for 20, 60
  and 120 s, then idle:

  | load | end of load | to 55 C | to 50 C | to 45 C | to 42 C (base+5) | to 39 C |
  |---|---|---|---|---|---|---|
  | 20 s | 67 C, 2707 MHz | 0.5 s | 1.0 s | 6.5 s | 15.0 s | 21.1 s |
  | 60 s | 70 C, 2677 MHz | 1.0 s | 4.0 s | 15.0 s | 21.1 s | 31.1 s |
  | 120 s | 72 C, 2670 MHz | 1.5 s | 6.0 s | 17.0 s | 24.6 s | 36.1 s |

  - The die temperature tracks power: it jumps from ~39 to ~55 C within a
    second of load starting and falls back below 55 C within 1.5 s of it
    stopping. The slow part (heatsink) is the last 15 C.
  - So the proposed 60 C floor would be met in 0.5 s every time and the guard
    would never wait. **The floor is dropped** (`cooldown_floor_c` = 0, kept as
    an option): target = T_base + 5 C.
  - Cap 45 s: the worst case measured (120 s of load) reached base + 5 in
    24.6 s; 45 s leaves margin for a warmer room. Hitting the cap is recorded
    (`cooldown_reached` = False), not an error.
  - Clock under load: 2722 MHz at 55 C, 2700 at 60, 2692 at 65, 2670 at 70.
- T_base is the lowest temperature read in the run (at the start of each
  `sweep()` call and before each shape's cooldown), so a run started on a warm
  card lowers its target as the card cools.
- Warm-up unchanged: adaptive, at least 1 s and until P0-P2 and above the clock
  floor (D14), 10 s cap. It recalibrates itself on every card, and `warmup_s`
  records what each shape needed. After a cooldown long enough to reach P8, it
  brings the card back up as after a compile.
- Chunking deferred (user agreed): within a block the shuffle spreads drift
  evenly, and a cooldown every 10 s could double the time of long GEMM blocks.
  The cooling curve's 120 s load drifted 1.9% (2722 to 2670 MHz). New columns
  `block_clock_first`, `block_clock_last` (median clock over the first and last
  10% of a block's readings) measure it per block; decide after the GEMM quick
  sweep, with ~2% drift as the trigger to reconsider.
- New columns: `temp_base`, `cooldown_target_c`, `temp_before_cooldown`,
  `cooldown_s`, `cooldown_reached`, `temp_timing_start`, `block_clock_first`,
  `block_clock_last`. `run_spread.py --no-cooldown` turns the guard off.
- Smoke run (quantizer quick sweep, 6 blocks): every shape started at or below
  its target (42-47 C vs 47-48 C), so the guard never waited; the wait path is
  covered by unit tests (`tests/test_thermal_flush.py`) and gets its first real
  use in the GEMM sweep.

**Status.** Done.

### D35. Gate over all Llama shapes; regime breakdown is descriptive

**In short.** The gate used to group by (backend, family, recipe, L2 regime):
3 to 11 shapes per group, and a family passed if any of its 6 groups passed.
Now it pools all Llama shapes of a (backend, family, recipe): 24 GEMM shapes,
12 quantizer shapes. Thresholds unchanged (median >= 1.15 or p90 >= 1.5). A
per-regime breakdown is computed and printed for every group, every time, and
never changes the verdict.

**Why.**
- **p90 over 3-4 values is the maximum.** With pandas' interpolation, p90 of 4
  values sits between the 3rd and 4th, so one noisy shape could carry a group,
  and a family had 6 groups to try. Over 12 shapes p90 lies between the 2nd and
  3rd largest, over 24 between the 3rd and 4th: a real tail, not one shape.
- **Fewer looks.** A family now passes if either of its 2 recipes passes, not any
  of 6 groups. Two recipes stay separate on purpose: MXFP4 and NVFP4 are
  different formats deployed separately, not resamples of one measurement.
- **Regimes depend on the card.** Regime = compulsory working set vs L2
  (`features.l2_regime`). Llama shapes on the 5060 Ti (32 MB L2): GEMM 3 in L2,
  10 mixed, 11 DRAM; quantizer 4/4/4. With a 96 MB L2 the GEMM split would be
  11/11/2 and the quantizer 8/3/1. Per-regime gate groups would hold different
  shapes on the week-6 card; the pooled set is the same shapes everywhere.

**Points the user asked to log, as discussed.**
- **What the thresholds protect, and what they don't.** The p90 arm catches a
  large effect confined to one regime, provided it covers enough shapes. With
  every other shape at 1.0, p90 >= 1.5 needs:

  | set | shapes with the effect | smallest effect that passes |
  |---|---|---|
  | quantizer, 12 shapes | 1 | never |
  | | 2 (17%) | 1.56x |
  | | 3 or more (25%) | 1.50x |
  | GEMM, 24 shapes | 1-2 | never |
  | | 3 (12%) | 1.72x |
  | | 4 or more (17%) | 1.50x |

  Every regime holds at least 3 shapes, so an effect of about 1.5x over most of
  any regime passes (the GEMM in-L2 regime, 3 shapes, needs 1.72x). What is
  **not** protected: a moderate effect, 1.15x to 1.5x, confined to a minority
  regime. The median arm needs more than half the shapes, the p90 arm needs
  1.5x. The old per-regime gate would have passed it through that regime's
  median. This is an accepted cost of the change, not something the thresholds
  prevent; the breakdown below keeps such an effect visible.
- **Dependence on the token-count grid.** The verdict depends on which shapes
  are pooled, and the regime mix follows from M. What matches real workloads:
  each (projection, M) is one projection of a layer forward at that token
  count, so the four projections weigh equally, as in a layer, and M is what
  serving varies. What doesn't: the grid (M = 128, 512, 1024, 2048, 4096, 8192,
  equal weight, no 256) is a design choice covering prefill and chunked-prefill
  sizes, not a measured workload distribution; there are no decode sizes (open
  question); and the gate weighs shapes equally, not by runtime (gate_up is 6 of
  24 shapes, all DRAM-bound, but dominates layer time). So the verdict is stated
  as: config sensitivity per shape over this grid, one vote per shape. End-to-end
  gain is the week-12 layer check.
- **Per-regime breakdown.** Proposed by the user for a family that fails the
  aggregate gate; made unconditional instead: if it only appeared after a
  failure, it would be a search for a passing subgroup, the multiple-looks
  problem this change removes. `regime_breakdown()` gives, per gate group and
  regime: n shapes; the gate's static default scored on that regime's shapes
  (`speedup_median/p90/max`: where the gate's number comes from); and the
  regime's own static default (`own_*`: the number the old gate used, i.e.
  whether a per-regime default would close the gap). A note marks a regime
  where the gate's static default is illegal. Pre-registered use: a
  regime-confined effect is reported as a finding ("config choice matters in
  the DRAM regime"); scoping RQ2 to a regime would be a separate, logged
  decision.

**Details.**
- `GATE_GROUP = ("backend", "family", "recipe", "shape_set")` in
  `fp4cost/analysis.py`; `spread_table` groups by it. `_speedups()` factors out
  the oracle/static scoring so the breakdown can score a given static config.
- `analyze_spread.py` prints the breakdown after the gate table and writes it
  to `spread_summary.json`; the verdict names the recipes that pass. The report
  has a "Breakdown by L2 regime" section; verdict cards count recipes.
- Tests (`tests/test_gate_grouping.py`, with and without split halves): one gate
  row per recipe; a 1.3x effect on the 4 in-L2 shapes fails the pooled gate
  (median 1.0, p90 1.3) and shows as 1.3x in the breakdown; a 1.6x effect on 3
  of 12 shapes passes; the breakdown exists when the gate passes; a static
  default illegal on a regime gives NaN plus a note.
- RQ3 still compares recipes per regime (unchanged; not a gate).
- Allowed as a protocol change: no week-5 data exists.

**Status.** Done.

### D36. EVICT: a fixed subset, not top-k from a pilot

**In short.** EVICT (D29) doubles the GEMM space, 510 to 1020 configs, mostly
in compile time. The user proposed crossing it only with the top k configs of
a short pilot pass per shape; discussing it, the user raised three problems
and the proposal was dropped. Adopted instead: a fixed, deterministic
undersampling of the EVICT half of the space. All 510 base configs are
measured on every shape; the EVICT variants of a fixed, stratified, seeded
subset of them (about a quarter) are added on every shape. The fraction, or
keeping the full cross, is chosen from the compile time measured in the GEMM
quick sweep.

**Why not top-k from a pilot.**
- **Selection bias and leakage in RQ2.** EVICT rows would exist only for
  configs the pilot ranked near the top on that shape, so `EVICT = alb` becomes
  a label for "good config" rather than a hardware effect, and the GBDT (EVICT
  is categorical, D25) would learn it as such. On a held-out shape the pilot has
  already run, so which configs have EVICT rows encodes the pilot's ranking of
  that shape: information the model gets for free, which makes RQ2 regret too
  optimistic. The oracle also misses any EVICT variant outside the top k.
- **Non-linear interactions.** Top-k assumes EVICT shifts a config's time
  without reordering configs, so base rank predicts EVICT rank. D29 already
  contradicts it: at M = 2048 evict_first on B hurt because each B tile is
  reused across the M-tiles of a GROUP_M group, which depends on BLOCK_M,
  BLOCK_N and GROUP_M. A config mediocre without hints is the kind EVICT could
  lift, and top-k never measures it. A recall check on a few shapes could not
  rule this out over the whole space.
- **Protocol complexity.** Two compile phases, a selection step inside each
  shape, pilot state that must survive crash and resume (D28), a choice
  between reusing the selection and re-running the pilot on re-time
  (attempt 2), blocks of varying content, and special cases in the analysis
  (gate on base only, a separate EVICT table, candidate rules for RQ2).
- Also considered while discussing top-k: the pilot's samples must not be
  scored (winner's curse) and EVICT variants must share the block of the base
  configs (clock and thermal state); both solvable, but they add to the above.

**The design.**
- The base space (EVICT = none, 510 configs) is measured in full, as now.
- EVICT variants: a fixed subset S of the base configs, chosen once from a
  seed, before any GEMM data, and frozen in code like the gate thresholds.
  Nothing measured influences it, and it is identical on every shape, recipe
  and GPU, so RQ4 (the 5090) and RQ5 (CUTLASS) see the same config space.
- Stratified over the knobs EVICT is expected to interact with: in each
  (BLOCK_M, BLOCK_N, num_stages) cell, about a quarter of its configs, at least
  one; BLOCK_K, GROUP_M and num_warps vary inside the cell. The base space has
  48 such cells of 2 to 12 configs; a quarter per cell gives 128 EVICT
  variants, 638 configs in all (37% fewer compiles than 1020).
- In design terms: a fractional design with planned missingness. What is
  missing is fixed in advance and independent of outcomes, so it creates no
  selection bias.
- One timing block per shape with base and EVICT configs shuffled together, as
  now: no change to the timing protocol. A flag column (`evict_subset`) makes
  the design explicit in the CSV.
- Consequences, accepted: for the base configs outside S, the EVICT effect is
  not measured; a model can only infer it by generalizing from S, which is
  what RQ2 tests. If an unmeasured EVICT variant were the true per-shape best,
  the oracle is slightly understated, which makes the gate conservative. The
  gate, the static default and RQ2 work over everything measured, with no
  special cases, because the space is the same on every shape.
- Full cross remains the simplest option if the sweep is short enough: the
  choice between it and the subset (and the subset's fraction) is made from
  the compile time per config measured in the GEMM quick sweep, logged
  before the full GEMM run.

**Amendment (same day): full cross adopted.** The user proposed keeping the
full cross; agreed. The subset was only a cost measure, and a rough estimate
says the cost is affordable:
- Timing: the 24 Llama shapes total ~7 TFLOP per config. At ~200 TFLOPS
  effective (today's ncu number for gate_up M = 2048, D33) and an average config
  2x slower than the best, timing is ~40 min per recipe at 1020 configs (~20 at
  510), plus the wave-boundary shapes and ~0.3 ms of flush per sample.
- Compile: Triton reuses compiled kernels across shapes (quantizer smoke run,
  D34: first shape 56 s, the next 1-2 s), so doubling the configs doubles a
  one-time cost, not a per-shape one. The correctness pass doubles too, mostly
  launches against references computed once per input.
- Benefits: no design assumptions, EVICT measured against every tile shape (all
  interactions in the data), exact oracle, balanced data, no new code.
- To watch: the longest block, gate_up M = 8192, ~10 min at the full cross
  (~5 at 510), far past the 2 min of the cooling curve. The shuffle still
  spreads drift evenly; whether to chunk is the deferred D34 question, decided
  from `block_clock_first` / `block_clock_last` in the GEMM quick sweep. The
  subset would not avoid it (5 min is long too).
- Revisit rule: if the GEMM quick sweep's compile or timing cost comes in more
  than 3x above these estimates, revisit; the stratified subset above is the
  documented fallback.

**Status.** Decided. Full cross = the current code (`gemm_config_space`, 1020
configs), nothing to build. The subset is not built; it would be only if the
revisit rule triggers.

### D37. Decode-size shapes in the Llama set

**In short.** The Llama grid started at M = 128, so decode, where serving
spends most of its steps, was missing. Added M = 1, 16, 32, 64 to the Llama
token counts of both families. They count toward the gate: 40 GEMM shapes
(16 decode) and 20 quantizer shapes (8 decode). M = 256 stays out for now.

**Why these M values.** Proposed by the user, from the hardware tile.
- The sm_120 block-scaled MMA is 16 rows tall. Our PTX has
  `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale`, the SASS
  `OMMA.SF.16864`. `ptxas` 13.1 for sm_120a accepts `m16n8k64` and rejects
  `m8n8k64`, `m16n8k32` and `m8n8k32` ("Illegal matrix shape"). The official
  PTX ISA section (9.7.16.3, block scaling for `mma.sync`) could not be fetched
  (the page is too large); the assembler is the evidence here. Triton's `tl.dot`
  also needs at least 16 rows, and the config space's smallest BLOCK_M is 16.
- M = 1 is single-sequence decode. 16, 32 and 64 are where a BLOCK_M of the
  config space (16, 32, 64, 128) fits exactly; 32 was an open question and is
  included (BLOCK_M = 32's boundary, a common decode batch, minutes of cost).
- Every M from 1 to 16 runs the same 16-row tile, masked, and differs only in
  the A operand and the output, small next to the weights (gate_up: 59.6 MiB of
  compulsory traffic at M = 1, 60.4 MiB at M = 16). M = 1 and 16 are expected
  to time almost the same; both kept (real decode vs the tile boundary), and the
  data will show it.
- M = 256, the other gap in the grid (D35), skipped by the user: not needed now.

**Weighting (user: "a very solid balancing").** One vote per shape in the
pooled gate (D35): decode is 40% of the GEMM shapes and of the quantizer shapes,
and two of its four values are near-duplicates. A deliberate choice: in serving,
decode steps far outnumber prefill steps (prefill dominates FLOPs, decode the
step count). Extends the D35 statement: the verdict is per-shape config
sensitivity over this grid.

**Checked before adding.**
- `gemm_triton` has no assertion on M (only K % BLOCK_K and contiguous
  columns); rows past M are masked on load and store, so M < BLOCK_M is fine.
  `gemm_check_rows(m)` returns every row for m <= 256; `check_gemm` works for
  any row count, and the NaN poisoning (D32) still catches unwritten rows.
- `scripts/check_small_m.py` runs the sweep's own setup and check at M = 1, 16,
  32, 64 on the 4 projections, both recipes, all 10 input kinds, 32 configs
  (every BLOCK_M, GROUP_M 1 and 8, EVICT on and off): 10,240 checks, 0 failures
  (`results/logs/check_small_m.log`).
- The GEMM fuzz gains (1, 256, 512); it already had M = 13.
- Tests: decode shapes in the Llama set of both families (40 and 20), the old
  M = 16/32/64 probes not duplicated, `quick_shapes` picks; one CV test that
  hard-coded 6 token counts now reads `TOKEN_COUNTS`. Full suite: 242 passed,
  2 skipped (`results/logs/pytest_d37.log` has the run before that one-line fix:
  241 passed, that test failed; its file re-run passes).
- Wave features handle grids below one wave (32 CTAs on 72 slots: wave_eff
  0.44).

**Notes.**
- Quantizers get the same decode M (the activation quantizer runs at the M of
  the GEMM it feeds; RQ3 compares recipes per shape). The wave probes at M = 16,
  32, 64 (K = 4096) became Llama shapes (`_dedupe` keeps the first listing);
  the SM-count probes (36, 72, 145) stay stress shapes.
- Regime labels mislead at decode: qkv and o_proj come out `in_l2` (12.8 and
  8.5 MiB), but in cold-L2 mode with no reuse every weight byte still comes from
  DRAM once. The label measures footprint, not reuse. It only affects the
  descriptive breakdown (D35) and model features. Also, NVFP4 gate_up at M = 32
  is `dram` while MXFP4 is `mixed` (more scale bytes, at the 2 x L2 boundary).
- Decode is where split-K matters: o_proj and down at M <= 16 give 32 CTAs at
  BLOCK_N = 128, fewer than the 36 SMs. Split-K is planned for weeks 3-4, before
  the gate; any decode result before it lands reads "without split-K".
- `--quick` used to take the first 3 shapes, which would now all be decode qkv.
  `quick_shapes()` takes the smallest, median and largest Llama shape by size:
  GEMM o_proj M = 1, qkv M = 512, gate_up M = 8192 (the longest block, which
  D34 and D36 want to see); quantizer qkv-input M = 1 and 512, down-input
  M = 8192.
- Allowed as a protocol change: no week-5 data exists.

**Status.** Done.

---

### D38. A sized pilot for the D34 and D36 checks

**In short.** The user proposed one run: two extreme shapes, the full config
space, 30 reps. The first shape stresses compile and CUPTI; the second
stresses thermal and power-limit drift. Agreed, with changes from reading the
harness. MXFP4 only, o_proj M = 1 then gate_up M = 8192, all 1020 configs,
empty Triton cache. The rules that decide chunking (D34) and the full cross
(D36) are fixed here, before the run. It is a protocol pilot, not data
collection.

**Why two extremes** (user's reasoning). The full sweep's cost and stability
lie between the smallest and the largest block. The smallest block is all
fixed cost (compile, flush, launch, sync, NVML). The largest is the ~10 min
compute- and power-bound block where drift would show. The quick sweep
(20 configs x 10 reps) gives neither.

**What reading the harness changed:**
- **Both shapes stress CUPTI equally.** One profiler session covers each
  whole block (`time_samples`), so both blocks record the same number of events:
  1020 x 30 = 30,600 timed kernels, as many flushes and CPU ranges, then one
  Python pass that matches kernels to samples by time. What M = 1 adds is the
  overhead per sample with nothing hiding it, and the hardest case for the
  matching (few-us kernels packed tightly). Any sample with `n_kernels != 1`
  fails the pilot.
- **Compile may not be shared across shapes.** M is a plain int argument of
  the GEMM kernel, not a `tl.constexpr`, and Triton specializes int arguments
  equal to 1 and divisible by 16. All Llama M values except 1 are multiples
  of 16, so there may be two compile classes, M = 1 and the rest. That
  would be ~2 x 1020 compiles per recipe, not the 1020 D36 assumed. The two
  pilot shapes fall one in each class. They run as separate sweep calls on an
  empty `TRITON_CACHE_DIR`, and the kernels each shape adds to the cache are
  counted. **The smoke test already confirmed it:** 8 configs gave 8 new cache
  entries for M = 1 and another 8 for M = 8192.
- **The sweep didn't log enough to answer either question.** It printed only the
  total time per block. New CSV columns (permanent):
  - `pass1_first_s`: input 0's correctness pass, including compiling every
    config;
  - `pass1_rest_s`: inputs 1-9;
  - `timing_loop_s`: the timed loop, including profiler start;
  - `attrib_s`: profiler teardown and kernel matching.
  
  New option `SweepOptions.trace_dir`: one CSV row per timed sample, in time
  order: config, CUPTI and event time, kernel count, and the NVML reading after
  it (clock, temperature, power, throttle bits, P-state). If chunking is needed,
  the curve says where to cut; `block_clock_first/last` only give the ends.

**Pilot rules** (data quarantine):
- Read only wall-clock, clocks, temperatures, throttle bits and attribution.
  No speedup, spread or gate number is computed or looked at. Files go to
  `results/pilot/`, outside the `results/*.csv` that the analysis reads.
- Keeps it from counting as "data collection started" (gate thresholds) and
  avoids the RQ2 leakage raised in D36.
- The run is the real protocol: cooldown guard, warm-up, 10 correctness inputs,
  clock rule and re-timing. A re-time counts toward the cost.

**Decision rules, fixed before the run** (`scripts/pilot_cost.py summarize`):
- **Chunking (D34): needed if** on gate_up M = 8192 the clock falls more than 2%
  from the first to the last 10% of the block, **or** a thermal or slowdown
  throttle bit appears (`hw_slowdown`, `sw_thermal`, `hw_thermal`,
  `hw_power_brake`). `sw_power_cap` alone is reported, not a trigger: at the
  180 W limit it may be on for the whole block, and what it costs already shows
  in the clock drop. (It is in the clock rule's bad mask, so the block could
  be re-timed for it; if so, that is a separate finding to raise.)
- **Full cross (D36): revisit if**, for one recipe:
  - projected timing exceeds 3 x 40 min, the D36 estimate; or
  - projected compile exceeds 3 x 48 min. D36 gave no GEMM compile number.
    The 48 min basis is the quantizer smoke run (D34): ~56 s for 20 configs,
    or 2.8 s per config, times 1020.
- **Projection** (crude by design, enough for a 3x test):
  - Kernel time per shape = max(flops / F, bytes / B). F is fitted on gate_up
    M = 8192 and B on o_proj M = 1, both from the mean over configs.
  - Timing per shape = configs x reps x (kernel time + per-sample overhead and
    matching, from the M = 1 block).
  - Checks are interpolated in kernel time between the two blocks.
  - Compile = the measured cost per class (`pass1_first_s` minus one input's
    share of `pass1_rest_s`) x the number of specialization classes.
  - Cooldown + warm-up = the mean per block x the number of shapes.
  - All 52 GEMM shapes are projected (Llama and stress).
- **Attribution: fails if** any sample in either block has `n_kernels != 1`.

**Practical.** One recipe: NVFP4 compiles its own kernels, but its cost
should be close. Expected wall-clock: 15-30 min, so tmux, logging to
`results/logs/`. Peak memory ~1.5 GB.

**Smoke test** (8 configs, 3 reps, scratchpad):
- The pipeline works end to end and the compile split is confirmed.
- Cooldown before the gate_up block was 23 s: the 10-input check pass at
  M = 8192 heats the card.
- The smoke numbers are too small to project from.

**Result** (2026-12-01, 14:29-15:33, `results/logs/pilot_d38.log`,
`results/logs/pilot_d38_summary.log`; data in `results/pilot/`, quarantined):
- **Attribution: OK.** 0 of 61,200 samples had `n_kernels != 1`.
- **Chunking (D34): not needed.** gate_up M = 8192 timed for 27 min. The clock
  went from 2737 to 2730 MHz first-to-last 10% (0.26%), no throttle bit at all
  (not even `sw_power_cap`), max 69 C, median power 126 W of 180 W. M = 1:
  0.54%. The `sw_power_cap` worry did not happen on this card.
- **Compile: OK, and the two classes are real.** Each shape compiled all 1020
  configs (2040 cache entries), ~375 s per class, 0.37 s per config (the 2.8 s
  basis was mostly the quantizer's checks, not compile). Projected 12.5 min
  per recipe vs the 144 min limit.
- **Timing: the D36 revisit rule triggers.** Projected 145 min per recipe vs the
  120 min limit (3 x 40), 1.2x over the limit. Causes:
  - the mean config is ~7x the best on gate_up (51.9 ms vs 7.4 ms; slowest
    287 ms), not the 2x D36 assumed;
  - fixed cost per sample is ~1.65 ms (0.9 ms flush, launch, sync and NVML;
    0.75 ms kernel matching), ~44 min per recipe across 52 shapes, which D36
    left out.
- **Not in D36 at all:** correctness checks, projected 74 min per recipe
  (gate_up alone: 18 min for inputs 1-9), and guards (cooldown + warm-up)
  ~21 min. Total projected: ~252 min (~4.2 h) per recipe, ~8.4 h for both.
- **Cooldown guard finding:** the M = 1 block hit the 45 s cap without reaching
  its target (base 36 C at the run start, target 41 C, timing started at
  51 C) after ~6 min of compile with the GPU idle. With zero-RPM fans the idle
  temperature drifts above base + 5 and the guard cannot get there by waiting.
  Up to 45 s x 52 shapes (~39 min) per recipe could be spent this way.
- The projection is crude (roofline interpolation from two shapes); 1.2x over
  is within its error, but the rule was fixed in advance and says revisit.

**Status.** Pilot done. Chunking: no. Compile: fine. Timing: revisit triggered
(D36 fallback = stratified subset); decision pending with the user, along with
the cooldown-guard plateau issue.

---

### D39. Full cross kept after the D38 revisit; 10 h budget for the GEMM sweep

**In short.** The D38 pilot triggered the D36 revisit rule: timing projected at
145 min per recipe, against a limit of 120. The user accepted the cost. The full
EVICT cross (1020 configs) stays. The full GEMM sweep is projected at ~8.4 h for
both recipes, and the user set **10 h** as the acceptable ceiling. The options
for cutting time are written down below so they aren't lost; none is built.

**Why accept** (user's call, agreed):
- The overshoot is 1.2x the limit, within the projection's own error.
- The full cross keeps RQ2 clean: no design assumptions, every EVICT x tile
  interaction measured, exact oracle (the D36 reasons).
- 8.4 h fits an overnight run.

**Budget rule.** If a measured run (or a better projection) goes past 10 h for
the GEMM sweep, pick from the options below, cheapest in scientific cost first.

**Options to cut time, if needed later** (from the D38 cost breakdown, per
recipe: timing 145 min, checks 74, guards 21, compile 12.5):
1. **Cheaper kernel matching** (~0.75 ms of the ~1.65 ms fixed cost per
   sample, ~20 min per recipe). The matching is a Python pass over the
   profiler's events after each block. Possible fixes: vectorize it, or
   read CUPTI kernel records directly instead of the torch profiler's events.
   No effect on what is measured, only on how fast it is processed.
2. **Fix the cooldown guard plateau** (up to ~39 min per recipe in the worst
   case). Stop waiting when the temperature stops falling, instead of waiting
   for base + 5 C, which the zero-RPM idle equilibrium can sit above (D38).
   Cuts waiting that does nothing.
3. **Fewer correctness inputs on the largest shapes** (checks are ~74 min per
   recipe, gate_up alone 18 min). For example, 10 inputs on one shape per
   projection and fewer elsewhere. Costs coverage: D32's inputs catch
   tile-boundary bugs, so this needs an argument that a config proven on one M
   carries over. Last resort among the cheap ones.
4. **Early stopping of clearly slow configs** (timing is dominated by configs
   ~7x slower than the best; the slowest is 287 ms on gate_up). Time fewer reps
   for a config whose first reps are, say, > 3x the current best. Changes
   the data RQ2 trains on (noisier slow tail) and adds a selection step; needs
   its own decision.
5. **Stratified subset** (the D36 fallback, 638 configs, ~35-40% less timing
   and checking). Drops part of the EVICT x tile cross; the biggest change to
   what is measured.
6. **NVML less often** (`nvml_every` > 1). Small saving; weakens the clock rule,
   which reads every sample. Not recommended.

**Cooldown plateau: deferred too** (user, same day). The guard waiting out its
45 s cap (D38) is not fixed now. It is option 2 above and is re-evaluated with
the others only if the GEMM sweep hits the 10 h ceiling. Until then the guard
stays as D34 built it; the time it wastes is already inside the ~8.4 h
projection (guards ~21 min per recipe).

**Status.** Decided: full cross, ~8.4 h, 10 h ceiling. Options logged, not
built; all re-evaluated together if the ceiling is hit.

**Amended by D41 (same day).** The scale layout became a knob, doubling the
GEMM space (~16.5 h for both recipes). The 10 h ceiling is replaced by the
user's 21 h budget rule. The time-cutting options above still apply if that
budget is not enough.

---

### D40. One "within 5%" for RQ2 and RQ4, scored on the Llama set

**In short.** RQ4 used "median regret <= 5%" while RQ2 used "at least 80% of
shapes within 5%". The user proposed one criterion: `measurements_to_within`
uses `share_within >= RQ2_SHARE`, both RQs are scored on the Llama set, and
the median is reported as a diagnostic. Agreed, with three additions settled
together:
- an explicit verdict for each of the four reached/not-reached cases (user's
  call);
- a continuous budget grid, k = 1..64 (user's proposal);
- stress shapes kept in training, reported on the side.

**Why** (the user's points, plus what came up in review):
- **The two meanings differed a lot.** The median needs only half the shapes:
  RQ4 could report "reaches within 5%" with 49% of the new card's shapes
  more than 5% off. RQ2 needs 80%. Now both RQs mean the same thing.
- **The Llama set is the only set comparable across cards.** The stress shapes
  are built from the SM count (wave probes at 36, 72, 145 on this card), so
  they change from GPU to GPU. Only the Llama shapes are the same everywhere,
  which RQ4 needs. Scoring RQ2 on them too matches the gate (D35).
- **The median stays visible:** `k_median` (the old definition) and the
  median and p90 regret at k are reported next to the verdict.

**Built:**
- `analysis.py`: `RQ4_SHARE = RQ2_SHARE` (its own name, so each RQ reads
  clearly); `RQ4_K_MAX = 64`.
- **`rq4_verdict` returns a label, not a bool** (`RQ4_OUTCOMES`). k = inf means
  not reached by 64.

  | transfer | scratch | verdict |
  |---|---|---|
  | k_t | k_s | pass if k_t <= 0.5 x k_s, else fail; no_room if both are 1 |
  | k_t | inf | pass if k_t <= 0.5 x 65 (so k_t <= 32), else inconclusive |
  | inf | k_s | fail |
  | inf | inf | not_reached |

  - **Row 2:** scratch not reached by 64 means it needs at least 65, so
    k_t <= 32 proves the ratio is <= 0.5. Between 33 and 64 the ratio is
    unknown, and calling it a pass would overstate it.
  - **no_room:** if scratch needs one measurement, transfer can't save
    anything. Labelled separately so it doesn't read as transfer failing.
  - **The old code had a bug:** with both inf, `inf <= 0.5 * inf` is True, so
    "neither reached" came out as "transfer helps".
  - k values off the grid are rejected.
- **`measurements_to_within`**:
  - returns a table: k (criterion), k_median, regret median and p90 at k;
  - reads the primary split only;
  - requires every k from 1 to 64 in the evaluation (`RQ4_BUDGETS`) and the
    matching `within`, and raises otherwise.

  The full grid has to be in `evaluate()`, not in `measurements_to_within`,
  because the latter only reads `evaluate()`'s table. Cost: the models are
  trained once per fold, and top-k is a slice of one sort. Kendall tau is now
  computed once per shape instead of once per k.
- **`evaluate(..., score_set=GATE_SET)`**: models train on every shape; the
  main columns score the Llama held-out shapes. `n_shapes_other`,
  `share_within_other` and `regret_median_other` report the stress shapes on
  the side, and `scored_on` says which set was scored. `rq2_verdict` adds
  `best_share_within_other`. `score_set=None` scores everything.
- **Nested random picks:** the `random` baseline draws one random order per
  shape and measures its first k configs; before, it drew a fresh sample per
  k. The models' top-k picks were already nested.
- Tests: `tests/test_rq_criteria.py` covers the five outcomes, the 32/33 and
  64 edges, off-grid k, share vs median, never reached, the full-grid
  requirement, the primary split only, Llama scoring with stress shapes on
  the side, and monotone shares. Three older tests that count every held-out
  shape now pass `score_set=None`. 266 passed, 2 skipped
  (`results/logs/pytest_d40.log`).

**Found while building: the share isn't strictly monotone in k under the
noise guard.** With split-half medians (choose on half a, score on half b), a
larger k can swap the pick for a config that is faster on half a but slower on
half b. The share can then dip slightly. The synthetic data showed one dip,
1.0 to 0.975 at k = 5 for `gbdt_phys`. Without the guard, nested picks make it
monotone. Consequences:
- `measurements_to_within` takes the first k that reaches 80%. That is well
  defined either way; a later dip is noise between halves, not a lost result.
- RQ2's grid is unchanged (default budgets 1, 2, 4, 8, 16, verdict over
  k <= 4), so RQ2's verdict is not affected by the full grid. Without the guard
  the best share over k <= 4 is the share at k = 4 (tested); with the guard
  adding k = 3 could raise it slightly, which is why RQ2 keeps its grid.

**Granularity** (user: log it). Scored on the Llama set only, each held-out
unit moves the share by:
- quantizer: 5 points (20 shapes per recipe), so 80% allows at most 4 misses;
- GEMM: 2.5 points (40 shapes), so at most 8 misses.

With two recipes pooled the units double (D32). It's coarse but explicit.

**Allowed as a definition change:** no week-5 data exists (the D38 pilot is
quarantined protocol data, never evaluated).

**Opened: what "measurements" means in RQ4.** In `evaluate()`, k is the
selection budget: how many of a model's top picks are timed on a shape. The
plan's RQ4 says "reuse a model fit on one GPU with k measurements on another",
which reads like k timings on the new card used to *fit* the model. Different
quantities; settle when the RQ4 script is written. The criterion above holds
either way.

**Status.** Done.

---

### D41. Scale layout measured as a knob; 21 h overnight budget rule

**In short.** The scale layout is now a measured config knob, in both
kernels, instead of a decision made before data. GEMM `LAYOUT`:
- `row`: [rows, K/G], as before;
- `swz`: the swizzled 128x4 atoms used by cuBLASLt, CUTLASS and QuTLASS,
  loaded with per-element addresses;
- `swz_atom`: the same layout, loaded as whole atoms, only where tiles allow.

Quantizer `LAYOUT`: `row` or `swz`.
- Config spaces: GEMM 2080 (MXFP4) and 2116 (NVFP4); quantizer 370 per recipe.
- The overnight GEMM sweep runs under the user's budget rule:
  - 21 h in all;
  - the first recipe always runs;
  - each next recipe runs only if the time left is more than 1.2 x its estimate.

D39's 10 h ceiling is replaced by this rule. D36's "full cross" becomes the
full cross x layout.

**How we got here:**
- The scale layout was an open question since D30. I leaned towards
  swizzled-only, with a row-major ablation.
- **Feasibility check** (`scripts/check_swizzle.py`, `results/logs/check_swizzle.log`,
  commit `825531b`):
  - swizzled loads keep the native `OMMA.SF` path and are bit-identical;
  - the best config per prefill shape is 14-19% faster and is a different
    config, so the layout changes rankings;
  - no single load method wins everywhere.
- A load-method knob was discussed. The narrow version (SW=2 only where it
  applies) costs ~+26 min. My earlier "past the 10 h ceiling" was wrong for
  that version and only held for broader ones. The full doubling is ~16 h.
- **The user chose the full doubling:** layout as a knob on every config. It
  turns the layout question into a measurement ("how much does layout change
  the best config"), at the cost of a longer run.
- Budget: the user proposed 21 h with the 1.2 x rule. I proposed using the
  max of the projection and the measured rate for the estimate, and
  logging every decision. I raised that the run could still be going when
  the user is back; the user will not use the PC until it stops, so there is
  no GPU-process guard.

**Built:**
- `reference.py`:
  - `SCALE_LAYOUTS`, `swizzle_scales`, `unswizzle_scales`, `swz_numel`,
    `to_layout`;
  - `QTensor.layout` and `rowmajor_scales()`; `dequantize` reads through it.
  - Swizzling is an index permutation, checked against the cuBLAS/CUTLASS
    formula `(r % 32) * 16 + (r // 32) * 4 + c` within 512 B atoms.
- Quantizer:
  - writes either layout (`SWZ` constexpr, per-element addresses);
  - the swizzled buffer is flat and padded (rows to 128, scale columns to 4);
  - padding is zeroed once at allocation and never written by the kernel or
    timed. Real pipelines memset it once too.
- GEMM:
  - `_load_scales` with the three variants;
  - the wrapper refuses scales in a layout the config does not read;
  - `GemmConfig.scale_layout` names the input layout;
  - `atom_load_ok` = BLOCK_M and BLOCK_N multiples of 128, (BLOCK_K / G) % 4 == 0.
- Keys: `row` keeps the old keys; others get `_swz` / `_swz_atom`.
- Sweep:
  - one scale buffer per layout (quantizer), poisoned per layout before checks;
  - GEMM operands prepared in both layouts (only the scales are copied);
  - `check_quant` compares row-major scales whatever the kernel wrote, so the
    bit-exact rule is unchanged.
- Features: `cfg_LAYOUT` is a string, so the models treat it as a categorical
  (D25). `log2_scale_bytes_per_row` keeps its D30 meaning; it describes the
  row-major access width, and the layout column tells the model which applies.
- `scripts/run_gemm_budget.py`: the budget driver.
  - The first recipe always runs.
  - estimate = max(D38 projection scaled to the config count, measured hours
    per config of finished recipes x configs).
  - Each recipe runs in its own `run_spread.py` process, restarted up to 3
    times on a crash (the sweep resumes).
  - Every decision is printed and written to `<out>_budget.json`.
  - `--dry-run`. Projection: MXFP4 8.2 h, NVFP4 8.35 h.
- Tests:
  - `tests/test_scale_layout.py`: round trip, formula, padding, `to_layout`,
    spaces and counts, keys, wrong-layout refusal, GEMM output bit-identical in
    all three layouts;
  - `tests/test_gemm_budget.py`;
  - fuzz: quantizer picks in both layouts at M = 200 (a partial atom); GEMM
    fuzz adds 5 swizzled configs (per-element and atom, with and without EVICT).

**Quantizer feasibility** (`scripts/check_swizzle.py --quant`,
`results/logs/check_swizzle_quant.log`): the layout barely matters.
- Per config, swizzled vs row-major: 0.93-1.04x (MXFP4) and 0.97-1.10x (NVFP4).
- Best per shape: within +-2%, except NVFP4 M = 1, 1.10x on a 1.2 us kernel.
- The D30 narrow-store effect is about the same in both layouts: a CTA with
  few scale columns writes scattered bytes either way.

**Points for the write-up:**
- Padding at decode: M = 1 makes A's swizzled scale buffer 128 rows. Byte
  counts (`gemm_bytes_moved`, `quant_bytes_moved`) stay at the unpadded size,
  and regime labels are unchanged. Padding bytes are never read for rows
  that produce output.
- RQ5: the CUTLASS GEMM reads `swz`, so the comparison uses our `swz` configs;
  `row` stays in the data as the measured alternative.
- Doubling the space with a near-neutral knob (for the quantizer) makes
  random-at-k weaker (as in D30). The write-up states the space.

**Budget rule (user's)** in numbers:
- MXFP4 runs first (~8.2 h projected).
- NVFP4 runs if the time left exceeds 1.2 x max(8.35 h, MXFP4's measured rate
  x 2116), i.e. unless MXFP4 takes more than ~11 h.
- Start 23:00. The user is back at 21:30-22:00 the next day and won't use
  the PC until it stops. What doesn't fit runs another night (the sweep
  resumes).

**Allowed as a protocol change:** no week-5 data exists.

**Smoke test** (`results/logs/smoke_d41_gemm.log`, `smoke_d41_quant.log`):
GEMM and quantizer quick sweeps, both recipes, 20 random configs each:
- 240 rows, all `ok` through the sweep's own checks;
- GEMM: 87 row, 24 swz and 9 swz_atom rows; quantizer: 66 row, 54 swz rows.

Tests: 299 passed, 2 skipped (`results/logs/pytest_d41.log`).

**Status.** Built and smoke-tested. The overnight run starts at 23:00 when the
user says.

---

### D42. RQ5 defined; RQ4 and RQ5 count calibration shapes, not k

**In short.** RQ5 asks whether cost models transfer across kernel
implementations on the same GPU. The user drafted it; it was reworked in
review.
- Transfer is defined over backend-agnostic features.
- RQ4 and RQ5 separate the two kinds of measurement on the target (user's
  proposal):
  - **N_cal**, calibration shapes: the one-time cost of porting the model;
  - **k**, the per-shape selection budget, held at RQ2's k <= 4.
- Both RQs use one verdict over N_cal. D40's verdict over k becomes a
  diagnostic.
- Spread similarity, part (a), is a secondary structural criterion,
  measured within phase.

**User's draft:**
- (a) Do high-spread Triton shapes stay config-sensitive in CUTLASS/CUDA?
- (b) Does gbdt_phys or gbdt_eff pretrained on Triton, fine-tuned on k <= 4
  target measurements, reach >= 75% of held-out Llama shapes within 5%, with
  lower median regret than a model trained on those k only?
- (a) passes if Spearman rho of per-shape spread >= 0.60, reported with the
  gate-passing overlap.

**Critique and what changed:**
1. **No shared inputs.** Triton's knobs (BLOCK_*, GROUP_M, warps, stages,
   EVICT, LAYOUT) are not CUTLASS's (tile, stages, schedules,
   rasterization, split-K). A model on raw `cfg_*` columns cannot score a
   CUTLASS config. Transfer is now defined over `common_features`:
   - shape, context, output tile (M, N, K);
   - G, waves, tail, wave efficiency, CTAs per SM, registers, shared memory,
     threads;
   - bytes per CTA, scale bytes per row, roofline.
   
   Backend-specific knobs are excluded. Whatever a CUTLASS schedule does that
   these columns don't describe is invisible to transfer; that is part of what
   RQ5 measures.
2. **k did two jobs** (fitting and selection). This is the same ambiguity as
   RQ4's open question. **User's resolution:** separate N_cal, the
   calibration shapes (one-time porting cost), from k, the per-shape
   selection budget (k <= RQ2_K = 4). Added in review:
   - **A calibration shape is fully swept** on the target (every config). Cost
     in measurements = N_cal x the target's space size.
   - **Random draws:** N_cal shapes are drawn at random from the fold's
     training shapes, 10 seeds per N_cal; shares are averaged over seeds,
     with min and max reported. A single draw at small N_cal depends on
     whether it landed on decode or prefill.
   - **Test shapes are excluded from the source** in the primary result (a
     test shape is new to both backends). Including them is a robustness
     option (`source_includes_test`).
   - **N_cal = 0 is reported:** zero-shot transfer, the Triton model on the
     target untouched. Scratch has no N_cal = 0 point.
3. **"Scratch on those k" was a straw man:** a GBDT on 4 points is close to
   random. Scratch is now the same model kind fit on the same N_cal
   calibration shapes, so the comparison runs along the N_cal axis, as in
   RQ4.
4. **Thresholds.** 75% would have diverged from the 80% D40 just set for
   RQ2 and RQ4: RQ5_SHARE = RQ2_SHARE. The comparison on median regret (made
   a diagnostic in D40, with a strict `<` and no noise allowance) is replaced
   by the N_cal comparison. **Transfer must also beat random-at-k and the
   static default** at its N_cal; otherwise it counts as not reached. CUTLASS
   spaces are small, so random-4 may already land within 5% often (ceiling
   effect), and the write-up states each space's size.
5. **The rho criterion:**
   - Spread differs between decode and prefill in any backend, so an overall
     rho can be high for that reason alone. rho is computed overall and
     **within phase** (percentile ranks inside decode M <= 64 and prefill;
     phase rather than L2 regime, whose labels mislead at decode, D37).
   - With 40 shapes an observed 0.6 has a 95% interval of about 0.35-0.77. A
     bootstrap interval (shapes resampled within phase) is reported.
   - **(a) passes if the within-phase interval's lower bound is >= 0.60.**
     This is the stricter of the two options offered; the other was
     descriptive only. The user can switch it.
   - Overlap = share of shapes with Triton spread >= 1.15 (the gate's median
     threshold, applied per shape) that also reach it on the target.
6. **Combination and scope:**
   - `rq5_verdict` reports both parts, `<transfer outcome>+structure` or
     `+no_structure`, never collapsed into one bit.
   - GEMM first.
   - CUTLASS and the hand-written CUDA backend are separate verdicts, never
     pooled. CUDA's knobs will likely resemble Triton's, so transfer should be
     easier there.
   - Primary source data: Triton's `swz` rows, the layout CUTLASS reads; all
     rows, with layout as a feature, is the robustness check.

**RQ4 changes with it** (the open question on "measurements" closes):
- RQ4's measurements are calibration shapes on the new card, at k <= 4.
- The verdict runs over N_cal (0 up to a training fold's shape count, about
  32 Llama shapes at 5 folds, if the target is swept on the Llama set).
- D40's k-grid machinery (`measurements_to_within`, k = 1..64) stays as a
  diagnostic. D40's criterion (80% within 5%, Llama scoring, five outcomes)
  carries over unchanged.

**Built:**
- `analysis.py`:
  - `RQ5_REGRET`, `RQ5_SHARE`, `RQ5_K` (= RQ2's), `RQ5_RHO = 0.60`,
    `RQ5_DECODE_MAX_M = 64`;
  - **`transfer_verdict(n_transfer, n_scratch, n_max)`**: D40's table over any
    count, with n_transfer = 0 allowed (zero-shot) and scratch >= 1.
    "Transfer only" passes if n_t <= 0.5 x (n_max + 1). `rq4_verdict` stays
    as the k form (1..64), now a diagnostic.
  - `rq5_sensitivity`: rho overall and within phase, bootstrap intervals,
    overlap, `structure_pass`;
  - `rq5_verdict`.
- `models.py`:
  - `common_features`; tile columns are `tile_m/n/k` or `cfg_BLOCK_*`, so a
    CUTLASS backend can provide either. Optional `ctx_backend`.
  - `GBDT(..., features="common")`.
  - **`evaluate_transfer`**: per fold, the source model is fit once (common
    features, test shapes excluded). Per N_cal and seed:
    - transfer = source prediction + a residual GBDT on the calibration rows
      (fine-tuning without refitting on the source each time);
    - scratch = the same GBDT kind on the calibration rows;
    - static from the calibration shapes; nested random-at-k.
    
    Results are scored on the Llama set and averaged over seeds.
  - `calibration_to_within`, `transfer_result` (applies the beat-the-baselines
    rule, then `transfer_verdict`).
- Tests (315 passed, 2 skipped, `results/logs/pytest_d42.log`): `tests/test_transfer.py`:
  - verdicts, including zero-shot and the n_max edges;
  - common features with no `cfg_*` and the same result from `tile_*`
    columns;
  - calibration/test disjointness and no scratch at N_cal = 0;
  - the baselines rule; rho = 1 for identical backends.

**Choices made in building, open to revision:**
- **Fine-tuning is a residual GBDT on the source model's log-time
  predictions** (100 iterations, 15 leaves). Pooled training (source +
  calibration with `ctx_backend`) would refit on the full source for every
  (N_cal, seed), about 1000x the cost.
- The full N_cal grid is the default (every value, as D40 chose for k).

**Status.** Built; nothing measured (no CUTLASS or CUDA data exists).

---

### D43. Day-to-day reproducibility: a small fixed panel, re-timed on other nights

**In short.** The user's call: re-time a small fixed set a few times, on
different nights at different hours, so the room temperature varies
naturally. Never on a night the GEMM sweep runs. The original sweep counts
as run 0.

**Panel rule** (fixed now, applied once to the sweep data;
`fp4cost/repro.py`):
- Per (family, recipe) and quick shape (smallest, median and largest Llama
  shape, `quick_shapes`), take:
  - the shape's oracle config;
  - the (family, recipe) static default (the gate's rule on the Llama set);
  - the configs at the 10/25/50/75/90th percentiles of the shape's config
    times.
- Deduplicated, that is at most 7 configs per shape: about 3 x 7 per (family,
  recipe), about 15 min per repeat.
- `build` refuses to overwrite the panel, so every repeat times exactly the
  same set.

**What is compared**, on every pair of runs, per (shape, config):
- **Raw drift:** |log t1/t2| of the medians. Reported, but the verdicts never
  use absolute times.
- **Ratio drift:** the same on t / t(oracle) within each run. Every verdict
  (gate, RQ1-RQ5) is built on within-block ratios, so a shift that moves every
  config equally (clocks, temperature) cancels there.
- **Within-run noise:** |log ratio_a / ratio_b| from the split-half medians,
  divided by sqrt(2). Each half has half the reps, so with no day effect two
  halves disagree about sqrt(2) times more than two full runs.
- **Oracle stability:** per run, whether the panel's fastest config is still
  the oracle, and the fixed oracle's regret.

**Verdict, fixed before the repeats** (`REPRO_*`; proposed by me, open to the
user's revision): **ok** if both hold, otherwise **flag**:
- median ratio drift <= 2 x median within-run noise (a change of night adds
  little beyond noise);
- p90 ratio drift <= 2.5%, half the 5% regret threshold, so a change of night
  alone rarely moves a config across "within 5%".

A flag doesn't stop anything. It goes in the write-up as a caveat on RQ4
(cards measured on different days), with the measured drift as the floor on
what RQ4 can resolve.

**Built:**
- `fp4cost/repro.py`: `build_panel`, `compare`, constants.
- `scripts/repro_panel.py`:
  - `build`, after the GEMM and quantizer sweeps;
  - `run`: through the sweep itself (checks, cooldown, warm-up, clock rule,
    30 reps), into `results/repro/run_<time>.csv`;
  - `compare`.
- Tests: `tests/test_repro.py`:
  - the panel rule;
  - a uniform 4% shift on a night moves raw times but leaves ratios unchanged;
  - config-dependent 10% noise is flagged.

**Smoke test** (`results/logs/repro_smoke.log`):
- Setup: the panel built from the D41 quick sweeps (10 reps, 20 random
  configs), re-timed 40 min later with 30 reps. 12 blocks, 78 configs.
- The pipeline works end to end. Two bugs were fixed on the way: one run
  CSV per family, since the column sets differ; and the filter on pooled
  families with NaN shape columns.
- Not a valid reproducibility test: the same day, and 10 vs 30 reps.
- What it showed:
  - the oracle was the same in every block;
  - ratio drift median 1.1% and p90 5.3%, against 0.5% within-run, so it is
    flagged;
  - the drift comes mostly from GEMM qkv M = 512 (median 5%) and from
    single configs on the µs-scale shapes (one GEMM M = 1 config 36%,
    quantizer M = 1 up to 11%).
  
  With 10-rep medians this proves nothing, but if the real repeats show the
  same pattern, the p90 bound will flag on µs kernels. Watch it.
- Tests: 3 in `tests/test_repro.py`.

**Status.** Built; repeats wait for the full sweeps.

---

### D44. The overnight run ran out of RAM: leaner attribution, one process per shape

**In short.** The first overnight GEMM run (D41, started 2026-12-01 23:57)
was killed by the kernel's out-of-memory killer at 01:07, on its third
shape: the sweep process had reached 14 GB of RAM on a 15 GB machine.
Two fixes, neither of which changes a measured number: kernel attribution
reads the profiler's raw events, and each shape runs in its own process.

**What happened.**
- `journalctl`: the OOM killer took the `run_spread.py` process (14.2 GB
  resident, 3.8 GB swap). systemd then stopped the whole tmux scope, the
  budget runner with it, so nothing was logged and no retry ran.
- Two shapes were done and written (4096x28672x4096 and 32x4096x4096, 2080
  configs each, all ok, clocks steady at ~2750 MHz). The user chose to
  re-time them so the whole sweep comes from one night (review below): the
  file is in `results/archive/triton_gemm_nvidia_geforce_rtx_5060_ti_2026-12-01_oom_partial.csv`,
  and tonight's run starts from an empty CSV.

**Where the memory went** (one full shape, 2080 configs, 62,400 samples,
`results/logs/memprobe_2026-12-02.log`, resident memory of the process):

| after | RSS |
|---|---|
| start of the shape | 0.84 GB |
| pass 1, compiling the configs | 2.94 GB |
| CUPTI capture (profiler exit) | 4.89 GB |
| attribution with `prof.events()` | **10.21 GB** |
| end of the shape, after gc | 7.25 GB |

- `prof.events()` builds one Python `FunctionEvent` per GPU and CPU event,
  about 5.3 GB for a full shape, and much of it is never handed back.
- Compiling: ~2.2 MB per freshly compiled config, held by the compiler in
  the process. Clearing Triton's cache and `malloc_trim` free none of it;
  only the end of the process does. Loading a config from the disk cache
  costs ~0.4 MB.
- The pilot (D38) never saw this: two shapes, before the layout knob (D41)
  tripled the config space.

**Fix 1: attribution from the raw Kineto events** (`fp4cost/harness/timing.py`).
`_device_events_kineto` reads `prof.profiler.kineto_results` directly, with
the timestamps computed exactly as torch builds them and the same names
filtered. The old path stays as `_device_events_fe` for testing and as the
fallback.
- Same shape again: attribution +0.44 GB instead of +5.3 GB, peak 4.7 GB;
  a second shape in the same process peaks at 4.7 GB too (no growth).
  `results/logs/memprobe_lean_2026-12-02.log`.
- Identity on the full shape: both paths over the same real 62,400-sample
  profile, **0 samples differ** (same log, `COMPARE` line). Unit test:
  `test_lean_attribution_matches_function_events_exactly` (real Triton GEMM
  launches, events and per-sample sums compared with `==`).

**Fix 2: one process per shape** (`scripts/run_spread.py`). The parent runs
`run_spread.py --child` until every shape of the recipe has rows; each child
times one shape (`SweepOptions.max_shapes = 1`) and exits, which frees what
the compiler keeps. NVFP4's 2116 configs are not in the disk cache yet and
compile fresh in both compile classes (M = 1, M % 16 == 0), so fix 1 alone
would not bound the run. `--in-process` keeps the old behaviour.
- **T_base** (D34, the lowest temperature of the run) is carried from child
  to child in `<out>_<recipe>_thermal.json`, deleted when a new run starts,
  so the cooldown target means what it did.
- **Re-timing** (clock rule) runs in the child that times the last shape,
  as before at the end of the run.
- **Shape order:** one fixed permutation of the whole shape list
  (`shape_order`, seed 0); each child takes the first shape not done. A
  fresh run has exactly the single-process order (last night's: 4096x28672,
  then 32x4096, ...), and a resume keeps it.
- **Sample order within a block:** its own generator per (seed, recipe,
  shape, attempt) (`schedule_rng`).
- A child that exits cleanly without timing its shape (e.g. its input does
  not fit in GPU memory) gets that shape skipped from then on, as the
  single-process sweep skipped it; the run goes on.
- Cost: a process start and loading the configs from the disk cache per
  shape. A whole cached shape took 80 s in-process, so this is at most
  about a minute per shape; to be read off tonight's log.
- Peak per child, measured: the largest Llama shape (8192x28672x4096)
  reaches 6.4 GB during pass 1's checks (the host-side reference), freed
  before timing (1.5 GB); a full timing block adds ~2.5 GB on top of what
  pass 1 leaves. Worst case: a compile class compiled fresh (~4.6 GB, NVFP4
  tonight) on that shape, ~11 GB against 15 GB of RAM. Nothing piles up
  across shapes any more.
- End to end: `run_spread.py --family gemm --quick` ran 3 shapes as 3
  children, each resuming after the last.

**Review (same day, before the restart).** A full check of the change found
four problems, all fixed before any data was taken with it:
1. **Identical sample orders across shapes.** The first version kept one
   generator per process, so every child started from the same state: with
   52 or 51 shapes left, the (config, rep) order came out identical at all
   62,400 positions (`random.shuffle` uses one draw per element whatever
   the list length). The same configs would then sit early or late in every
   block, and any drift within a block would bias them the same way on
   every shape, which RQ3 and RQ4 would read as a real cross-shape effect.
   Fixed by the per-block generator above.
2. **Shape order followed the list.** Reshuffling what is left from the same
   seed gave runs like M = 16, 32, 64, 128 and 512 ... 8192 back to back
   (correlation 0.35 with list position), lining up the time of night with
   shape families. Fixed by the fixed permutation.
3. **No-progress stop.** A shape that could not be set up stopped the recipe
   (exit 3); the budget runner would retry it 3 times and never reach NVFP4.
   Now skipped, as before.
4. **Sidecar paths.** `out.replace(".csv", ...)` returns `out` itself when
   `--out` has no `.csv`; the new code would then have deleted the results
   CSV (thermal file), and the old code overwrote it with the device JSON.
   Both now use `sidecar()` (`os.path.splitext`).

Also changed in the review:
- The raw-Kineto path falls back to the `FunctionEvent` path if it raises (a
  future torch), instead of falling back to the CUDA-event timer for the
  block.
- **Budget rule (D41):** a recipe that resumes with shapes already timed
  measures only part of its work; its hours are now scaled by
  shapes_total / shapes_timed before estimating the next recipe.
- **Launch:** systemd's default OOM policy stops the whole scope when the
  kernel kills one process, which is why last night left no log line. The
  run now starts in a user scope with `OOMPolicy=continue` (no sudo; README,
  `run_gemm_budget.py`): a killed child returns an exit code, and the budget
  runner logs it and retries.

**Does a fresh process per shape change the measurements?** The same full
shapes, 2080 configs, 30 reps, no cooldown (diagnostic runs; the logs are
`results/logs/memprobe*_2026-12-02.log` and `consistency_*_2026-12-02.log`).
Ratio drift is |log| of t / t(fastest) between two runs, what every verdict
is built on:

| comparison | ratio drift median / p90 | within-5% sets (Jaccard) | raw shift |
|---|---|---|---|
| o_proj M=1, fresh vs fresh (3 pairs) | 0.22-0.32% / 0.64-0.76% | 0.92-0.96 | +0.02 to +0.10% |
| qkv M=1, 2nd shape in a process vs fresh | 0.33% / 0.82% | 0.92 | -0.44% |
| 32x4096x4096, last night vs fresh this morning | 0.72% / 1.72% | 0.89 | +0.30% |

- In-process vs fresh is at the level of run-to-run noise; the raw shift
  is a uniform offset that cancels in ratios. No sign the process model
  touches the verdicts.
- Last night's shape vs this morning is 2-3x that noise. Its timing loop
  took the same time (57 s); the swapping hit only attribution, after the
  samples (110 s vs 7 s). The re-time ran without cooldown, starting at 56 C
  against 43 C, on another day: this is the day-to-day effect D43 measures,
  and it is within D43's 2.5% p90 bound. An early, informal D43 data point.

**Effect on the RQs and earlier decisions.** None by design: blocks are
still one shape each, with the same checks (D26, D32), cooldown (D34, T_base
carried across processes), warm-up and clock rule (D14), CUPTI timing (D17)
and randomized order; the crash handling of D28 is unchanged (a lost
context ends the child; the restart resumes without the config). The
pilot's projection (D38/D39) does not include the process start and the
kernel load from the disk cache per shape; the budget rule uses measured
hours for the second recipe, so the cost is counted where it matters.

**Not changed:** the gate, thresholds, timing protocol, reps, what is
measured.

**Tests:** 326 passed, 2 skipped (`results/logs/pytest_d44_review.log`).
New: the identity test above; `max_shapes` with T_base carried over;
`run_spread.py` running a quick quantizer sweep as one process per shape;
the fixed shape order (equal to the single-process order); distinct sample
orders per shape, recipe and attempt; `skip_shapes`; sidecar paths never
equal to the CSV; the budget estimate of a resumed recipe.

**Status.** Built. The overnight run restarts with it on 2026-12-02, from
scratch (last night's two shapes archived, user's call).

---

### D45. The scale layout is a pipeline contract, not a per-config knob

**In short.** The user's critique of D41: in a real pipeline the scale layout
is fixed by whoever writes the scales (the quantizer), and the GEMM must read
what it was given, unless a repack kernel is paid for. Pooling `row` and `swz`
configs in one space lets the per-shape oracle pick a layout a fixed pipeline
cannot use. Now the **layout pipeline** (`row` or `swz`) is a context, like the
recipe: gate group, oracle, static default, random-at-k and RQ1-RQ5 are all
taken within one pipeline. `swz_atom` stays a knob **inside** the swz pipeline:
same producer contract, different load method, a legitimate per-op choice.
**The swz pipeline decides the gate** (user's call); row is reported with the
same numbers. Nothing in the sweep changes.

**Evidence** (last night's archived shapes, full space):
- 4096x28672x4096: the oracle is a `swz_atom` config; the best `row` config
  is **1.315x** slower; the best swz per-element config 1.136x.
- 32x4096x4096: row is the oracle; best swz 1.003x.

So on prefill shapes the pooled oracle could put up to ~1.3x of "config
choice matters" into the gate that is really the layout contract.

**On the critique's specific points:**
- *swz_atom illegal on every small tile:* not quite. `swz_atom` configs are
  never generated where `atom_load_ok` fails, so they are absent, not
  illegal rows; there are 40 of them (row 1020, swz 1020). They never lowered
  a static candidate's coverage. Within the swz pipeline they are 40 of
  1060 configs.
- *Doubled quantizer space vs random-at-k (D41's own caveat):* settled by the
  same change: within a pipeline the quantizer space is 185 again.
- *Separate recipes:* the same idea, implemented as a context column rather
  than new recipe tags, so that recipe still means the number format (RQ3
  compares formats within one pipeline) and no sweep or CSV changes.

**Rules, fixed now:**
- `pipeline` = `LAYOUT_PIPELINE[cfg_LAYOUT]`: row -> row, swz and swz_atom ->
  swz. Data without `cfg_LAYOUT` takes its backend's pipeline
  (`BACKEND_PIPELINE`: Triton -> row, the pre-D41 layout); a new backend
  without either is an error, so it can't be pooled silently. A CUTLASS GEMM
  writes `cfg_LAYOUT = swz`.
- **Gate:** `GATE_GROUP` = (backend, family, recipe, pipeline, shape_set);
  thresholds unchanged. `gate_decides` is true only for the swz pipeline's
  Llama group. A (backend, family, recipe) with no swz rows at all (pre-D41
  data) is decided by what it has. The number of looks stays as D35 set it.
- **RQ2:** units are (context, shape) with the pipeline in the context, so
  each unit has its own oracle and static default; the verdict pools units of
  both pipelines, as it pools recipes: both are deployments someone can run.
- **RQ3:** recipe pairs compared within a pipeline.
- **RQ4/RQ5:** the transfer source is trained only on the target's pipeline
  (a swz CUTLASS target never sees a row Triton config); `rq5_sensitivity`
  likewise. This is what D41 already noted for RQ5.
- **D43 panel:** one panel per (family, recipe, pipeline).
- **Models:** `pipeline` is a context feature for the GBDTs (with
  `cfg_LAYOUT` still a categorical knob).
- **Cross-pipeline result**, descriptive: best swz vs best row per shape.
  That is D41's question ("how much does layout matter") without letting it
  leak into the verdicts. A repack kernel is not modelled.

**Built:** `analysis.py` (`LAYOUT_PIPELINE`, `BACKEND_PIPELINE`,
`GATE_PIPELINE`, `pipeline_of`, `with_pipeline`, gate group, `gate_decides`,
RQ3, legality and noise tables, `rq5_sensitivity`, and `layout_table`: best
swz / best row per shape, printed by `analyze_spread.py`; on last night's two
archived shapes 0.76x and 1.003x), `models.py` (context,
features, transfer source), `repro.py`, `scripts/analyze_spread.py`,
`report.py`. Tests: pipelines as separate units with identical per-pipeline
results; the gate decided by swz with row reported; a target in two pipelines
refused; the transfer source never containing row configs for a swz target;
existing tests that are about other things now use single-pipeline data. 334 passed, 2 skipped
(`results/logs/pytest_d45_d46.log`). README updated (D44-D46).

**Allowed as a protocol change:** no week-5 data exists (D44 archived the
partial run). Thresholds unchanged.

**Status.** Built.

---

### D46. The cooldown guard stops at the warm-idle plateau

**In short.** The user's point: the 5060 Ti's fans don't spin below ~50-55 C,
so after a load the card settles at a warm idle level above T_base + 5 C,
and the guard (D34) mostly waits out its 45 s cap. Now it also stops once
the temperature has fallen less than 1 C over the last 10 s. It records what
ended the wait (`cooldown_stop`: target, plateau, cap, cool, off, no_nvml),
the temperature at the end (`temp_after_cooldown`), and the fan speed before
it (`fan_pct_before_cooldown`, a new NVML reading). This is D39's option 2,
deferred then.

**T_base** is the lowest temperature read in the run, not a cold-boot value:
the run's first reading after hours idle (32 C last night, 36 C in the pilot).
That is what makes T_base + 5 unreachable with the fans stopped.

**Evidence:**
- Last night: after the heavy shape, the guard went from 60 C to 37 C in
  40.5 s (target); after the light one, from 40 C to the 45 s cap, not
  reached.
- Today, on the card (`SweepOptions()` defaults, base 32 C):
  - after 60 s of full load (70 C, fans 44%): target 37 C reached in 33 s;
  - after 30 s of light load (56 C, fans 0%): **plateau** at 47 C after
    13.5 s. The card then sat at 45-44 C for the next 30 s; the old guard
    would have waited 45 s to reach about the same point.
- Starting 2-3 C above the true plateau washes out: the die jumps ~16 C within
  a second of load (D34's cooling curve), so the warm-up sets the timing
  temperature, and the clock rule still decides validity.

**Effect:** up to ~39 min per recipe of waiting removed; the measurement
protocol is otherwise unchanged. New CSV columns (tonight's CSV is new).

**Tests:** plateau stop; still waiting while it cools at 1 C/s; stop reasons;
the new columns in `csv_fields`.

**Status.** Built; in effect from tonight's run.

---

### D47. Transfer at small N_cal: phase-gated residuals, ridge reported

**In short.** The user's critique of D42: a residual GBDT (100 trees, 15
leaves) fit on 1-2 calibration shapes can overfit and do worse than
zero-shot, and without a low-capacity baseline a failure can't be told
apart from "physics doesn't transfer". **User's call: the GBDT residual stays
primary** (it decides RQ4/RQ5, same model family as RQ2); a ridge residual
and a ridge scratch arm are reported alongside. Both residual kinds are
**phase-gated**: the residual is added only on test shapes in a phase
(decode, M <= 64, or prefill: RQ5's definition) that some calibration shape
is in; the others keep the zero-shot prediction.

**How we got here:**
- Each calibration shape is fully swept (~1000 rows), so at N_cal = 1 the
  GBDT does not fit one point; it fits the config response at one shape and
  applies it to every test shape. A constant offset is harmless (selection
  ranks configs within a shape); what hurts is a decode shape's config
  response applied to prefill shapes, the user's example.
- The proposed affine baseline (global scale/shift, compute-vs-memory slope)
  was dropped: any term built from shape-level features is constant within
  a shape, changes no ranking, and scores exactly as zero-shot. The useful
  low-capacity model acts on config-level features.
- The user then proposed GBDT primary with a rule for N_cal <= 2. A plain
  "no residual at N_cal <= 2" was not taken: the verdict is the smallest
  N_cal reaching the share, and zero-shot is already scored at N_cal = 0, so
  that rule could only delay the verdict; it hides the trap without fixing
  it, at an arbitrary cutoff. Phase gating targets the mechanism instead and
  needs no threshold: with calibration shapes in both phases (16 of the 40
  Llama shapes are decode) it is the plain residual.

**Rules, fixed now:**
- Arms per transfer method (`gbdt_phys`, `gbdt_eff`): `transfer`,
  `scratch` (GBDT, **decide**); `transfer_ridge`, `scratch_ridge` (reported).
  `transfer_result(..., residual="gbdt")` is the verdict; `residual="ridge"`
  gives the same numbers for the ridge pair, with `decides = False`.
- **Ridge** (`RidgeResidual`): config-level common features
  (`RIDGE_CONFIG_FEATURES`: tile m/n/k, G, waves, tail CTAs, tail
  utilisation, wave efficiency, occupancy, registers, shared memory, threads
  per CTA, bytes per CTA, scale bytes per row) and their products with
  `log2_ai_over_ridge`, standardised on the calibration rows, missing values
  at the calibration median, `RIDGE_ALPHA = 1.0`. A column constant on the
  calibration rows (AI with one shape) contributes nothing. The capacity
  limit is the linear form (~30 coefficients); alpha only stabilises the
  collinear wave columns. Ridge scratch fits log time (or log efficiency for
  `gbdt_eff`) with the same design.
- **Phase gating** applies to both residual kinds, so the pair stays
  comparable. Scratch arms are not gated (they have no zero-shot to fall
  back on). At N_cal = 0 both transfer arms are the zero-shot model.
- Reported: `residual_applied` per record, `share_residual` per table row.

**Tests** (`tests/test_transfer.py`): the new arm sets; GBDT decides, ridge
reported; on test shapes without the residual, both transfer arms give
exactly the zero-shot regret (and both cases occur in the toy data);
`share_residual` 0 at N_cal = 0 and in [0, 1]; the ridge learns a linear
config effect from one shape (correlation > 0.99 on another) and gives a
constant AI column zero weight.

Full suite: 337 passed, 2 skipped (`results/logs/pytest_d47.log`).

**Allowed as a protocol change:** no CUTLASS or CUDA data exists; RQ4 has
no second card yet.

**Status.** Built.

### D48. Re-timing a config lost to a CUDA context crash

**In short.** The overnight GEMM sweep (2026-12-02/03) lost one point:
nvfp4-rn `m16_n128_k128_g1_w4_s4_swz` (EVICT none) on `llama8b_down`
8192x4096x14336. At 10:43 the GPU stopped responding during its correctness
check (kernel log: RC watchdog, Xid 8, 7 s), the harness recorded a
context-lost row and the shape finished without it (2115/2115, D28).
**User's call: re-time it on another night.** The repro panel (D43)
measures night-to-night drift anyway, so one point from another night is
within what the analysis already accounts for.

**How we got here:**
- Not a kernel bug: run alone the next day on all 10 correctness inputs it
  passed and ran in ~10.1 ms (neighbours on the shape 10-17 ms, mxfp4 9.4
  ms); it ran fine under nvfp4 on every other shape, the largest at 114 ms.
  The only Xid in the kernel log since 2026-11-20.
- At ~3.6x the shape's best config (2.8 ms) it cannot change the winner or
  the top-k.
- Anchor configs (timing ~20 already-timed configs of the shape alongside
  it, to measure the night-to-night offset) were proposed and dropped after
  the user's critique: within the 38-minute overnight block, conditions
  already differ between configs, and the shuffled sample order (each
  config's 30 reps spread over the block) is what keeps drift from
  attaching to configs; the offset is the repro panel's job.

**Rules, fixed now:**
- `run_spread.py --retime-lost` (`SweepOptions.retime_lost`): for each shape
  that is done, the configs with a context-lost row and no re-time row yet
  are timed in one block of just those configs, through the normal path
  (10-input check, cooldown, warm-up, clean flush, CUPTI, 30 reps), as
  `attempt = LOST_RETIME_ATTEMPT` (3). Once per config: a re-time that
  crashes again is recorded and not retried. Runs in one process.
- Analysis (`clock_filter`): attempt-3 rows are a supplement. They never
  decide which attempt a shape keeps (a one-config block as the "latest
  attempt" would drop the other 2115 rows). A supplement row replaces only a
  context-lost row of the same run, shape and config in the kept attempt; it
  never replaces a timed config. Its block must pass the clock rule (same
  thresholds) against the reference of the run's kept blocks, else it is
  ignored and the lost row stays. `clock_table` does not count it as a
  shape re-time.
- Reported: the point is a one-config block from a different night
  (attempt 3 in the data).

**Tests:** `test_lost_retime_replaces_only_the_lost_row`,
`test_lost_retime_never_replaces_a_timed_config_and_obeys_the_clock_rule`
(analysis), `test_retime_lost_times_only_the_lost_config_once` (GPU,
simulated crash). On the real CSV, before the re-time, `clock_filter`
output is identical before and after the change (same rows, same hash).
Full suite: 340 passed, 2 skipped (`results/logs/pytest_d48.log`).

**Allowed as a protocol change:** no gate threshold or clock-rule threshold
changes; the analysis of data without attempt-3 rows is unchanged
(verified on the overnight CSV).

**Status.** Built; the re-time runs the night of 2026-12-03.

### D49. Driver change mid-study: accept 595.112.07, re-time a GEMM panel

**In short.** On 2026-12-07 at 06:04 unattended-upgrade moved the NVIDIA
user-space driver from 595.99.02 to 595.112.07 (kernel module rebuilt, not yet
loaded). NVML then fails ("Driver/library version mismatch") until a reboot.
All GEMM data (overnight sweep 2026-12-02/03, D48 re-time 2026-12-06) is on
595.99.02. **User's call: accept 595.112.07** and check the GEMM data
against it with re-timings, rather than downgrading.

**Rules, fixed now:**
- After the reboot: `check_env.py` (driver 595.112.07, NVML up, reference
  checks bit-for-bit) before any timing.
- Driver re-timing, before the quantizer sweeps, with the D43 panel rule and
  verdict unchanged, in its own folder so the D43 panel (built later from
  both families) is untouched:
  `python scripts/repro_panel.py --dir results/driver_d49 build results/triton_gemm_<gpu>.csv`,
  then `run` once on 595.112.07, then `compare` (run 0 = the 595.99.02 sweep).
- Outcome: verdict "ok" -> the GEMM data stands and the quantizer sweeps
  run on 595.112.07. Verdict "flag" -> stop and report (raw and ratio drift,
  oracle stability) before any sweep; no re-run of GEMM is decided in advance.
  Ratio drift decides, as in D43; raw (absolute) drift is reported, since the
  cost models predict absolute time.
- Every later run's `*_device.json` records the driver (already written by
  `device_info`); the write-up states which data is on which driver. The
  D43 repeats of the GEMM half compare against a 595.99.02 run 0, so they
  include the driver change; reported as such.
- To stop a repeat: NVIDIA packages are to be held from unattended upgrades
  for the rest of data collection (user, needs sudo).

**Allowed as a protocol change:** no gate, clock-rule or repro threshold
changes; no data is altered or dropped.

**Status.** Decided; runs after the reboot.

### D50. D49 panel outcome: accept, after fixing the panel runner

**In short.** The D49 GEMM panel flagged on the median ratio-drift test
alone. Per the user's rule given before the full panel ran ("if it still
flags on the median test alone, accept the data and run the quantizer
sweep"), the GEMM data stands and the quantizer sweeps run on 595.112.07.

**Bug found.** The first D49 run (`results/driver_d49/`, 10:58) timed only the
6 `row` blocks of the 12-block panel: `repro_panel.py run` wrote every block
of a family to one CSV, and the sweep resumes per (backend, family, recipe,
shape), so the `row` block of a shape marked its `swz` block as done (42 of 83
pairs). Fixed: one CSV per panel block (family, recipe, pipeline). The sweep's
own resume key is unchanged (a full sweep times all configs of a shape in one
call). The same bug would have halved the D43 repro repeats.

**Full panel** (`results/driver_d49_full/`, 11:32, same panel.json, 83 pairs):
ratio drift median 0.51% (limit 2 x within-run 0.14% = 0.28%: fails), p90
1.53% (limit 2.5%: passes); raw drift median 0.27%, p90 1.34%; fastest config
unchanged and oracle regret 0 in all 12 blocks (row and swz). The row-only
run gave the same picture (median 0.42%, p90 1.27%).

**Reading.** The median test is strict on this GPU because within-run noise is
very low; drift of ~0.5% is reported in the write-up as the driver effect on
GEMM timings. No threshold changed; no data altered or dropped.

**Status.** Decided (user, 2026-12-07); quantizer sweeps started.

### D51. D43 repro run 1 flags; drift broken down by kernel time scale

**In short.** Repro run 1 (`results/repro/run_20261207_2309_*`, 2026-12-07
23:09, 249/249 configs ok, lowest SM clock 2730 MHz) flags against the sweep:
ratio drift median 0.67% (limit 2 x within-run 0.27% = 0.54%) and p90 5.8%
(limit 2.5%). Oracle changed in 1 of 36 blocks (quant mxfp4-rn-ocp row,
1x4096: regret 7.4%). The user's call: keep the verdict and thresholds as they
are and add a descriptive breakdown of the drift by kernel time scale.

**Breakdown** (`fp4cost/repro.py`, `REPRO_TIME_BINS`): non-oracle pairs binned
by the config's run-0 median time in fixed decades (<10 us, 10-100 us,
0.1-1 ms, >=1 ms), per run pair: n, ratio and raw drift median/p90, within-run
median. Printed by `repro_panel.py compare`, saved to
`results/repro/compare_timescale.csv`. It never enters the verdict. The bins are
decades, not fitted to run 1's data.

**Run 1 by time scale** (ratio drift median / p90; within-run median):
<10 us 5.1% / 15.5% (2.8%), n 42; 10-100 us 0.9% / 3.3% (0.39%), n 77;
0.1-1 ms 0.24% / 0.80% (0.17%), n 53; >=1 ms 0.51% / 1.29% (0.07%), n 41.
The flag comes from the us-scale kernels (decode-size quantizers), where
within-run noise is also highest; from 0.1 ms up the p90 is under 1.3%. The D43
smoke test predicted this.

**Status.** Decided (user, 2026-12-08). Runs 2-3 go ahead under D43 unchanged.

---

## Steps taken

### 2026-11-23 (evening)

- First run on the 5060 Ti. `check_env.py`: sm_120, 36 SMs, 32 MB L2, driver
  595.99, CUDA 13.2, torch 2.15, Triton 3.9. All quantizer recipes matched the
  reference bit-for-bit; MXFP4 GEMM passed; NVFP4 GEMM failed to compile.
- `check_native_path.py`: native block-scaled MMA in SASS (D2).
- Fixed the NVFP4 compile (D1).
- Wrote the week-5 protocol: Llama-shape gate, split-half noise guard, RQ
  criteria (D3, D4, D5). Three analysis choices left open for review.

### 2026-11-24

- Settled the three open choices (D4, D6, D7) and merged to `main`.
- Re-ran `check_env.py`: all six checks pass, NVFP4 GEMM included.
- Updated the README status (it still said "CPU only").
- Built the backend interface (D8) and planned the CUDA backends (D9).
- Built the HTML monitor (D11).
- Read the revised plan; aligned the README timeline and order with it (D10).
- Designed and added the clock rule (D12); decided on unlocked clocks (D13).
- First quick sweep (Triton quantizers, 3 shapes, 20 configs, 10 reps, both
  formats). Two findings: the GPU sat at idle clocks during timing (D14), and
  NVFP4 failed the exact-match check on one shape (D15). Timing numbers from
  this run are not usable.
- Reproduced the NVFP4 mismatch by brute force over seeds, traced it to the
  reference's division on the GPU, fixed it (D16).
- Seeded inputs and 10-input correctness checks in the sweep, plus pytest
  fuzzing with adversarial inputs (D15).
- Measured idle, ramp-up and sustained clocks; added the warm-up and the
  absolute floor (D14); made unlocked clocks the protocol (D13). Re-ran the
  quick sweep: clocks correct. It showed the timer problem.
- Settled the clock floor at 65% of max and removed the idle-reading
  exclusion (D14).
- Switched timing to CUPTI kernel durations and removed the extra kernels the
  wrappers launched inside timed calls (D17).
- Quick sweep with all fixes: correct, warm, CUPTI-timed.
- Reps study: 30 repetitions per config is plenty (D18).

### 2026-11-26

- Code review of `features.py`: occupancy now follows the CUDA occupancy
  calculator and is tested against the driver, which also exposed the wrong
  CTA cap for sm_120 (D19).
- Code review of `models.py`: roofline and intensity features for
  `gbdt_phys`, and the `gbdt_eff` variant (D20).
- `models.evaluate()` now uses the split-half guard, consistent with
  `analysis.py` (D21).
- Illegal static configs on test shapes counted separately; `static_fb`
  baseline; one static ranking for gate and RQ2 (D22).
- RQ2 held-out shapes: shape split decides, projection split reported
  right under it (D23).
- Wave model fit on relative error instead of linear time (D24).
- GBDT knob features encoded by type; categorical knobs supported (D25).
- Tests added from code review: `tests/test_features.py` (which occupancy
  limit binds, wave features at exact multiples and one CTA over, roofline,
  L2 regime boundaries); `evaluate()` on a dirty toy sweep (scattered
  failures, no universally ok config, an all-failed shape, a config ok on 2
  shapes, failed rows with stale times). No bugs found.
- GEMM fuzz over 6 configs and ragged shapes; element-wise GEMM check after
  finding that a whole wrong tile could pass the norm check (D26).
- Strided/misaligned views tested, strided columns refused; sweep failure
  handling tested; lost CUDA context stops the sweep (D27).
- Crash rows for configs that kill the CUDA context; restart resumes the
  shape without them (D28).
- `tests/test_backends.py` runs its interface and sweep tests on every
  registered backend (each on the families it implements); fault injection
  subclasses whichever backend is under test; a new backend must declare its
  kernels per call. Checked with a throwaway GEMM-only backend: all tests ran
  on it, only the undeclared kernels-per-call test failed, as intended.
- Measured L2 eviction hints with Nsight Compute; added them as the GEMM knob
  `EVICT` (D29).
- Narrow scale stores in small-BLOCK_K quantizer configs: kept, feature
  added, layout question opened (D30).
- Quick review fixes: NVML handle via the device UUID (telemetry was silently
  off with UUIDs in CUDA_VISIBLE_DEVICES), SR seed in the backend interface,
  `n_regs` tested against the driver, temp cubin cleanup, `--quick` gate
  guard (D31).
- Whole-project review. Two bugs fixed (D32): sweep checks now poison output
  buffers and cover every GEMM tile; `evaluate()` no longer merges recipes
  that share a shape. Protocol findings raised for decision before the week-5
  run (see open questions): L2 flush state, gate grouping, EVICT cost, decode
  shapes, RQ2/RQ4 definitions.

### 2026-12-01

- L2 flush decided: clean read-only flush, verified with Nsight Compute (D33).
- User proposed a thermal guard; discussed, then measured a cooling curve and
  set the guard from it: T_base + 5 C, 45 s cap, no 60 C floor (D34).
  Chunking of long blocks deferred until GEMM block data; drift now logged.
- Gate grouping decided (D35): pooled Llama shapes per (backend, family,
  recipe); regime breakdown always reported, descriptive only. Logged the
  protection limits of the thresholds and the token-grid dependence.
- EVICT (D36): user proposed top-k from a pilot, then raised selection bias in
  RQ2, EVICT x tile interactions and protocol complexity; dropped. Fixed
  stratified subset designed, then the user proposed the full cross: adopted
  (estimated ~40 min of timing per recipe), subset kept as the fallback if the
  quick sweep costs > 3x the estimate.
- Decode shapes (D37): user proposed M = 1, 16, 64 from the 16-row MMA tile;
  confirmed with ptxas, verified the wrapper and checks at small M (10,240
  checks, 0 failures), added 32 too, for both families; decode counts in the
  gate (40%). `--quick` now spans smallest to largest shape.
- Tests: 232 passed, 2 skipped (`results/logs/pytest_d33_d34.log`). Quantizer
  quick sweep smoke run with the new columns (`results/logs/smoke_d33_d34.log`).
- Sized pilot (D38): user proposed two extreme shapes, full space, 30 reps;
  agreed with changes (M = 1 compiles separately from M % 16 == 0; both blocks
  stress CUPTI equally; new timing columns and a per-sample trace; quarantine;
  rules fixed before the run). Built `scripts/pilot_cost.py`; smoke test passed.
  Tests: 243 passed, 2 skipped (`results/logs/pytest_d38.log`).
- Pilot run (D38): no chunking, compile fine, attribution OK, timing 1.2x over
  the D36 limit. User accepted ~8.4 h with a 10 h ceiling (D39); time-cutting
  options logged.
- "Within 5%" (D40): user proposed RQ2's share criterion for RQ4 and Llama-set
  scoring; agreed with the four-case verdict, the k = 1..64 grid (user's), and
  stress shapes kept in training and reported on the side. Built and tested.
- Scale layout (D41): feasibility check on the GEMM (native, bit-exact,
  rankings change); user chose layout as a knob on every config and a 21 h
  budget rule for the overnight sweep. Built, with the quantizer side and a
  budget driver; quantizer feasibility: layout near-neutral.
- RQ5 (D42): user drafted it, critiqued (no shared knobs, k doing two jobs,
  straw-man scratch, 75% vs 80%, between-phase rho); user split N_cal from k,
  which also settles RQ4's "measurements". Built transfer evaluation and
  verdicts; nothing measured yet.
- Day-to-day reproducibility (D43): user chose a small fixed panel re-timed
  on different nights at different hours. Panel rule and verdict fixed;
  script built.

### 2026-12-02

- Overnight GEMM run (D41) killed out of RAM at 01:07, two shapes done.
  Measured where the memory went (profiler event objects, compiler memory
  never freed); attribution now reads raw Kineto events, verified identical
  on a full 62,400-sample shape; each shape runs in its own process (D44).
- Review of D44 (user's request): found and fixed identical sample orders
  across child processes, list-ordered shapes, a stop on unset-up shapes,
  and sidecar paths that could clobber the CSV; budget estimate scaled for
  resumed recipes; OOM-tolerant launch scope. Measured fresh-process vs
  in-process timing: at run-to-run noise.
- Layout as a pipeline contract (D45, user's critique): row and swz are
  separate contexts; swz decides the gate. Cooldown plateau stop (D46),
  measured on the card. D42 small-N_cal critique logged as an open question.
- Transfer at small N_cal (D47): GBDT residual stays primary (user's call),
  ridge pair reported; both residuals phase-gated instead of a N_cal <= 2
  cutoff. Built and tested.

### 2026-12-03

- Overnight GEMM run done at 14:18 (15.1 h of the 21 h budget): mxfp4-rn
  52 shapes x 2080 configs in 7.0 h, nvfp4-rn 52 x 2116 in 8.1 h; no clock
  rule rejections, lowest SM clock 2700 MHz. One nvfp4 config lost to a
  GPU hang (Xid 8); re-run alone it is correct and normal speed (D48).
- Lost-config re-time (D48): user's call to re-time it on another night;
  anchor configs dropped after the user's critique. Built and tested.

### 2026-12-06/07

- D48 re-time done (2026-12-06): ok on 10 inputs, 10.42 ms, clean clocks
  (2790 MHz); merged as attempt 3; GEMM gate numbers unchanged.
- Unattended-upgrade moved the driver to 595.112.07 overnight; NVML down until
  reboot. User accepts the new driver with a GEMM re-timing check (D49).

### 2026-12-07 (afternoon)

- Quantizer sweeps done on 595.112.07 (`quant`, `had_quant`; all configs ok,
  no clock re-times). Gate over all families: FAIL in every family (swz/llama
  medians 1.004-1.109, p90 1.029-1.167); log in
  `results/logs/analyze_spread_all_2026-12-07.log`.
- The rule's fallback (vLLM PR) is gone: the upstream PR was closed by its
  author (SM120 now has CUTLASS, FlashInfer b12x and B12X NVFP4 backends). User's
  call: no PR work; next are the D43 repro repeats, then the final report and
  opening the repo.
- D43 panel built from the three sweeps: `results/repro/panel.json`, 36 blocks
  (3 families x 2 recipes x row/swz x 3 shapes), 249 configs; fixed from now on.
  The GEMM half compares against a 595.99.02 run 0 (D49).
- D43 repro run 1 (23:09): all ok; verdict flag, driven by <10 us kernels;
  time-scale breakdown added, descriptive only (D51).

### 2026-12-08

- D43 repro run 2 (08:36, morning): 249/249 ok, lowest SM clock 2715 MHz.
  Verdict over all 3 runs: flag (ratio drift median 0.65%, p90 5.9%). Same
  pattern as run 1: <10 us p90 12-15%, 10-100 us 2.7-3.3%, >=0.1 ms <=1.5%.
  Oracle changed in 3 more blocks (regret <=2.5%: quant nvfp4 1x4096 row/swz,
  had_quant mxfp4 swz 512x4096).

### 2026-12-09

- D43 repro run 3 (17:34, afternoon): 249/249 ok, lowest SM clock 2707 MHz.
  Verdict over runs 1-3 (23:09, 08:36, 17:34): flag (ratio drift median
  0.64%, p90 6.3%; within-run median 0.28%). Same pattern: <10 us p90
  11-20%, 10-100 us 3-6%, >=0.1 ms <=1.2%. Oracle changed in 6.9% of
  block-runs; all GEMM blocks stable; max regret 14.0% on quant mxfp4 swz
  1x4096 (~2 us kernels), others <=7.4%. Thresholds unchanged. Panel complete.
- A run at 09:27 the same morning was dropped from the panel (user's call):
  too close to run 2's slot for D43's "different hours". Kept in
  results/archive/repro_run_20261209_0927_morning_dropped/ (249/249 ok).
  Descriptive only, 4 runs: flag, median 0.62%, p90 6.5%, oracle changed
  8.3%, max regret 14.0% (results/logs/repro_compare_4runs_descriptive_2026-12-09.log).

---

## Open questions

- None at the protocol level as of D49. The Triton GEMM sweep is in
  (2026-12-03; lost config re-timed 2026-12-06, D48). D49 GEMM
  re-timing done (D50: accepted); quantizer sweeps done, gate fails in all
  families; D43 panel built, runs 1-3 all flag on us-scale kernels (D51), panel complete. Waiting on data: the
  CUTLASS/CUDA backends (RQ5, D42).

