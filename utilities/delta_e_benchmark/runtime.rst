Delta E runtime and gradient accuracy
=====================================

Module consolidation
--------------------

The `consolidated implementation at 644861ad5 <https://github.com/lassefschmidt/colour/commit/644861ad5db31cbe518b21a6f88f077e5e0d2cca>`_
keeps each formula and its analytical derivatives in ``delta_e.py``.
The private ``_delta_e_evaluation.py`` handles backend dispatch, batching,
precision and automatic differentiation. The comparison uses the
`previous PR revision at 250f1bff6`_ as its baseline.

**Gradients.** All 3,966 smooth distance gradients passed the numerical
check. At singularities, all 6,900 defined partials passed and all 4,908
undefined partials returned NaN. The two revisions produced byte-identical
``observations.jsonl``, ``gradients.csv`` and ``forward.csv`` files. Counting
each observation once across the two historical baselines gives 38,038
values and 195,624 Lab partials, including undefined entries.
See `Gradient accuracy after review`_ for the other checks.

**Runtime.** On 31 December 2026 we repeated all 432 measurements from
22 December on the same machine. Across the image cases, the geometric
mean time increased **0.16% for distances** and **0.15% with gradients**.
The table compares the consolidated code with the previous PR revision.

=================  ===================  =====  ==============
Workload           Gradients            Cases  Time change
=================  ===================  =====  ==============
1080p and UHD      Off                    120          +0.16%
1080p and UHD      On                      96          +0.15%
1080p and UHD      Off (paired)            72          -1.71%
Single Lab pair    Off                     60          +0.92%
Single Lab pair    On                      48          +0.34%
Single Lab pair    Off (paired)            36          +1.75%
=================  ===================  =====  ==============

The `consolidation CSV <consolidation.csv>`_ pairs all 432 medians by
backend, execution mode, precision, workload and method. Positive changes
mean longer runtimes. Each configuration has equal weight in the geometric
mean of the time ratios. The image rows include 1080p and UHD. The
additional forward measurements labelled **Off (paired)** use the batching
of the gradient worker and are counted separately.

**Individual timings.** Of 432 cases, 38 changed by at least 10% in
either direction. We repeated 34 of those cases plus the compiled CMC
case below, running the previous revision first and then reversing the
order. The last six CSV columns give the number of calls per median,
all four medians and the geometric mean change across the two rounds.
Blank columns indicate that no two-round comparison was completed.
The table above uses the full runs only.

For compiled PyTorch on CPU, CMC with gradients took 796.65 ms on
``250f1bff6`` and 797.89 ms on ``644861ad5`` for a 1080p float64 image
(+0.16%). The two nine-call comparisons gave 799.79 vs 793.50 ms and
783.20 vs 798.31 ms, respectively. The earlier slowdown relative to
#4 predates consolidation.

No slowdown of 10% or more appeared in both the full run and the
two-round average for the cases we repeated. Individual measurements
can vary substantially. For example, eager PyTorch CPU CIE94 gradients
on 1080p float32 took 14.3% less time in the full run and 16.1% more
in the repeats. Four eager PyTorch CPU float64 gradient cases had
increases of 11–26% in the full run without completed repeats. These
were 1080p CMC and all three UHD methods. The aggregate results do not
rule out a change for any particular workload.

Download `runtime.html <runtime.html>`_ and open it locally. Select #4 to
see the two PR revisions for the selected gradient mode. The plotted
series and `original timing CSV <runtime.csv>`_ retain their historical
values. See `Compiled CMC after review`_ for the earlier slowdown and
`NumPy UHD comparison with develop`_ for the cost of the hue checks.

Original timing revisions
-------------------------

The `feature branch at d45b2c880 <https://github.com/lassefschmidt/colour/commit/d45b2c880aecd754c2656577ccc607736bf5380b>`_
improves gradients for CIE94, CIEDE2000 and CMC. It passed **3,882 of 3,882**
smooth distance-gradient checks. The upstream baseline passed 2,426.

Compared with the first fix that passed these checks, whole-image calls
were **2.25× faster for distances alone** and **1.60× faster with gradients**.
These are geometric means of the before/after time ratios for 108 and 84
matched configurations respectively. They cover both frame sizes and
precisions, all three methods and all supported modes common to both fixes.

See the `PyTorch guide <pytorch.rst>`_ for CPU compilation and CUDA Graph
capture.

What changed
------------

Subtracting nearly equal chromas can discard the small difference needed
for a useful gradient. The fix preserves that difference, handles exactly
opposite hues consistently and defines the slope at an exact match.
It reuses intermediate values and avoids recording a second backward graph
for the distance. Forward-only calls skip derivative work, including inside
PyTorch's ``no_grad`` context.

For example, on JAX JIT CUDA a 1080p float64 CIEDE2000 frame with gradients
took **25.05 ms** with the first fix and **19.50 ms** after optimization.
The upstream baseline took **7.87 ms**. Its gradients fail some of the
numerical checks below.

Revisions in the figures
------------------------

====  ==================  ===========  =========================================
Key   Label               Revision     What the revision represents
====  ==================  ===========  =========================================
#1    v0.4.7              a3bfe3496    Released implementation, NumPy only
#2    develop             4e0015060    Upstream snapshot before PR #1432
#3    Before speedups     36dfcfccb    Feature commit 3, corrected gradients
#4    After speedups      d45b2c880    Feature commit 7, all optimizations
====  ==================  ===========  =========================================

History of the original timings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When we consolidated 24 feature commits into seven, we kept the original
timings and gradient checks for #3 and #4. The old and new commits have
identical Git trees at both comparison points.

* **Before speedups** moved from ``0a4531d5c`` to ``36dfcfccb``.
  Both have tree ``9a234f5733e653fa40e38464c1d5caa4d068feec``.
* **After speedups** moved from ``5da7cb896`` to ``d45b2c880``.
  Both have tree ``dc30a16b1eaf640081bad833d3b8934620b933a6``.

The original runs predate the rebase onto the merge of PR #1432.
The measured baseline (``7d07ef794``) differs from #3 only in test
configuration and a docstring. Its entire ``colour/difference`` directory
is identical. The measured optimized revision (``e07d903b6``) has the
same complete tree as #4. The figures, CSV and runner now use the
consolidated commit IDs. The later gradient audit uses the updated PR code.

NumPy UHD comparison with develop
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The original CSV includes develop as revision #2. For float32 UHD, #2
and #4 took 195.22 and 180.74 ms for CIE94, and 531.27 and 526.31 ms
for CMC. The headline speedups compare #3 and #4.

The following separate check uses the develop revision and PR revision
from the review, followed by the updated PR. Each cell gives two medians
in milliseconds from five calls each. The second pass reversed the order
of revisions. The direct public functions received full, seeded float32
UHD arrays with Array API dispatch and caching disabled.

=========  ==================  ==================
Revision   CIE94               CMC
=========  ==================  ==================
fd4f08c8e  250.78 / 226.68     626.01 / 573.58
923742e8f  191.99 / 188.58     541.01 / 521.14
250f1bff6  196.82 / 192.42     549.87 / 540.08
=========  ==================  ==================

Both PR revisions ran faster than develop in these two passes. The
updated PR took 2–3% longer for CIE94 and 2–4% longer for CMC than the
reviewed revision on this machine.

In two separate profiled runs on 250f1bff6, the median combined share
of ``_directions`` and ``_hue_cross_sign`` was 24.0% / 26.2% for CIE94
and 8.7% / 8.7% for CMC. The helpers also identify neutral colours and
collinear hues. Time in these functions includes necessary work. These
measurements use Python 3.14.7 and NumPy 2.5.5 on one logical CPU of the
same i9-14900K. Cache sizes and CPU sharing can affect relative timings.

To repeat, set ``PYTHONPATH`` to the benchmark checkout and run
``python -m utilities.delta_e_benchmark.hue_orientation`` from each
revision's checkout. Use ``--profile`` on the PR revisions to time the two
helpers. Keep OpenMP and OpenBLAS at one thread and use the same CPU
affinity across runs.

Compiled CMC after review
~~~~~~~~~~~~~~~~~~~~~~~~~

On 22 December 2026 we repeated all 432 measurements for **After speedups**
using the `previous PR revision at 250f1bff6`_. Only one change of at least 10%
persisted in direct comparisons with #4. **Compiled PyTorch on CPU took
23.4% longer** to compute CMC distances and both Lab gradients for a
1080p float64 frame. The figures and CSV retain the original #4 measurements.

===================================  ===========  ===========  ==========
Median time per frame                #4           250f1bff6    Change
===================================  ===========  ===========  ==========
Full benchmark, three calls          645.47 ms    796.65 ms    +23.42%
Nine calls, #4 first                 644.82 ms    800.09 ms    +24.08%
Nine calls, updated revision first   633.89 ms    775.57 ms    +22.35%
===================================  ===========  ===========  ==========

These timings exclude compilation. The follow-up rounds used the same
seeded inputs and one CPU thread. To check this case, run the following
command in each revision's checkout with the benchmark branch on
``PYTHONPATH``. The worker reports seconds. Use the row with gradients on.

.. code-block:: bash

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export COLOUR_SCIENCE__DEFAULT_FLOAT_DTYPE=float64
    python -m utilities.delta_e_benchmark.pytorch_cpu --method CMC --workload 1080p

Reproduce the timings
---------------------

Use a full clone of ``benchmark/delta-e-gradients``. Run commands from the
repository root. Fetch the upstream release tag for #1, which is outside
the fork's branch history. To set up a CPU environment and compare all
four NumPy implementations, run the following commands.

.. code-block:: bash

    git fetch https://github.com/colour-science/colour.git tag v0.4.7
    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[array-api]' mpmath torch jax
    python -m utilities.delta_e_benchmark.runtime --versions 1 2 3 4 \
        --backends numpy --dtypes float32 --method 'CIE 2000' \
        --workload single > ../delta-e-quick.csv

For the full comparison, install CUDA builds of JAX, PyTorch and CuPy
compatible with the device. Omit ``cupy jax-cuda torch-cuda`` for CPU only.
The runner creates temporary Git worktrees and runs one process at a time.
It writes CSV to standard output and progress to standard error.

.. code-block:: bash

    python -m utilities.delta_e_benchmark.runtime --versions 1 2 3 4 \
        --backends numpy jax torch cupy jax-cuda torch-cuda \
        > ../delta-e-runtime.csv

To reproduce the module comparison, use the same workers with the two
additional revisions. The output contains one row per revision and
configuration. Match rows by all columns except version, revision and
median time. Use the same CPU affinity for both revisions of each worker.

.. code-block:: bash

    python -m utilities.delta_e_benchmark.runtime --versions review consolidated \
        --backends numpy cupy jax-cuda jax torch-cuda torch \
        > ../delta-e-consolidation.csv

Each call compares two seeded Lab arrays already on the target device.
The workloads are a single pair, 1080p (1920 × 1080) and UHD (3840 × 2160),
each in float32 and float64. The plots share one logarithmic scale in
milliseconds. Lower is faster.

* **Off** returns distances. NumPy and CuPy support this measurement only.
* **On** returns distances and differentiates their sum with respect to both
  Lab inputs. Each pixel is independent, so each pair yields six derivatives.
* **Off (paired)** in the CSV repeats the call without the reverse pass under
  the same input and batching conditions as **On**. Eager UHD gradient runs
  use 120 rows per call to limit memory. The timer covers the whole frame.

The timer waits for device completion and excludes warmup, compilation and
capture. Single pairs use 31 calls. Most image medians use three calls.
JAX JIT CUDA paired runs and JAX JIT CPU CIEDE2000 forward runs use 13
calls per frame. For eager and graph PyTorch CUDA timings the runner takes
the median of three independent runs of 31, 7 and 5 calls for single pairs,
1080p and UHD respectively. Graph replay includes input and output copies.
The runner checks replay against eager results for both input orders.
Revision #3 cannot capture a CUDA Graph.

For a separate CIEDE2000 latency and peak tensor memory check at 1,000
and 10,000 pairs, run ``python -m utilities.delta_e_benchmark.small_batches
--backend torch``. Use ``torch-cuda``, ``jax --mode jit`` or
``jax-cuda --mode jit`` for the other devices. Memory is measured on PyTorch.

Gradient accuracy after review
------------------------------

The `previous PR revision at 250f1bff6 <https://github.com/lassefschmidt/colour/commit/250f1bff6613c7b01ca1dbb6eab4eef780d3bb86>`_
and `consolidated implementation at 644861ad5`_ gave the same results.
The audit checks individual Lab partials even when the full gradient is
undefined. The original report skipped the whole pair in that case.

The independent mpmath calculation checks six coordinates and three
combined directions at three shrinking step sizes. A smooth pair fails
if a direction exceeds the relative tolerance of 0.05% plus allowances
for rounding and backend subnormal flushing. The smooth rows count
each pair, method, precision and autodiff configuration once.

==========================================================  ===========  =======  =========
Check                                                       Evaluations  #2       644861ad5
==========================================================  ===========  =======  =========
Distance outside reference tolerance                              4,446       84          0
Distance gradient contains NaN at a smooth input                  3,966      698          0
Smooth distance gradient fails a numerical check                  3,966    1,456          0
Smooth squared-distance gradient fails a numerical check          4,218    1,708          0
Smooth hue gradient fails a numerical check                       3,834    1,429          0
Nonzero or nonfinite distance gradient at a match                   252      252          0
Smooth partial fails at a singularity                             6,900      891          0
Undefined partial lacks NaN at a singularity                      4,908    3,236          0
==========================================================  ===========  =======  =========

The last two rows count individual coordinates across the scalar,
squared scalar, diagnostic components and CIEDE2000 intermediates at
singularities. At an exact match the scalar distance has a cusp and the
chosen first-order Lab gradient is zero. That convention is checked
separately. A coupled directional derivative at a singularity need not
equal the sum of its coordinate partials, so these directions remain
diagnostic there.

For example, with CIEDE2000 inputs (50, 0, 10) and (55, 0, -20), the
first ``a*`` crosses a hue jump. Its partial is NaN. Varying the first ``b*``
keeps the hues opposite and gives a partial of 0.8019034791. The
corresponding second ``b*`` partial is -0.5438215759. The updated audit
fails if either finite partial is discarded or the jump is unmarked.

Compared with the audit of ``923742e8f`` on the original 133 pairs,
6,276 gradient entries changed from NaN to a finite value. Of these,
756 were distance partials, 756 were squared-distance partials and 4,764
were diagnostic partials. Every previously finite entry stayed finite.
The comparison uses identical input values and counts each backend,
mode and precision once, without duplicating results across baselines.

Three additional pairs cover opposite hues on the other axis, a mean hue
of zero and two hues aligned on the positive ``b*`` axis. At the red
wrap the rotation term can create tiny persistent gaps between one-sided
slopes. Two finer steps separate these gaps from truncation error.

Reproduce the gradient checks
-----------------------------

Start with four CPU cases. Each audit needs a new, empty output directory.

.. code-block:: bash

    python -m utilities.delta_e_benchmark.audit --output ../delta-e-quick \
        --backends numpy torch --dtypes float32 --methods CIE2000 \
        --baselines develop --categories ordinary near_match --forward-size 0
    python -m utilities.delta_e_benchmark.report ../delta-e-quick

The full run requires mpmath and about 3 GiB for output. The audit imports
the current implementation and reads the two historical formulas from Git
at ``4e0015060`` and ``ac50a2548``. It covers 136 named pairs, ordinary
seeded pairs and exactly opposite hues. JAX runs eagerly and under JIT.
For CPU only, omit ``jax-cuda`` and ``torch-cuda`` in all three commands
that specify backends.

.. code-block:: bash

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export JAX_ENABLE_X64=True XLA_PYTHON_CLIENT_PREALLOCATE=false
    python -m utilities.delta_e_benchmark.audit \
        --output ../delta-e-full --attributes --jit \
        --backends numpy jax jax-cuda torch torch-cuda
    python -m utilities.delta_e_benchmark.report ../delta-e-full
    python -m utilities.delta_e_benchmark.weights \
        --backends jax jax-cuda torch torch-cuda > ../delta-e-weights.csv
    python -m utilities.delta_e_benchmark.fingerprints \
        --backends numpy jax jax-cuda torch torch-cuda

**Interpreting the exit status.** The full audit returned 1 because the
corrected formulas differ from historical outputs. Inspect ``summary.txt``
before interpreting a nonzero result. The recorded run had 27,306 seeded
differences at exactly opposite hues and 40 scalar differences across both
baselines. It had zero reference, smooth-gradient, singular-coordinate and
exact-match failures. Status 2 indicates a backend error.
The report command summarizes the observations for one baseline at a time,
defaulting to #2.

Use ``gradients.csv`` for directional derivatives, ``observations.jsonl`` for
the inputs and reference calculations, and ``metadata.json`` for the Git
revisions, source hashes and device settings. All 72 trainable CMC weight
checks passed. The 42 fingerprints include the additional pairs and the
updated singular partials. Both revisions matched all 42. Exact fingerprints
can vary with library versions and hardware.

Measurement environment
-----------------------

The recorded runs used Linux, an Intel Core i9-14900K and a shared
NVIDIA RTX 5000 Ada. Python was 3.14.10 with NumPy 2.5.5, mpmath 1.4.1,
array-api-compat 1.16.0, array-api-extra 0.12.0, JAX/jaxlib 0.12.1,
PyTorch 2.15.0+cu132 and CuPy 14.2.0. JAX had 64-bit support enabled.
The original timings and consolidation check used eight performance
cores for JAX and one for other workers. The full gradient audit used
eight performance cores. The runner sets OpenMP and OpenBLAS to one thread.
CPU affinity and GPU sharing can affect the timings.
