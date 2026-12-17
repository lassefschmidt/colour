Delta E runtime and gradient accuracy
=====================================

Published gradient fix
----------------------

The `feature branch at d45b2c880 <https://github.com/lassefschmidt/colour/commit/d45b2c880aecd754c2656577ccc607736bf5380b>`_
improves gradients for CIE94, CIEDE2000 and CMC. It passed **3,882 of 3,882**
smooth distance-gradient checks. The upstream baseline passed 2,426.

Compared with the first fix that passed these checks, whole-image calls
were **2.25× faster for distances alone** and **1.60× faster with gradients**.
These are geometric means of the before/after time ratios for 108 and 84
matched configurations respectively. They cover both frame sizes and
precisions, all three methods and all supported modes common to both fixes.

Download `runtime.html <runtime.html>`_ and open it locally in a modern
browser. It works offline. Choose an image size and precision, then hover
over a commit to compare all three methods. The `timing CSV <runtime.csv>`_
also includes paired forward measurements. See the `PyTorch guide
<pytorch.rst>`_ for CPU compilation and CUDA Graph capture.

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

Why the results still apply
~~~~~~~~~~~~~~~~~~~~~~~~~~~

We consolidated 24 feature commits into seven. **We reused the existing
timings and gradient checks without rerunning either.** At both comparison
points the old and new commits have identical Git trees. This verifies
every tracked file, path and file mode across the repository.

* **Before speedups** moved from ``0a4531d5c`` to ``36dfcfccb``.
  Both have tree ``9a234f5733e653fa40e38464c1d5caa4d068feec``.
* **After speedups** moved from ``5da7cb896`` to ``d45b2c880``.
  Both have tree ``dc30a16b1eaf640081bad833d3b8934620b933a6``.

The original runs predate the rebase onto the merge of PR #1432.
The measured baseline (``7d07ef794``) differs from #3 only in test
configuration and a docstring. Its entire ``colour/difference`` directory
is identical. The measured optimized revision (``e07d903b6``) has the
same complete tree as #4. The figures, CSV and runner now use the
consolidated commit IDs. The benchmark branch adds one commit containing
only the benchmark files.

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

Gradient accuracy
-----------------

The audit compares first derivatives with an independent mpmath calculation.
It checks all six Lab coordinates and three combined directions at three
shrinking step sizes. Different one-sided slopes identify points where the
derivative is undefined. A smooth evaluation fails if any direction misses
the tolerance of 0.05% plus allowances for rounding and subnormal flushing.

The table counts failures or NaNs once per pair, method, precision and
autodiff configuration. The last two rows count undefined gradients.

==========================================================  ===========  =======  =========
Check                                                       Evaluations  #2       #4
==========================================================  ===========  =======  =========
Distance outside reference tolerance                              4,338       84          0
Smooth distance gradient fails a numerical check                  3,882    1,456          0
Smooth distance gradient contains a NaN                           3,882      698          0
Smooth squared-distance gradient fails a numerical check          4,134    1,708          0
Smooth hue gradient fails a numerical check                       3,786    1,429          0
Distance gradient contains a NaN at an exact match                  252      252          0
Distance gradient contains a NaN at another singularity             204      144        204
Hue gradient contains a NaN at a singularity                        552      164        552
==========================================================  ===========  =======  =========

At identical finite Lab inputs, distance has a cusp. The feature branch
returns a zero gradient by convention, matching the first derivative of
the squared distance. At other singularities it deliberately returns NaN
for the six components of an undefined gradient. These checks cover first
derivatives only.

Reproduce the gradient checks
-----------------------------

Start with four CPU cases. Each audit needs a new, empty output directory.

.. code-block:: bash

    python -m utilities.delta_e_benchmark.audit --output ../delta-e-quick \
        --backends numpy torch --dtypes float32 --methods CIE2000 \
        --baselines develop --categories ordinary near_match --forward-size 0
    python -m utilities.delta_e_benchmark.report ../delta-e-quick

For the published checks, allow about 3 GiB for output. The audit imports
the current implementation and reads the two historical formulas from Git
at ``4e0015060`` and ``ac50a2548``. It covers 133 named pairs, ordinary
seeded pairs and exactly opposite hues. JAX runs eagerly and under JIT.
For CPU only, omit ``jax-cuda`` and ``torch-cuda`` in all three commands
that specify backends.

.. code-block:: bash

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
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
baselines. It had zero reference, smooth-gradient and exact-match failures.
Status 2 indicates a backend error. The report command summarizes the
observations for one baseline at a time, defaulting to #2.

Use ``gradients.csv`` for directional derivatives, ``observations.jsonl`` for
the inputs and reference calculations, and ``metadata.json`` for the Git
revisions, source hashes and device settings. All 72 trainable CMC weight
checks and 42 numerical fingerprints passed. Exact fingerprints can vary
with library versions and hardware.

Measurement environment
-----------------------

The recorded runs used Linux, an Intel Core i9-14900K and a shared
NVIDIA RTX 5000 Ada. Python was 3.14.10 with NumPy 2.5.5, mpmath 1.4.1,
array-api-compat 1.16.0, array-api-extra 0.12.0, JAX/jaxlib 0.12.1,
PyTorch 2.15.0+cu132 and CuPy 14.2.0. JAX had 64-bit support enabled.
We pinned JAX to eight physical performance cores and other workers to
one performance core. The runner sets OpenMP and OpenBLAS to one thread.
CPU affinity and GPU sharing can affect the timings.
