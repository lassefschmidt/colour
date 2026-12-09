DO NOT MERGE — Delta E review benchmark
=======================================

This benchmark compares Colour's CIE94, CIEDE2000 and CMC distances and their
gradients against an independent high-precision implementation. It also
checks the squared distance, the reported lightness, chroma and hue differences,
and each public CIEDE2000 intermediate when requested.

Results against upstream develop
--------------------------------

Each evaluation uses one Lab pair, method, precision and autodiff configuration.
A smooth gradient fails once if any of the six Lab coordinates or three
combined directions disagrees with the numerical derivative. Selecting only
the develop baseline counts each evaluation once.

==========================================================  ===========  =======  =========
Check                                                       Evaluations  Develop  Candidate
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

At identical finite Lab inputs the raw distance has a cusp. The candidate
uses a documented zero first derivative there. Its square has numerical
slope zero in all tested directions, and backward returns zero in all 252
evaluations.

The last two rows count an evaluation if any Lab gradient component is NaN.
In all 204 singular distance evaluations and all 552 singular hue evaluations,
the candidate returned NaN for all six components (L*, a* and b* for each
colour). This marks the full gradient of that particular output as undefined.
An individual partial derivative can still exist. For example, when two
nonzero chromatic vectors point in the same direction, rotating one either
way increases the unsigned CIE94 or CMC hue difference. Its left and right
angular slopes therefore have opposite signs. Changing L* alone in either
colour leaves the hue difference unchanged, so the corresponding lightness
partial is zero even though backward reports NaN.

Across 420,000 ordinary seeded distance evaluations, the candidate and develop
were bit-identical. Across 140,000 seeded CIEDE2000 evaluations at exactly
opposite hues, develop missed the high-precision reference 13,653 times.
The candidate agreed within tolerance on all 140,000. These counts repeat
10,000 Lab pairs across precisions and execution modes. Counting both upstream
baselines, the full audit recorded 27,306 historical differences in 1,680,000
seeded comparisons, all in this opposite-hue group. It also recorded 40 named
scalar differences from the historical formulas. This accounts for the full
run's exit code of 1. Candidate reference and smooth-gradient checks passed.

Examples worth reproducing
--------------------------

* **Exactly opposite hues.** For (50, 7, 12) and (55, -14, -24), develop gave
  32.14720 on NumPy float64. The candidate and the independent formula give
  30.13455. Rounding had put the hue separation just above 180 degrees,
  selecting the other arc. For (50, 2, 34) and (55, -4, -68) on JAX and
  PyTorch float64 CUDA the corresponding values are 48.38592 and 55.39260.
  The tie rule is given in the `ISO/CIE 11664-6:2022 formula`_ and in
  equations 10 and 14 of `Sharma, Wu and Dalal`_. The authors also publish
  a distance of 4.8045 for pair 14 in their `supplementary data`_.
* **A step beside an exact match.** Start both colours at the float32 Lab
  (50, a, 2a), with a = 1e-20. Increase the second a* to its next float.
  CIEDE2000 gives a distance of 1.21169e-27. The second a* slope is +1.5
  and the first b* slope is +8.49897e-22. The tests also reverse the pair,
  step b*, and vary the chroma scale. At equal float64 Lab (50, 1e-310,
  2e-310), signed CIEDE2000 dH is zero and its first Lab gradient is
  (0, 1.2, -0.6).
* **A square outside float64.** For CMC at (1e200, 10, 20) and
  (-1e200, 12, 18), the square is about 1.85546e399. Float64 returns
  infinity for the value. The first L* derivative is +1.85546e199 and
  backward recovers it. The benchmark checks representable slopes even
  when their function value overflows.
* **A trainable CMC weight.** Keep both Lab inputs fixed at
  (50, 1e-12, -2e-12) and increase the second a* by one float64 step.
  At chroma weight c = 1e15, the distance is 2.83116e-28 and its derivative
  with respect to c is -7.07790e-74. The separate weight check compares both
  numbers with mpmath. It includes radial, angular and ordinary pairs at
  c = 1 and c = 1e15 in both precisions.
* **The CIEDE2000 lightness weight.** Set one L* to 50 and the other to
  the next float32 above 50. The weight rounds to 1. Its partial derivative
  with respect to either L* is +6.39744e-9. Stepping below 50 gives the
  negative slope. The test also runs with float64 disabled in JAX.

.. _ISO/CIE 11664-6:2022 formula: https://www.iso.org/standard/82662.html
.. _Sharma, Wu and Dalal: https://doi.org/10.1002/col.20070
.. _supplementary data: https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/dataNprograms/ciede2000testdata.txt

Run the benchmark
-----------------

Start at this benchmark commit in a full Git clone. The candidate is its
parent (``git rev-parse HEAD^``). The two upstream baselines are develop at
``4e0015060`` and PR 1432 at ``63e9dc783``. Both are ancestors of the
candidate. The runner loads each revision's ``delta_e.py`` from Git and uses
the checkout's shared Colour utilities. Run from the repository root so
Python imports this checkout. A small CPU comparison takes these commands::

    python -m venv .venv
    . .venv/bin/activate
    python -m pip install -e '.[array-api]' mpmath torch
    python -m utilities.delta_e_benchmark.audit \
        --output ../delta-e-quick --backends numpy torch --dtypes float32 \
        --methods CIE2000 --baselines develop --categories ordinary near_match \
        --forward-size 1000

For the recorded run, install JAX and PyTorch for your device. It used Linux
x86-64, Python 3.14.10, NumPy 2.5.5, mpmath 1.4.1, array-api-compat 1.16.0,
array-api-extra 0.12.0, JAX/jaxlib 0.12.1 and PyTorch 2.15.0+cu132 on CPU
and NVIDIA RTX 5000 Ada CUDA. Apple MPS remains unverified. Use a fresh
output directory for each audit and allow about 3 GiB for the full reports::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false \
      python -m utilities.delta_e_benchmark.audit \
        --output ../delta-e-full --attributes --jit \
        --backends numpy jax jax-cuda torch torch-cuda
    python -m utilities.delta_e_benchmark.report ../delta-e-full
    python -m utilities.delta_e_benchmark.weights \
        --backends jax jax-cuda torch torch-cuda > ../delta-e-weights.csv
    python -m utilities.delta_e_benchmark.fingerprints \
        --backends numpy jax jax-cuda torch torch-cuda

The full audit uses 133 named pairs, float32 and float64, plus seeded ordinary
and opposite-hue pairs. JAX runs eagerly and under JIT. For CPU coverage,
use ``--backends numpy jax torch`` in the audit and omit CUDA in the other
commands. Add ``--textiles`` to the audit to test textile weights.
The weights command checks 72 distance/weight-gradient pairs in
the full configuration. The 42 fingerprints cover 840,000 seeded distances
as well as named forward values and gradients with non-default weights.
Fingerprints can vary with hardware and library versions.

To isolate the matches and one-step neighbours, or to check every float32 pair
with JAX's float64 support disabled, use::

    python -m utilities.delta_e_benchmark.audit \
        --output ../delta-e-neighbours --baselines develop --forward-size 0 \
        --categories match_convention transverse_gradient --attributes --jit \
        --backends jax jax-cuda torch torch-cuda
    python -m utilities.delta_e_benchmark.audit \
        --output ../delta-e-float32 --baselines develop --forward-size 0 \
        --no-jax-x64 --dtypes float32 --attributes --jit --backends jax jax-cuda

Read the observations
---------------------

In ``gradients.csv``, select ``ordinary_near_match``, CIEDE2000
(``method=CIE2000``), PyTorch float32, quantity ``dE``, axis ``first.a`` and
the develop baseline. The numerical slope is -0.12411. The develop
``before_backward`` value is +0.02565 and the candidate ``after_backward``
value is -0.12411. The same row records both distances and the one-sided slopes.

The recorded run produced 74,228 observations and 668,052 directional rows.
``observations.jsonl`` records the inputs as represented in the selected
precision, each output, both Lab gradients and high-precision finite
differences at three shrinking steps. The smooth checks use a 0.05% relative
gradient tolerance and a recorded allowance for projection roundoff and
backend flushing of subnormal values. Neighbour distances and hue use a
relative forward tolerance of eight machine epsilons with zero absolute
tolerance. Different one-sided limits identify singularities.

``forward.csv`` gives the seeded comparisons. ``metadata.json`` identifies
the implementation commit, both baselines, source hashes and device settings.
``summary.txt`` separates historical forward differences, candidate reference
failures, gradient failures and backend errors. Historical forward differences
cause exit code 1 even when every candidate check against the reference passes.
A backend execution error gives exit code 2.

These are first-derivative checks. For example, varying only L* at a CIE94
match gives a squared distance of h². JAX returns the correct first derivative
of zero there, but differentiating again gives zero where the mathematical
second derivative is two.
