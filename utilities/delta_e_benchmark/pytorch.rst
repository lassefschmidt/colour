Speed up delta E with PyTorch
=============================

The `runtime comparison <runtime.rst>`_ measures two ways of reusing work.
On CPU, `compile the distance function`_ with TorchInductor. On CUDA,
`capture a CUDA Graph`_ to replay a fixed sequence of GPU operations.
Ordinary calls run eagerly. Check the timings for your batch size before
paying the setup cost.

The examples use Colour's Array API dependencies and PyTorch 2.15.
Keep Lab tensors on the target device. Use the reference colour first
for CIE94 and CMC because both methods are asymmetric.

Compile the distance function
-----------------------------

Choose the method once and compile a function of two CPU tensors. The
example uses CIEDE2000. Change the key to ``"CIE 1994"`` or ``"CMC"`` for
the other metrics. The first call compiles the forward calculation and
the first gradient request can compile a backward calculation.

.. code-block:: python

    import torch

    import colour
    from colour.utilities import array_api_enable, caching_enable


    def compile_metric(metric):
        @torch.compiler.nonstrict_trace
        def calculate(first, second):
            return metric(first, second)

        def distance(first, second):
            return calculate(first, second)

        return torch.compile(distance, fullgraph=True, dynamic=True)


    a = torch.tensor([[50, 7, 12]], dtype=torch.float64).repeat(10_000, 1)
    b = a + 1
    a.requires_grad_()
    b.requires_grad_()

    with array_api_enable(True), caching_enable(False):
        metric = colour.DELTA_E_METHODS["CIE 2000"]
        compiled = compile_metric(metric)

        with torch.no_grad():
            distances = compiled(a, b)
            torch.testing.assert_close(distances, metric(a, b))

        values = compiled(a, b)
        da, db = torch.autograd.grad(values.sum(), (a, b))

        reference = metric(a, b)
        expected = torch.autograd.grad(reference.sum(), (a, b))
        torch.testing.assert_close(values, reference)
        torch.testing.assert_close((da, db), expected)

Reuse ``compiled`` for subsequent inputs. For training, pass your model's
prediction as the second tensor and backpropagate through a scalar loss
such as ``compiled(target, prediction).mean()``. Warm up the exact gradient
mode you plan to measure. A new dtype, tensor rank or gradient requirement
can trigger another compilation even with dynamic shapes.

For CMC with gradients on a 1080p float64 frame, the compiled CPU call
took 796.65 ms on ``250f1bff6``, up from 645.47 ms on ``d45b2c880``.
The `follow-up measurements <runtime.rst#compiled-cmc-after-review>`_
confirmed the slowdown in both revision orders. After consolidation,
the same call took 797.89 ms on ``644861ad5``, a 0.16% increase over
``250f1bff6``. Two nine-call checks showed changes of -0.79% and +1.93%
when we reversed the order of the revisions. The earlier slowdown
relative to ``d45b2c880`` was already present before consolidation.
See the `module comparison <runtime.rst#module-consolidation>`_ for the
complete set of timings and the numerical gradient checks.

**Why the wrapper matters.** PyTorch's compiler front end can stop at
Colour's method lookup and optional imports. Resolving the method first
and using ``nonstrict_trace`` lets the compiler trace the tensor operations.
``fullgraph=True`` makes an incomplete capture raise an error. Disabling
Colour's scalar cache during tracing keeps previously created tensors out
of the graph.

Use this wrapper for a fixed metric with default weights. Pass every tensor
input explicitly. Non-strict tracing can treat Python state as constant,
so keep Colour's precision and domain scale fixed. Recreate the callable
if those settings or the method change. Check values and gradients against
eager execution for your data. Floating-point rounding can differ.

See PyTorch's `torch.compile reference <https://docs.pytorch.org/docs/2.15/generated/torch.compile.html>`_
and `non-strict tracing reference <https://docs.pytorch.org/docs/2.15/generated/torch.compiler.nonstrict_trace.html>`_
for the compilation options and restrictions.

Capture a CUDA Graph
--------------------

Use a CUDA-enabled PyTorch build with the
`tested Colour revision (d45b2c880)
<https://github.com/lassefschmidt/colour/commit/d45b2c880aecd754c2656577ccc607736bf5380b>`_.
Capture records GPU work once. Replay submits that work again for new
values with fewer launches from Python. Capture again if the method,
weights, shape, dtype, device or gradient requirements change.

Training with a delta E loss
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``make_graphed_callables`` when gradients should flow through the
prediction into your model. Capture once before the training loop. The
example uses a fixed reference and a prediction that requires gradients.

**Neutral predictions.** With a fixed neutral target and a chromatic
prediction, all three components of the CIEDE2000 prediction gradient
are finite. If the prediction is exactly neutral (``a* = b* = 0``) and the
target is chromatic, the ``L*`` derivative remains finite, but the ``a*``
and ``b*`` derivatives are undefined. The resulting ``NaN`` values can
propagate to model parameters during backpropagation. Squaring the
distance does not generally remove this singularity.

.. code-block:: python

    import torch

    import colour
    from colour.utilities import array_api_enable


    def distance(reference, prediction):
        return colour.delta_E(reference, prediction, method="CIE 2000")


    reference = torch.tensor([[50, 7, 12]], device="cuda", dtype=torch.float64).repeat(
        10_000, 1
    )
    sample = (reference + 1).requires_grad_()

    with array_api_enable(True):
        graphed = torch.cuda.make_graphed_callables(distance, (reference, sample))

        for offset in (2, 3):
            prediction = (reference + offset).requires_grad_()
            loss = graphed(reference, prediction).mean()
            loss.backward()
            assert prediction.grad is not None

In a training loop, use the model output as ``prediction`` and your target
batch as ``reference``. Match the sample tensors' ``requires_grad`` flags.
Finish backward before reusing the callable. Keep the model output
connected to autograd. This API supports first-order differentiation.

Returning distances and both Lab gradients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The `runtime comparison`_ uses the following approach.
It captures the forward call and the gradient of the sum in one graph.
Each pair is independent, so each row of the two gradients belongs to the
corresponding row of the inputs. The returned tensors are detached snapshots.
Use the training example above to propagate a loss into a model.

.. code-block:: python

    import torch

    import colour
    from colour.utilities import array_api_enable


    def capture_delta_e(first, second, method="CIE 2000", gradients=True):
        a = first.detach().clone().requires_grad_(gradients)
        b = second.detach().clone().requires_grad_(gradients)

        def evaluate():
            values = colour.delta_E(a, b, method=method)
            if gradients:
                da, db = torch.autograd.grad(values.sum(), (a, b))
                return values.detach(), da, db
            return (values,)

        with array_api_enable(True), torch.cuda.device(a.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    evaluate()
            torch.cuda.current_stream().wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = evaluate()

        @torch.no_grad()
        def replay(x, y):
            for source, target in ((x, a), (y, b)):
                if (source.shape, source.dtype, source.device) != (
                    target.shape,
                    target.dtype,
                    target.device,
                ):
                    raise ValueError("Capture a new graph for these inputs.")
            a.copy_(x)
            b.copy_(y)
            graph.replay()
            return tuple(value.clone() for value in outputs)

        return replay


    first = torch.tensor([[50, 7, 12]], device="cuda", dtype=torch.float64).repeat(
        10_000, 1
    )
    second = first + 1
    compare = capture_delta_e(first, second)
    values, da, db = compare(first, second)
    new_values, new_da, new_db = compare(first, second + 2)

For distances only, pass ``gradients=False`` when capturing and unpack the
single output with ``values, = compare(first, second)``.

Why these steps matter
~~~~~~~~~~~~~~~~~~~~~~

* **Warm up on a side stream.** The waits order the initial inputs, warmup
  and capture. Keep unrelated CUDA work in this process out of capture.
  Keep CPU reads such as ``.item()`` and synchronization outside capture.
* **Reuse the input buffers.** The closure keeps the graph and its tensors
  alive. Copy new values into the original storage before each replay.
  Use one stream per replay function and avoid concurrent calls on it.
* **Keep results across replays.** Each replay overwrites the captured
  outputs. The clones let callers keep previous results.
* **Time completed work.** Warm up first, then synchronize the GPU before
  starting and after finishing a timed call. Measure capture separately
  to decide whether the number of repeated calls justifies setup.

See PyTorch's `CUDA Graphs guide <https://docs.pytorch.org/docs/stable/notes/cuda#cuda-graphs>`_
and `make_graphed_callables reference <https://docs.pytorch.org/docs/main/generated/torch.cuda.graphs.make_graphed_callables.html>`_
for the capture constraints and autograd API.
