# Check the arguments that reach a Triton kernel

Use `GuardedKernel` at a test call site. The wrapper binds positional and
keyword arguments to the original kernel parameter names and calls
`check_tensor` on the selected tensor. It forwards the original grid and
arguments unchanged when the check passes. A mismatch raises `LaunchError`
before the launch. The exception's `report` holds the first witness.

```python
from triton_guard import GuardedKernel

# For a kernel whose first arguments are states and pitch
checked = GuardedKernel(kernel, tensor="states", kernel_stride="pitch")
report = checked.inspect(live, live[0].numel())
if not report.ok:
    print(report)
checked[grid](live, live.stride(0), num_warps=4)
```

Use a host integer for a constant pitch, a parameter name for a scalar
argument, or a callable such as `lambda a: a["steps"] * a["state_size"]`.
The callable receives a read-only mapping. Keep it free of side effects.
Choose `bits=64` if multiplication already uses signed 64-bit indices.
The default is 32. If argument discovery fails, specify `arg_names` in
positional order. Pass scalar pitches explicitly if the wrapped function
does not expose its defaults. Only the given launch expression is checked.
The wrapper cannot infer a kernel's indexing, inspect later autotuner
choices or prevent other call sites from launching.

## Reproduce two historical failures

Install the [example dependencies](../examples/README.md#setup). Review the
[vLLM fix](https://github.com/vllm-project/vllm/pull/55375) and
[SGLang fix](https://github.com/sgl-project/sglang/pull/56057) first.
[The driver](../examples/launch_replay.py) verifies four file digests and
loads just the named Triton functions with their decorators. It supplies
the arguments directly. The original framework wrappers do not run.

```sh
sources=$(mktemp -d)
base=https://raw.githubusercontent.com
p=vllm/models/qwen4_exp/nvidia/ops/ple.py
d=python/sglang/kernels/ops/attention/dcp_kernels.py
curl -fsSL "$base/vllm-project/vllm/bc96d76aa9946f3af81fabe508ae396088974b98/$p" -o "$sources/ple-before.py"
curl -fsSL "$base/vllm-project/vllm/28e605fb330093fee5a2b98aebc19d9c268c1822/$p" -o "$sources/ple-after.py"
curl -fsSL "$base/sgl-project/sglang/d939f424d8662ec23e12da27a15b895feca07a09/$d" -o "$sources/dcp-before.py"
curl -fsSL "$base/sgl-project/sglang/2e7db4e19f7babfdd940b45d3a46c445d2381804/$d" -o "$sources/dcp-after.py"
python examples/launch_replay.py "$sources" --device cpu
```

The [CPU interpreter record](results/launch-cpu.json) covers both versions,
each with contiguous and strided inputs. The guard blocked only the two old,
strided launches. To check what would have happened, the driver replays each
rejected call directly on small, known in-bounds allocations. It compares all
output values with the predicted outcome. Do not bypass a failed check on
arbitrary inputs.

| Function | Strided failure | Independent reference |
| --- | --- | --- |
| vLLM PLE writeback | An implicit pitch of one reads the null block ID for request B. | The final two input rows for each request belong in states 1 and 2. |
| SGLang DCP combine | The input batch stride is one. Reusing it permutes a contiguous output with eight heads. | Two equal base-2 log weights give an output log weight of input plus one and a mean attention output of one. |

The DCP rule checks the batch term at head zero. The full output comparison
also tests head placement. These inputs run a single kernel with synthetic
partial results and require no distributed process group.
