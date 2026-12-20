# Triton Guard

**推理算子没越界，也可能把数据写给了另一条请求。** Triton Guard 用 Python 检查算子参数、分页 KV 缓存和投机解码状态，提供 [Anthropic Rattle 实现](rattle/src/lib.rt)独立验证索引计算。七组来自 SGLang 和 vLLM 的历史回归案例可以直接在 CPU 上重放。

[English](README.md) · [案例来源](docs/cases.md) · [实验记录](docs/evidence.md) · [Rattle 证明范围](rattle/README.md) · [GitHub Actions](docs/ci.md) · [版本变化](CHANGELOG.md)

![两个请求各预留八格，只用四格。按四格跨行会把请求 B 写到 A 的预留区。](docs/row-pitch.svg)

在 A10 上直接跑 [SGLang 修复前后的 Mamba 算子](examples/README.md#run-the-sglang-mamba-kernel)，16 组实验的验证阶段输出全部正确。旧版仍然会把第二条请求的状态写进第一条请求的预留区。下一步读取该缓存时，第二条请求的一个输出分量从预期的 **108 变成了 0**。

| 顺序验证，每条请求使用 4 步 | 验证阶段输出 | 有效区错误槽数 | 预留区改写槽数 | 第二条请求下一步输出分量 |
| --- | --- | ---: | ---: | ---: |
| 旧版，容量 4 | 正确 | 0 | 0 | 108 |
| 旧版，容量 8 | 正确 | 4 | 4 | 0 |
| 修复版，容量 8 | 正确 | 0 | 0 | 108 |

[完整实验记录](docs/evidence.md#sglang-mamba-on-cuda)包含 FP32、BF16、顺序验证和树形验证。表中数值来自确定性输入下的单个算子，不能据此推断模型准确率或服务吞吐量。

## 如何把一个失败请求交给维护者复现

在仓库根目录使用 Python 3.10 或更新版本。这个 [vLLM 示例](docs/vllm.md)在 CPU 测试中故意传入了一个旧槽位。

```sh
python -m pip install .
triton-guard minimize examples/vllm-trace.jsonl --out repro
python -B -S repro/test_repro.py
```

两批共四行请求缩减为一行。第 1 步的请求 `r1` 应写到槽位 **12**，实际指向 **16**。检查目录内容后，把整个 `repro` 目录交给维护者。对方只需要 Python 就能运行最后一条命令。测试通过表示成功复现同一个错误。

处理自己的问题时，需要在工作进程中[采集 vLLM 元数据](docs/vllm.md)，或记录[页面操作](docs/lifetime.md)、[投机解码轮次](docs/rollback.md)。分享前请复核长度、页号和访问顺序等信息。详见[复现指南](docs/reproduce.md)。

## 谁会用，Rattle 做了什么

| 开发场景 | 用法 |
| --- | --- |
| 改动推理算子后，担心调用参数和缓存布局不一致 | 用 Python 的 [`GuardedKernel`](docs/launch.md) 包装一次启动入口。每次调用都检查实际传入的张量和跨度，有错误时在启动前报出第一处偏差。 |
| 当步输出对了，下一步结果却异常 | 用 `check_writes` 逐槽比较中间状态和预留区。 |
| 调度器共享了前缀或刚分配了新页 | 用 [`check_paged_kv`](docs/paged.md) 核对 KV 写入槽位，发现过期映射、重复写和前缀覆盖。 |
| 在 vLLM 工作进程里调试 | 用 [`capture_vllm`](docs/vllm.md) 记录单个运行器准备的页表和槽位，替换请求标识，再用 CPU 回放。 |
| 同一物理页反复释放与分配 | 用 [`check_lifetime`](docs/lifetime.md) 检查跨步事件，识别旧请求的迟到写入。缺少关键记录时返回证据不足。 |
| 投机解码接受的候选数量不同 | 用 [`check_speculative`](docs/speculative.md) 核对树上路径和最终状态的拷贝来源。 |
| 回滚后复用了相同的缓存槽位 | 用 [`check_rollback`](docs/rollback.md) 核对实际拷贝的状态属于哪一轮。 |
| 提交性能优化前，担心吞吐提升掩盖延迟退化 | 用 [`compare_performance`](docs/performance.md) 对比同硬件、同负载的多次测量，把超出阈值的指标列入 CI 报告。 |
| 评审索引公式，需要把正确性假设说清楚 | 用 [Rattle 编写的函数](rattle/src/lib.rt)验证行内偏移、先扩位再乘法和位宽判断。使用 AnTT 检查具体布局的证明。 |

我们用 Anthropic 的 [Rattle](https://github.com/anthropics/rattle) 写了 7 个有契约的函数和一个独立回放程序。正确版本通过验证，故意改错行跨度、位宽边界、槽位偏移和状态代次的四个版本都被拒绝。[编译后的程序](docs/results/rattle.txt)可以与 Python 交叉核对偏移和拷贝判断。日常使用无需安装 Rattle。证明只覆盖相应的函数和假设。

## 一分钟体验

在仓库根目录使用 Python 3.10 或更新版本。核心功能只使用标准库。

```sh
python -m pip install .
triton-guard --version
triton-guard demo sglang-51164
triton-guard demo
```

[SGLang #51164](https://github.com/sgl-project/sglang/pull/51164) 的 Mamba 状态缓存为每个请求预留 8 步，本轮只验证 4 步。每步包含 16 个元素。旧公式把第二条请求的起点算成 64，实际起点应为 128。两者都在缓冲区内，当步输出甚至可能相同。

## 在测试中检查实际张量

已有 Triton 内核时，可以在测试中使用下面的写法。`states` 和 `pitch` 替换成实际内核的形参名。也可以调用 `checked.inspect(...)` 只看检查结果。

```python
from triton_guard import GuardedKernel

checked = GuardedKernel(kernel, tensor="states", kernel_stride="pitch")
checked[grid](live, live.stride(0))
```

[vLLM 卷积状态写回和 SGLang 多卡注意力合并的示例](docs/launch.md)包含启动前拦截和启动后逐元素对照。

```python
import torch
from triton_guard import check_tensor

buffer = torch.empty(2, 8, 1, 4, 4)
live = buffer[:, :4]
wrong = check_tensor(live, kernel_stride=live[0].numel())
print(wrong)  # LAYOUT  row 1, col 0  expected element 128, got 64
assert wrong.all_in_bounds

pitch = buffer.stride(0)
check_tensor(live, kernel_stride=pitch).require_ok()
```

传入算子真正使用的 `kernel_stride`。参考跨度由张量元数据独立得到。第一维代表行，剩余维度必须能连续展平。指针从视图起点算起，所有单位均为元素。检查不会读取张量数据。支持常规跨步张量，包括普通整数类型。暂不支持稀疏、嵌套和 PyTorch 量化张量。

没有 PyTorch 时可以直接检查形状，或把多组视图写在 JSON Lines 文件里。

```sh
triton-guard check --rows 2 --cols 4 --stride 8 --kernel-stride 4 --storage 16
triton-guard batch examples/views.jsonl
```

这两个命令都包含故意保留的错误样例。`check` 和 `batch` 全部符合预期时返回 0，发现错误返回 1，输入格式不合法返回 2。`demo` 比较预期的修复前后结果，全部匹配时返回 0。

## 在没有 GPU 的机器上排查调度错误

```sh
triton-guard paged examples/paged.jsonl
triton-guard speculative examples/speculative.jsonl
```

示例包含故意构造的失败用例，退出码为 1。第一组中两个请求可以共享前缀，但新 token 不能覆盖对方已有的数据。第二组中每条请求预留 8 个槽，第二条请求接受了节点 2，正确来源是 `1 × 8 + 2 = 10`。如果用了实际候选数量 4，会误读槽 6。将自己的批次按相同的 JSON Lines 格式保存即可重放，无需提交模型或用户提示词。

## 自动检查性能回退

```sh
triton-guard perf examples/perf-before.json examples/perf-after.json --max-regression-pct 5
```

这里用的是合成数据。吞吐量从 500 升到 525 tokens/s，但首个 token 的 p95 延迟从 100 ms 增加到 110 ms，超过 5% 的退化阈值。命令会指出具体指标并返回 1。用[工作流示例](docs/ci.md)可以让 GitHub Actions 在每次提交后检查已有的测量报告。工具不会替你运行模型。

## 如何复核第一个错误位置

使用 Rattle 的证明工具 AnTT，可以对报告中的结论逐项做数学验证。第一条命令生成待验证的代码和输入清单，第二条命令才真正检查证明。输出目录需要是新目录。

```sh
triton-guard certify --out views
antt check --no-cache views/src
triton-guard certify examples/views.jsonl --out my-views
antt check --no-cache my-views/src
```

检查覆盖报错位置之前的所有有效坐标、错误位置本身和错误原因。通过的样例则覆盖全部有效坐标。先核对 `views/views.json` 中的布局参数是否与算子一致。编译器安装方法和假设见[证明说明](rattle/README.md)。

## 直接检查写入结果

还没找到可疑的索引公式时，可以把实际状态和独立参考实现的完整缓冲区进行比较。两个缓冲区要分别初始化，预留区的初始值要相同。例子中有效状态完全一致，第一条请求的预留区却被写入了两个值。

```python
import torch
from triton_guard import check_writes

expected = torch.tensor([[1, 2, -1, -1], [3, 4, -1, -1]])
actual = torch.tensor([[1, 2, 3, 4], [3, 4, -1, -1]])
diff = check_writes(actual, expected, active=2)
assert diff.live_errors == 0 and diff.padding_errors == 2
assert diff.first_padding == (0, 2)
```

真实回归测试可调用 `diff.require_ok()`。每个位置可以包含多维状态。浮点容差只用于有效区，比较时至少使用 FP32 精度。预留区按数值精确比较，两个相同位置的浮点 NaN 视为相等。覆盖后值没有变化的写入无法通过最终值识别。这项检查会读取张量并可能同步 GPU，适合测试环境。

## 怎么读结果

- `layout` 表示第一个写错的位置仍在缓冲区内。
- `bounds` 表示第一个错误地址已经超出给定存储范围。
- `overflow` 表示行号和跨度的乘积超过了指定的有符号整数范围。
- `all_in_bounds` 和 `product_fits` 分别判断整个视图的精确地址范围与行乘法位宽。

该模型只覆盖 `行号 × 行跨度 + 列号`，默认对行乘法检查 32 位，也可指定 64 位。它不会自动读取 Triton 源代码、推断编译器类型提升、检查列加法的窄位宽运算、间接页表或并发行为。七组案例都是从合并补丁归约出的公式，适合做回归对照。

## 进一步验证

```sh
python -m unittest discover -s tests -v
python benchmarks/check.py
python examples/mamba_stride.py --device cpu
python examples/replay_offsets.py --device cpu
```

最后两条需要兼容的 PyTorch 和 Triton 环境。使用 `--device cuda` 可以测试编译后的示例内核。[Rattle 实现](rattle/README.md)验证了行跨度、行内偏移、先扩位再乘法以及有符号位宽判断等契约。也可以用 `bash rattle/replay.sh ../anthropics-rattle examples/views.jsonl` 与 Python 交叉验证。证明的范围限于这些函数与数学模型，Python 包运行时不依赖 Rattle。

欢迎按[贡献指南](CONTRIBUTING.md)提供来源明确、能够独立核对的最小案例。
