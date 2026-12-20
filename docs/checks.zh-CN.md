# 检查内核启动、布局和写入

[返回首页](../README.zh-CN.md) · [English](checks.md) · [架构](architecture.md)

## 在测试中检查实际张量

已有 Triton 内核时，可以在测试中使用下面的写法。`states` 和 `pitch` 替换成实际内核的形参名。也可以调用 `checked.inspect(...)` 只看检查结果。

```python
from triton_guard import GuardedKernel

checked = GuardedKernel(kernel, tensor="states", kernel_stride="pitch")
checked[grid](live, live.stride(0))
```

[vLLM 卷积状态写回和 SGLang 多卡注意力合并的示例](launch.md)包含启动前拦截和启动后逐元素对照。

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

这里用的是合成数据。吞吐量从 500 升到 525 tokens/s，但首个 token 的 p95 延迟从 100 ms 增加到 110 ms，超过 5% 的退化阈值。命令会指出具体指标并返回 1。用[工作流示例](ci.md)可以让 GitHub Actions 在每次提交后检查已有的测量报告。工具不会替你运行模型。

## 如何复核第一个错误位置

使用 Rattle 的证明工具 AnTT，可以对报告中的结论逐项做数学验证。第一条命令生成待验证的代码和输入清单，第二条命令才真正检查证明。输出目录需要是新目录。

```sh
triton-guard certify --out views
antt check --no-cache views/src
triton-guard certify examples/views.jsonl --out my-views
antt check --no-cache my-views/src
```

检查覆盖报错位置之前的所有有效坐标、错误位置本身和错误原因。通过的样例则覆盖全部有效坐标。先核对 `views/views.json` 中的布局参数是否与算子一致。编译器安装方法和假设见[证明说明](../rattle/README.md)。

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
