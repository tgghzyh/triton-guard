# Triton Guard

**Triton Guard — 基于 Rattle 的 AI 推理正确性形式化验证工具。**

[English](README.md) · [快速上手](#快速上手) · [证明范围](#rattle-证明了什么) · [框架接入](docs/framework-capture.md) · [验证记录](docs/results/verification-3.md) · [PyPI](https://pypi.org/project/triton-guard/) · [下载](https://github.com/tgghzyh/triton-guard/releases)

**每次 KV 缓存写入都没越界，为什么请求恢复后会读到别人的数据？**

如果你在改推理框架的调度器、缓存分配、投机解码或异步通信，Triton Guard 可以帮你把一连串操作放在一起检查。只要录下一小段历史，就能在 CPU 上找出第一次冲突，交给没有同款显卡、也没有模型权重的人复现。

[3.1 版实测](docs/results/extended.md)覆盖双机 12 卡。用 CPU 就能[定位一次写错槽位的故障](docs/results/scatter-gpu/README.md)，或[复查 SGLang 的 21 次真实槽位复用](docs/results/sglang-gpu/README.md)。3.2 安装包自带这些记录。在 CPU 上运行 `triton-guard replay-gpu triton-6-wrong-address` 即可复现写错位置。安装[匹配的验证器](docs/tools.md#development-builds)后，运行 `triton-guard replay-gpu sglang-reuse --all-layers` 可以逐层形式化复核。下方快速上手适用于已发布的版本。

## 快速上手

在 Python 3.10 或更新版本的虚拟环境里，打开一个空目录。下面的例子随安装包提供，不需要 GPU、模型或外部证明工具。

```sh
python -m pip install triton-guard==3.2.0
triton-guard minimize --continuity --out resumed
triton-guard verify resumed
```

```text
REPRODUCED  continuity  prefix_overwrite  step 2  request r0
```

[这段记录](examples/prefix-overwrite.jsonl)里的每个批次都符合自己的页表。把三个批次连起来看，问题就清楚了。

| 步骤 | 调度器安排了什么 | 为什么重要 |
| --- | --- | --- |
| 0 | 请求 `r0` 写入槽位 8 和 9，随后暂停 | 这两处保存着稍后还要复用的前缀。 |
| 1 | 请求 `r1` 写入槽位 8 | 地址合法，但和 `r0` 的前缀重叠了。 |
| 2 | `r0` 恢复，准备往槽位 10 追加 | 它仍依赖原来的槽位 8，此时可以确认前缀冲突。 |

`verify` 成功代表复现了指定的故障。检查过元数据后，可以把[复现目录](docs/reproduce.md)交给维护者。验证修复时，重新采集一份记录，要求检查结果正常。

### 用 Rattle 和 AnTT 复核同一段记录

在[支持 AVX2、glibc 2.34 及以上的 Linux x86-64 环境](docs/tools.md)里，继续在刚才的目录执行。隔离机器可先用[离线安装包](docs/tools.md#offline-setup)。

```sh
triton-guard tools install
triton-guard verify-trace resumed/trace.jsonl --model prefix --expect prefix_overwrite --json
```

结果会包含 `"kind": "prefix_overwrite"`、`"step": 2` 和 `"full_check": true`。Rattle 回放了 **26 项判断**，AnTT 检查了 **27 条算术断言**。这里 `"ok": true` 代表发现了预期故障。**在要求无故障的 CI 里去掉 `--expect`**，同一条记录会以退出码 1 失败。

### 回放投机解码改动

即使返回的 token 数量正确，采样器也可能错误地接受了占位符之后的草稿。在刚才的目录用 CPU 跑内置示例，输出文件名需未被使用。

```sh
triton-guard sample spec-decode --out draft-check.jsonl
triton-guard spec-decode draft-check.jsonl
```

结果应包含 3 条记录、4 个请求实例和 5 个比对的 token。[记录格式](docs/spec-decode.md)说明了如何检查已接受的草稿前缀、跨卡候选 ID、FP32 分数位模式，以及固定总预算下每个请求的分配量。装好验证器后，在第二条命令末尾加上 `--require-formal`，即可用 Rattle 和 AnTT 复核从这些记录提取的整数关系。检查范围限于采集到的输入。

### 试一份真实的 vLLM 记录

```sh
triton-guard audit-run --example boundary
```

安装包里保存了 Qwen3-0.6B 在 NVIDIA A10 上运行的记录。用 CPU 就能核对 **140 个批次、3,160 次计划写入**。这条命令检查元数据。可进一步查看[10 组配对实验](docs/vllm-runs.md)，或[对照调度器计划和 worker 准备的槽位](docs/results/verification-3.md#check-the-worker-against-the-scheduler)。

## 什么时候值得用

| 正在排查的问题 | 从哪里开始 |
| --- | --- |
| 暂停的请求恢复后，缓存前缀还在吗？ | [采集 vLLM worker](docs/framework-capture.md#vllm-v1-in-process-generation)，再[检查跨批次前缀](docs/prefix-model.md)。 |
| 异步写入完成时，原来的页是否已分给另一个请求？ | 记录[页所有权](docs/ownership-model.md)及[写入、取消和完成事件](docs/ticket-model.md)。 |
| 投机解码有没有复制已被拒绝的候选，或读到上一轮的状态？ | 接入[指定的 SGLang 回调](docs/framework-capture.md)，再[复核选中的路径和来源](docs/speculation-model.md)。 |
| 投机解码的返回 token 和跨卡候选分数与参考结果一致吗？给定总预算后，每个请求分到的草稿数量正确吗？ | [用内置示例回放固定输入](docs/spec-decode.md)。 |
| 多个进程的 all-reduce 顺序一致吗？缓冲区是否提前复用？ | 给每个 rank 记录[异步原地 SUM](docs/collective-capture.md)。 |
| 想让维护者复现故障，或验证检查器能否发现改错的字段？ | [精简现有故障](docs/reproduce.md)，或[生成单字段反例](docs/counterexamples.md)并查看离线 HTML 报告。 |

### 和现有工具怎么配合

- 查 CUDA 越界、未对齐访问和共享内存冲突，用 [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)。要逐步观察算子内部的中间值，用 [Triton 解释器](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)。
- 检查模型行为时，仍然应该对比输出。但在[一组 SmolLM2 受控实验](docs/model-replay.md)里，我们故意把中间一次写入重定向。**24 个下一步 token 全部没变，槽位检查却发现 8 个批次全部写错。**
- 当问题取决于**某一刻谁拥有这页、复制来自哪一轮、哪个异步操作还没完成**，就值得检查跨事件历史。如果采集端漏报了操作，还可以用[独立调度计划](docs/trace-proofs.md#check-an-independent-schedule)核对覆盖范围。

## 如何接入自己的推理任务

如果已有[单卡、进程内、eager 模式的 vLLM 测试](docs/vllm.md)，让同一个请求至少经历两次调度追加，再包住生成调用。

```python
from triton_guard import capture_vllm_history

with capture_vllm_history(llm, "generation") as session:
    outputs = llm.generate(prompts, params)
print(session.report)
```

采集会读取调度计划和准备好的槽位，可能触发 GPU 同步。建议先录一小段，使用新的输出目录。默认采集使用 Python 核对。把记录和计划一起带到已安装验证器的 CPU 机器上，再运行下面的命令。

```sh
triton-guard verify-trace generation/trace.jsonl --model prefix \
  --coverage generation/scheduler.jsonl --require-coverage --json
```

### 按问题选检查项

下面的示例只用 Python 就能运行。[安装验证器](docs/tools.md)后，在命令末尾加上 `--require-formal`，就能要求 AnTT 和 Rattle 都通过。

| 命令 | 能回答的问题 |
| --- | --- |
| [`triton-guard memory --example`](docs/memory.md) | 两个流的读写有没有缺失同步依赖？读到的是最后一次可见写入吗？ |
| [`triton-guard attention --example`](docs/attention.md) | 换 RoPE 排布、窗口或补齐方式后，注意力输出是否仍然符合预期？ |
| [`triton-guard quantization --example`](docs/quantization.md) | FP8 和 INT4 点积算到这一步，量化误差上界是多少？ |
| [`triton-guard recovery --example`](docs/recovery.md) | 主副本故障后，未提交的数据或旧确认消息是否影响了恢复结果？ |
| [`triton-guard progress --example`](docs/progress.md) | 遵循先进先出、限制连续空转次数时，每个请求是否在期限内得到服务？ |

[证明和实测范围](docs/assurance.md)逐项列出了前提。程序会把 Python 判定与 Rattle 函数的对应实现逐项核对，严格模式还会调用编译好的验证器复算。

### 框架和工作负载检查

| 想排查的问题 | 采集方法 |
| --- | --- |
| 写错槽位，或改动了相邻数据 | [记录实际写入地址](docs/scatter-model.md)，或[回读 vLLM 缓存](docs/vllm-scatter-capture.md)。 |
| 新请求复用了上个请求的槽位 | [用 `--reuse` 运行 SGLang](docs/sglang-service.md#exercise-real-slot-reuse)，复核代际、前缀和逐层写入地址。 |
| 跨机异步 SUM 提前复用了缓冲区 | [在两台机器上采集](docs/multinode.md)，核对各个 rank 的操作顺序和结果。 |
| 请求被抢占或异步写还没完成时，KV 页就被复用 | 用 `triton-guard schedule --example` [回放三个并发请求](docs/schedule.md)。 |
| 跨机广播后某个 rank 读回了旧数据 | [用独立的 rank 记录核对 KV 写入与读回](docs/distributed-kv.md)。 |
| 引擎升级让生成结果发生变化 | [用 HF FP32 逐步重算，比较 vLLM 和 SGLang 的 token 与对数概率](docs/numerics.md)。 |

运行 `triton-guard compatibility` 可[核对本机依赖与实测环境](docs/compatibility-matrix.md)。
拿到失败记录后，用 [`diagnose`](docs/diagnose.md) 缩短复现步骤，离线打开 `index.html` 查看出错位置。

装好 3.2 和[对应的验证器](docs/tools.md#development-builds)后，下面两条命令都能在 CPU 上复现。

```sh
triton-guard schedule --example --require-formal --json
triton-guard numerics example --require-formal --json
```

第一条会列出每次读或共享来自哪一次有效写入。第二条对比 vLLM、SGLang 各 8 个生成位置与 HF FP32 的结果，数据采自 A10。
给第二条加上 `--atol 0 --rtol 0`，可以复现选中同一个 token、对数概率有差异的情形。

## Rattle 证明了什么

[3.1 版本](docs/results/extended.md)已检查 [96 个 Rattle 函数契约](docs/contract-inventory.md)。

1. **源码契约**　[Rattle 库](rattle/README.md)定义了地址计算和状态更新的规则。[3.0 源码检查](docs/results/verification-3.md)证明了 71 个函数契约，还逐个改坏实现，确认 71 个错误版本都被拒绝。[AnTT](rattle/theory/README.md)核验了归纳命题。
2. **一次具体运行**　Python 根据原始记录重建事件，另一套读取逻辑核对输入和判断的对应关系。编译后的 Rattle 程序回放这些判断，AnTT 核验算术断言。可以将[严格检查放进 CI](docs/formal-ci.md)。
3. **使用前提**　采集、提取逻辑和工具链需要可信。证明覆盖规定的性质和记录中的操作。漏采的行为、任意 GPU 代码和模型回答质量仍需单独测试。

3.0 的实测范围包括单 worker 的 eager vLLM、部分 SGLang 内核回调和单机多卡集合通信。迁移到其他配置前，请先核对[验证记录](docs/results/verification-3.md)。

## 继续阅读

[更多示例](docs/recipes.zh-CN.md) · [架构](docs/architecture.md) · [记录格式](docs/trace-proofs.md) · [从 2.0 迁移](docs/compatibility.md) · [更新日志](CHANGELOG.md)

欢迎提交一段能复现问题的精简记录，并说明预期在哪一步首次失败。详见[贡献指南](CONTRIBUTING.md)和[实验脚本](examples/README.md)。项目使用 [Apache 2.0 许可证](LICENSE)。
