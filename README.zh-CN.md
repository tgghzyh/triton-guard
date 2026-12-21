# Triton Guard

**Triton Guard — 基于 Rattle 的 AI 推理正确性形式化验证工具。**

写入的槽位即使没有越界，也可能已经属于另一个请求。Triton Guard 检查从分配到释放的状态变化，也能发现投机解码读到旧状态、写入重复完成、不同 rank 的集合通信顺序不一致等问题。保存原始记录后，开发者可以在 CPU 上复查修复结果。

[English](README.md) · [快速上手](#快速上手) · [框架接入](docs/framework-capture.md) · [Rattle 契约](rattle/README.md) · [项目架构](docs/architecture.md) · [验证记录](docs/results/verification-3.md) · [版本记录](CHANGELOG.md)

[复查 vLLM 真实跨页记录](docs/results/verification-3.md#check-the-worker-against-the-scheduler) · [检查 2、4 或 6 个 rank](docs/collective-capture.md) · [生成旧状态复制反例](docs/counterexamples.md)

## 快速上手

使用 Python 3.10 或更高版本的虚拟环境。[Linux x86-64、支持 AVX2 的机器](docs/tools.md)可以使用两个预编译工具，无需 GPU。隔离环境可用[离线安装包](docs/tools.md#offline-setup)。能连接 PyPI 和 GitHub 时可运行以下命令。

```sh
python -m pip install triton-guard==3.0.0 && triton-guard tools install
triton-guard sample tickets --out writes.jsonl
triton-guard verify-trace writes.jsonl --model tickets --json
```

预期看到 `kind: ok`、`full_check: true` 和 `ok: true`。它们分别表示记录正常、两个验证器都通过、结果符合预期。缺少工具时 `verify-trace` 会停止。需要保留证据时，加上 `--out proof-dir`。

### 自动寻找反例

```sh
triton-guard counterexample writes.jsonl --model tickets --out fault --require-formal
triton-guard counterexample writes.jsonl --model tickets --check fault --require-formal
```

通过[离线报告](docs/counterexamples.md)查看变更字段和最早出错的步骤。搜索有预算限制，每次只改一个值。生成的故障用于检验检查器，判断真实框架是否有问题还需要实际采集。

### 接入推理框架

| 环境 | 用法 | 检查内容 |
| --- | --- | --- |
| [vLLM](docs/framework-capture.md) | 用 `capture_vllm_history` 包住单卡、进程内 eager 生成 | 调度计划、实际槽位和跨批次缓存前缀 |
| [SGLang](docs/framework-capture.md) | 用 `capture_sglang` 包住支持的状态更新并接入验证、选择和复制回调 | 接受路径、源状态代次和复制来源 |
| [PyTorch 分布式](docs/collective-capture.md) | 每个 rank 用 `AllReduceCapture` 记录，再用 `collectives --world-size N --require-formal` 检查 | 各 rank 的原地 SUM 操作顺序和异步完成前的缓冲区复用 |
| [持续集成](docs/formal-ci.md) | 强制启用两个验证器，有独立计划时同时要求[覆盖检查](docs/trace-proofs.md#check-an-independent-schedule) | 结果与预期不同、计划缺失或核验不一致时失败 |

**验证范围**覆盖 71 个 Rattle 函数契约、AnTT 归纳命题以及根据记录生成的算术事实。每次回放都依赖可信的采集过程和工具链。它不保证模型答案正确，也不证明底层 GPU 内存顺序或任意内核实现。

### 仅用 Python 重建证据

在仓库根目录执行以下命令，只需 Python，无需额外依赖或 GPU。

```sh
python -m pip install .
triton-guard sample ownership --out copy.jsonl
triton-guard prove copy.jsonl --model ownership --out proof
triton-guard check-proof proof --against copy.jsonl --model ownership --json
```

最后一步从原始记录重建证据。预期 `kind` 为 `ok`。只运行 Python 时，`full_check` 为 `false`。

换一份只把第二个目标元素从 42 改为 0 的记录，核对是否能复现复制错误。

```sh
triton-guard sample copy-mismatch --out short.jsonl
triton-guard prove short.jsonl --model ownership --out broken
triton-guard check-proof broken --against short.jsonl --expect copy_mismatch
```

去掉 `--expect copy_mismatch` 后，工具默认要求记录正常，这次检查就会以状态码 1 失败。每次导出请用新路径。

### 如何发现采集遗漏

如果应该复制两个元素，采集端却只声明并记录了一个，单看这份记录可能会通过。可以在运行前从调度器取得独立计划。用[实测 CUDA 短复制](docs/results/cuda-history/cow-short.jsonl)和[两个元素的复制计划](examples/plans/cow.jsonl)试一次。

```sh
trace=docs/results/cuda-history/cow-short.jsonl
triton-guard prove "$trace" --model ownership --coverage examples/plans/cow.jsonl --out observed
triton-guard check-proof observed --model ownership --against "$trace" \
  --coverage examples/plans/cow.jsonl --require-coverage --expect copy_mismatch
```

故障位于块 2 的第 2 个元素，预期 42，读回 0。如果把记录中的快照和声明长度同时截短，原计划会拒绝这次采集。可查看[计划格式](docs/trace-proofs.md#check-an-independent-schedule)和 [vLLM 实际写入与完整读回实验](docs/prefix-model.md)。

### 强制执行形式化验证

先[构建固定版本的工具链](docs/trace-proofs.md#build-and-check-the-tools)，再执行

```sh
triton-guard check-proof proof --against copy.jsonl --model ownership \
  --antt "$ANTT_BIN" --rattle "$RATTLE_BIN" --require-formal --json
```

只有 AnTT 接受全部重建的声明，且编译后的 Rattle 程序对证据和对照都给出正确结果，`full_check` 才会为 `true`。库契约单独验证。记录采集、Python 事件解释和工具链仍属于可信部分。

| 要验证的性质 | 模型参数 | 可用的错误样例 |
| --- | --- | --- |
| [多次追加后旧前缀是否仍然有效](docs/prefix-model.md) | `prefix` | `prefix-overwrite` |
| [共享页、代次和写时复制是否正确](docs/ownership-model.md) | `ownership` | `copy-mismatch` |
| [投机解码接受路径和最终复制是否一致](docs/speculation-model.md) | `speculation` | `invalid-path` 或 `stale-source` |
| [异步写入有没有重复完成、取消后回调或过早复用](docs/ticket-model.md) | `tickets` | `duplicate-complete` 或 `pending-write` |

也可以直接检查[张量布局](docs/layout-contracts.md)。下面的例子无需分配张量。第二行的期望起点为 2，内核却从 4 开始。返回码 1 表示发现布局错误，`rattle=passed` 表示 Rattle 对这一错误给出了相同判断。

```sh
triton-guard check --rows 2 --cols 2 --stride 2 --kernel-stride 4 \
  --storage 5 --rattle "$RATTLE_BIN" --json
```

需要把故障缩成更小的复现用例时，可使用[反例证据](docs/proofs.md)。

### 用已发布的版本复现迟到写入

在 Python 3.10 或更新版本的虚拟环境里运行。核心检查只依赖标准库，不需要 GPU、模型权重或源码。

```sh
python -m pip install triton-guard
triton-guard demo sglang-51164
triton-guard minimize --out late-write
triton-guard verify late-write
```

最后一条命令应显示

```text
REPRODUCED  lifetime  stale_write  step 3  request r0
```

请求 `r0` 安排写入第 5 号物理页，写入到达时页面已经分配给另一个请求。工具从 6 条事件中保留了 4 条。每次导出请使用新目录。

## 在 CPU 上复查真实的 vLLM 运行记录

1.1 版内置了两组 Qwen3-0.6B 在单张 NVIDIA A10 上的采集记录。若要在新版发布前体验当前分支，请先在仓库根目录运行 `python -m pip install .`。安装后可以从任意目录运行下面的命令。

```sh
triton-guard audit-run --example boundary
```

这个例子会复核 **10 组对照、140 个批次、3,160 个计划写入的槽位**。每个请求都跨过了页边界。这组负载中，采集增加的生成耗时中位数为 2.00%。[原始数据与实验边界](docs/vllm-runs.md)

## 单个批次都通过，为什么还会出错

在[三步样例](examples/prefix-overwrite.jsonl)里，`r0` 暂停后，`r1` 向槽位 8 写入数据。随后 `r0` 回来继续使用原来的前缀。三个批次的地址都符合各自的页表，跨步骤检查才能发现这次覆盖。1.1 版安装包自带这个例子，可以在任意目录复现。

```sh
triton-guard minimize --continuity --out resumed
triton-guard verify resumed
```

```text
REPRODUCED  continuity  prefix_overwrite  step 2  request r0
```

跨步检查适用于连续记录、只追加且历史页固定的请求。若调度器支持合法重映射、抢占或重算，请结合[分配记录](docs/lifetime.md)判断。缺少过程记录时，工具无法确认页面所有权。

## 如何选择命令

| 手头有什么 | 运行什么 | 怎么读结果 |
| --- | --- | --- |
| 连续批次的 KV 记录 | `triton-guard continuity trace.jsonl` | 跟踪别名，检查前缀长度、历史页和暂停期间的写入 |
| 采集开关对照实验目录 | `triton-guard audit-run engine-run` | 对照每份轨迹、请求和耗时，重算配对开销 |
| 一份不熟悉的记录 | `triton-guard inspect trace.jsonl` | 自动识别类型，输出第一个错误和排查建议 |
| 一份很长的失败记录 | `triton-guard minimize trace.jsonl --out repro` | 生成精简记录、诊断报告和独立测试 |
| 别人发来的复现目录 | `triton-guard verify repro` | 只读取两份数据文件，确认原错误是否重现 |
| 修复后重新采集的数据 | `triton-guard inspect fixed.jsonl` | 退出码 0 表示通过，1 表示出错，2 表示输入无效或证据不足 |

## 一次写错，为什么输出看起来还对

```sh
triton-guard inspect examples/model-middle.jsonl
```

[这份记录](docs/model-replay.md)来自真实模型的对照实验，命令会按预期返回 1。每个请求有 17 个 token，每页 16 个槽位。请求 `r0` 的第 8 号 token 应写入 **2 × 16 + 8 = 40**。测试程序故意写入空闲页的 **88** 号槽位，两个位置都在池内。

| 实验条件 | 报错批次（共 8 组） | 下一词改变的请求行（共 24 行） |
| --- | ---: | ---: |
| 正常写入，两模型各自统计 | 0 | 0 |
| 写错中间一个位置，SmolLM2-135M | 8 | 0 |
| 写错中间一个位置，Pythia-70M | 8 | 8 |
| 写错最后一个位置，两模型各自统计 | 8 | 8 |
| 循环交换请求行，两模型各自统计 | 8 | 24 |

中间位置写错时，SmolLM2 的 8 组模型分数都变了，但最终选出的词一次也没变。只比生成结果会漏掉这 8 组错误。实验使用预训练权重和真实 KV 张量，在 CPU 上通过 Triton 解释器执行两个 vLLM 内核。错误由测试程序在内核计算后注入。[完整方法与原始结果](docs/model-replay.md)

## 怎么接入自己的项目

![从工作进程采集元数据，在 CPU 上检查和导出独立复现案例](docs/architecture.svg)

在已有的单进程、单卡、即时执行的 vLLM 离线测试中，按[接入说明](docs/vllm.md)创建引擎，再包住原来的生成调用。

```python
from triton_guard import capture_vllm_llm

with capture_vllm_llm(llm, "trace.jsonl"):
    outputs = llm.generate(prompts, sampling_params)
```

采集可能同步 GPU，只在短时间调试时开启。若已有记录，可直接在 CPU 上处理。下面用故障样例演示。

```sh
triton-guard minimize examples/model-middle.jsonl --out repro
triton-guard verify repro
```

分享前请复核请求别名、长度、页号与分配规律。接收方若只装了 Python，可先审阅目录里的代码，再运行 `python -B -S repro/test_repro.py`。如果已经安装 Triton Guard，优先用 `verify`，无需执行附件里的代码。

## 各模块解决什么问题

| 场景 | 对应工具 |
| --- | --- |
| 怀疑写错页、重复写入或覆盖共享前缀 | [分页检查](docs/paged.md)、[vLLM 采集](docs/vllm.md) |
| 同一物理页复用后，旧请求才开始写入 | [记录分配、共享、拆分和释放](docs/lifetime.md) |
| 投机解码拿到被拒绝的状态 | [单轮路径](docs/speculative.md)、[多轮回滚](docs/rollback.md) |
| Triton 缓冲区容量变化后结果异常 | [检查启动参数和完整写入](docs/checks.zh-CN.md) |
| 吞吐提高了，但首词延迟变差 | [配对性能对照](docs/performance.md)、[GitHub Actions](docs/ci.md) |

若页表与写入槽位同时指向同一错误页面，单看二者的一致性仍可能漏报。需要独立核对所有权和实际写入。未记录的并发操作也无法从离线数据还原。

## 一个真实的历史回归

![预留八步却按四步跨行，导致第二个请求写进第一个请求的空余区](docs/row-pitch.svg)

在原有的 [SGLang #51164 A10 算子实验](docs/evidence.md#sglang-mamba-on-cuda)中，验证阶段的输出全部正确。旧内核把第二个请求的状态写进了第一个请求的预留区。下一步复用缓存时，一个输出分量从预期的 **108 变成了 0**。用 `triton-guard demo` 可以在 CPU 上核对[七组历史回归](docs/cases.md)的修复前后公式。

[Rattle 源码](rattle/src/lib.rt)给出了行偏移、物理槽位、前缀冲突和状态复制的前置条件与结论。[证明测试](docs/proof-ci.md)展示了如何故意改错这些结论并检查工具的反应。日常重放只需 Python。

[如何提交案例](CONTRIBUTING.md) · [实验复现](examples/README.md) · [Apache 2.0 许可证](LICENSE)
