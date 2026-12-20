# Triton Guard

**推理时，槽位没越界也可能写错了请求。** Triton Guard 帮你核对 KV 缓存写入、页面复用和投机解码状态，把故障缩成一个能在 CPU 上重放的小测试。

[English](README.md) · [快速上手](#快速上手) · [项目架构](docs/architecture.md) · [实验数据](docs/evidence.md) · [持续集成](docs/ci.md) · [兼容性](docs/compatibility.md) · [版本记录](CHANGELOG.md)

## 快速上手

使用 Python 3.10 或更新版本，在仓库根目录的虚拟环境运行以下命令。核心功能只依赖 Python 标准库。

```sh
python -m pip install .
triton-guard demo sglang-51164
triton-guard minimize --out late-write
triton-guard verify late-write
```

最后一条命令应显示

```text
REPRODUCED  lifetime  stale_write  step 3  request r0
```

请求 `r0` 安排写入第 5 号物理页，写入到达时页面已经分配给另一个请求。工具从 6 条事件中保留了 4 条。每次导出请使用新目录。

| 手头有什么 | 运行什么 | 怎么读结果 |
| --- | --- | --- |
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

可选的 [Anthropic Rattle 实现](rattle/README.md)验证了 7 个算术函数的契约。故意改错行跨度、整数宽度边界、槽位偏移和状态代次的 4 个版本均被拒绝。证明范围限于这些函数和假设。日常安装和使用无需 Rattle。

[如何提交案例](CONTRIBUTING.md) · [实验复现](examples/README.md) · [Apache 2.0 许可证](LICENSE)
