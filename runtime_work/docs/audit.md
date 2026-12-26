# T23 最终审计

> 下文为早期模拟版本记录。当前本机 CUDA 验证、严格与融合路径差异见 [3050 实验课](3050-lab.md)。

## 1. 范围与环境审计

- 工作区：`/mnt/data/hemengzhao/CoT-KVGuard`，原始 `HEAD=146858545969ae04925950e5ac1a0f35cefc29e0`。
- 所有新增/修改仅在 `runtime_work/`；未改动原论文、原测试、原 `bench/`、`cot_kvguard/`、`pyproject.toml`、Git 历史或环境包。
- 外部并行变化：`/mnt/data` 磁盘仅剩 8.5 GB；GPU0 曾被其他用户占用约 18 GB，其余 4090 空闲；CPU 有他人作业。未清理/覆盖任何他人文件或锁。
- 未启动外网服务；本地服务只绑定 `127.0.0.1`；未抢占任务；未下载模型。

## 2. 能力矩阵

| 卡 | 状态 | CPU 验证 | GPU 验证 | 整模验证 | 关键证据 | 仍有限制 |
| --- | --- | --- | --- | --- | --- | --- |
| T00 基线与证据目录 | PASS(CPU) | 3 tests + preflight CLI | 未适用 | 未适用 | `notes/T00.md`，`runs/20261224T090156Z_a55043/manifest.json` | 缺体量资产 |
| T01 长度与策略参考 | PASS(CPU) | 3 tests | 未跑 | 未跑 | `notes/T01.md`，`tests/test_t01.py` | 无真实模型 logits |
| T02 原始对照复现 | BLOCKED | 未做解析器 | BLOCKED | BLOCKED | 缺权重/sealed prior/AIME JSON；磁盘不足 | 需资产后执行原脚本 |
| T03 显存账本 | PASS(CPU+GPU) | 4 tests | 1 test（单卡 tensor） | 未跑 | `notes/T03.md`，`tests/test_t03.py` | 未接真实 RefreshCache 整模接线 |
| T04 时间线与回归 | PASS(CPU) | 4 tests | 未跑 | 未跑 | `notes/T04.md`，`tests/test_t04.py` | 未接真实模型 logits |
| T05 V mask16 寻址 | PASS(CPU) | 3 tests + 穷举 1820 masks | 未适用 | 未适用 | `notes/T05.md`，`runs/20261224T090919Z_b351a3/checks.json` | 仅寻址，内核 T06/T07 未实现 |
| T06 V mask 写入/读取内核 | NOT_DONE/BLOCKED | 未做 | 未做 | 未做 | — | 需 T04/T05 后实现 Triton 派生内核 |
| T07 算子测量与默认路径 | NOT_DONE/BLOCKED | 未做完整 | 未做 | 未做 | — | 依赖 T06 |
| T08 单请求 eager | NOT_DONE/BLOCKED | 未做 | 未做 | 未做 | — | 缺模型权重 |
| T09 状态机与异步回收 | PASS(CPU) | 4 tests（含 10000 步 fuzz） | 未跑 | 未跑 | `notes/T09.md`，`tests/test_t09.py` | 使用假事件，非真实 CUDA event |
| T10 逻辑页表 | PASS(CPU+GPU 表/掩码) | 2 tests | 1 test（device 表/masked read） | 未跑 | `notes/T10.md`，`tests/test_t10.py` | paged attention Triton 未实现 |
| T11 分组刷新迁移 | NOT_DONE/BLOCKED | 未做 | 未做 | 未做 | — | 依赖 T10 GPU 内核与真实 cache |
| T12 碎片/规格 | NOT_DONE/BLOCKED | 未做 | 未做 | 未做 | — | 依赖 T11 |
| T13 引擎与回放 | PASS(CPU) | 5 tests | 未跑 | 未跑 | `notes/T13.md`，`tests/test_t13.py` | GPUExecutor 仅骨架 |
| T14 调度器与准入 | PASS(CPU 模拟) | 5 tests（A+B/ABC/D+E/组合） | 未跑 | 未跑 | `notes/T14.md`，`tests/test_t14.py` | 虚拟耗时 `simulated=true` |
| T15 分块预填充/成本模型 | NOT_DONE | 未做 | 未做 | 未做 | — | 需真实 SDPA/模型与显存约束 |
| T16 连续批处理 | NOT_DONE/BLOCKED | 未做 | 未做 | 未做 | — | 缺批量 kernel/模型 |
| T17 CUDA Graph | NOT_DONE/BLOCKED | 未做 | 未做 | 未做 | — | 依赖 T16 或 T08 |
| T18 容量与质量回归 | NOT_DONE/BLOCKED | 未做 | 未做 | 未做 | — | 缺权重、先验、许可质量集 |
| T19 异步服务与背压 | PASS(CPU 模拟) | 3 tests（aiohttp 本地） | 未跑 | 未跑 | `notes/T19.md`，`tests/test_t19.py` | FakeExecutor 后端；非全套 OpenAI |
| T20 指标/故障/时间线 | PASS(CPU) | 5 tests | 未跑 | 未跑 | `notes/T20.md`，`tests/test_t20.py` | failpoint 仅测试注入 |
| T21 工作负载/压测/汇总 | PASS(CPU 模拟+本地 HTTP) | 4 tests | 未跑 | 未跑 | `notes/T21.md`，`tests/test_t21.py` | 无真实 tokenizer/模型；P99 样本不足标 insufficient |
| T22 报告与复现 | PASS(CPU) | 3 tests | 未跑 | 未跑 | `notes/T22.md`，`tests/test_t22.py` | 真实实验产物缺失，缺项 N/A |
| T23 最终审计与教学 | PASS(文档，部分能力) | 文档 | 不适用 | 不适用 | 本文件、`docs/walkthrough.md`、`docs/interview.md` | 阻塞项已如实列出 |

## 3. 测试收集与结果

命令（hmz 环境，pytest 临时借用隔离纯 Python 包）：

```bash
cd /mnt/data/hemengzhao/CoT-KVGuard
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=/tmp/pytest_vendor_hmz
/mnt/data/ices204_conda_envs/hmz/bin/python -m pytest -p no:cacheprovider -q runtime_work/tests -k test_cpu
```

结果：**48 passed, 2 deselected, 4 warnings in 22.18s（exit 0）**。2 个 deselected 为 `test_gpu_*`（T03/T10），分别已在单卡 4090 上各自通过；T19/T21 的 aiohttp `NotAppKeyWarning` 为警告不影响结果。

原始只读回归（T00 步骤 4）另跑 `tests/test_policy_bridge.py` 通过；原 `test_prefill_batch.py`、`test_routing_audit.py` 亦已在 T00 前验证 4 passed。原 `test_mixed_stream.py`、`test_refresh_attention.py` 需 CUDA，未在缺模型阶段重跑（其启动会加载随机 QKV 与 Triton，不依赖模型权重，但仍属 GPU 原回归，留待有授权窗口补跑）。

## 4. 负面结果与未证明结论

- 未证明任何整模速度或容量收益；所有模拟指标不得写入 GPU 报表。
- 未证明 mask16 节省 102 MiB 的**实测**收益，只证明地址推导与理论索引字节差。
- `artifacts/offline_head_prior.pt` 不是 `all_sealed` 先验，不能替代 `results/freeze/sealed.pt`。
- 模拟调度器在当前工作负载下差异不显著；不能声称调度器提升吞吐。
- 质量准确率完全未验证（缺本地许可质量集与模型权重）。

## 5. 复现命令

见 `runtime_work/README.md` 与各 `notes/TNN.md`；单卡 GPU 前先执行 `nvidia-smi` 选择空闲卡。
