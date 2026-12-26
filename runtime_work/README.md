# KVGuard Runtime（runtime_work）

**从这里开始：[RTX 3050 Ti 实验课](docs/3050-lab.md)**。已增加真实低比特页池、Triton 掩码寻址、分层迁移、单层小模型合批、CUDA Graph 和本地 HTTP 后端。用 `python -m runtime_work.bench.packed_demo` 运行。服务显式选择 `--backend tiny-packed`；默认 fake 仅用于模拟。旧服务器记录不代表当前本机进度。

本目录是按《KVGuard Runtime 单卡工程实施手册》新增的全部代码、测试、证据与文档；**未修改**原 `cot_kvguard/`、原 `tests/`、原 `bench/`、`pyproject.toml`、Git 历史或任何 `runtime_work/` 之外的文件。

**严格数值对照**请运行 `python -m runtime_work.bench.llama_parity`。新页池配原归约内核在本机随机两层 Llama 的 390 步验证中最大 logits 误差为零。直接分页融合路径有已知浮点差异，仅供实验，不用作论文精度结论。

## 本地学习入口

先读 [从一个请求理解校准](docs/walkthrough.md)。从仓库根目录运行下列命令。Windows 本机可将 python 换成 .venv-cpu\Scripts\python.exe。建议 Python 3.11、PyTorch 2.7.1、Transformers 4.57.6、NumPy，测试另需 pytest、aiohttp、httpx 和与 PyTorch 匹配的 Triton。

```bash
python -m runtime_work.bench.refresh_replay --prompt 2207
python -m runtime_work.bench.tiny_decode --device cpu
python -m pytest -q -p no:cacheprovider runtime_work/tests
```

第一个入口核对固定输入的量化结果，第二个入口运行随机权重的单层自回归注意力。两者均用稠密张量模拟量化误差，不能用于测量打包显存收益。HTTP 服务仍默认使用 FakeExecutor。

## 原服务器环境与历史验证记录

- 解释器：`/mnt/data/ices204_conda_envs/hmz/bin/python`（Python 3.11.18）
- 依赖：torch 2.11.0+cu128、triton 3.6.0、transformers 4.57.6、numpy 2.4.6、aiohttp 3.14.5、httpx 0.29.0
- **pytest 缺失**：hmz 环境暂未安装 pytest；当前用隔离纯 Python pytest 路径运行，未修改任何 env：
  ```bash
  cd /mnt/data/hemengzhao/CoT-KVGuard
  export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=/tmp/pytest_vendor_hmz
  /mnt/data/ices204_conda_envs/hmz/bin/python -m pytest -p no:cacheprovider -q runtime_work/tests -k test_cpu
  ```
- 硬件：8×RTX 4090 24GB（不是 5090），用户已授权单卡串行；GPU0 曾被其他用户占用，使用 GPU1–7 并设 `CUDA_VISIBLE_DEVICES=<空闲卡>`。
- 固定资产缺失：`results/freeze/sealed.pt`、`results/aime60_round1/bf16/aime2025_1.json`、`DeepSeek-R1-Distill-Llama-8B` 权重均不在 `/mnt/data/hemengzhao`；`/mnt/data` 只剩 8.5 GB，无法下载约 16 GB 权重。`artifacts/offline_head_prior.pt` 存在但 metadata 无 `kind=all_sealed`，仅可作 long-range 对照。

## 支持 / 不支持矩阵

| 能力 | 原仓库已具备 | 本次新增 | CPU 验证 | GPU 验证 | 整模验证 | 仍有限制 |
| --- | --- | --- | --- | --- | --- | --- |
| 长度/刷新边界与策略参考 | 是（`calibration_pages` 等） | T01 `positions.py`/`policy.py`/`reference.py` | 通过 `test_t01.py` | 未跑 | 未跑 | P<32、M=0 明确报错 |
| 显存账本三口径 | 否 | T03 `accounting.py`/`memory.py` | 通过 `test_t03.py` CPU | 通过 GPU tensor 对照 | 未跑 | 真实 `MixedStream`/`RefreshCache` 账本需 T08 整模接线 |
| 时间线与数值比较 | 否 | T04 `trace.py`/`compare.py`/`profile.py` | 通过 `test_t04.py` | 未跑 | 未跑 | 未接真实模型 logits |
| V mask16 寻址 | 否（仅旧 vb/vo） | T05 `v_layout.py`/`check_layout.py` | 穷举 1820 masks 全 0 失败 | 未写/未跑 Triton | 未跑 | 仅 CPU 寻址；T06/T07 内核未实现 |
| 请求状态机/页池/退役 | 否 | T09 `request.py`/`memory/pool.py`/`retire.py` | 4 passed（含 10000 步 fuzz） | 未跑 | 未跑 | 无真实 CUDA event 驱动 |
| 逻辑页表与固定规格池 | 否 | T10 `memory/table.py`/`device_pool.py`/`kernels/paged.py` | 通过 | 通过 device 表/掩码地址 | 未跑 | T10 paged attention Triton 未实现；T11/T12 未做 |
| 单 worker 引擎/回放 | 否 | T13 `engine.py`/`executor.py`/`bench/replay.py` | 5 passed | 未跑 | 未跑 | GPUExecutor 仅骨架；无模型前向 |
| 调度器与准入 | 否 | T14 `scheduler.py`/`admission.py`/`bench/collision.py` | 5 passed（A+B/ABC/D+E/组合） | 未跑 | 未跑 | 模拟耗时带 `simulated=true`，非 GPU 报表 |
| 异步服务/SSE/背压 | 否 | T19 `serve/*.py`/`bench/client.py` | 3 passed | 未跑 | 未跑 | 仅 127.0.0.1；FakeExecutor 后端；非 OpenAI 全兼容 |
| 指标/故障注入/时间线 | 否 | T20 `metrics.py`/`bench/faults.py`/`bench/timeline.py` | 5 passed | 未跑 | 未跑 | failpoint 仅测试注入 |
| 工作负载/压测/汇总 | 否 | T21 `bench/workload.py`/`loadgen.py`/`summary.py` | 4 passed（含本地 HTTP 开环） | 未跑 | 未跑 | 无真实 tokenizer/模型耗时；P99 样本不足时标 insufficient |
| 报告/复现/文档 | 否 | T22 `bench/report.py`/`reproduce.py`/README/docs | 3 passed | 未跑 | 未跑 | 真实实验产物缺失，缺项写 N/A |
| 单请求 eager/分块预填充/批处理/CUDA Graph/整模容量与质量 | 部分（原 `stream_rollout.py` 等） | 未新增通过实现（T08/T15–T18 阻塞或未做） | 未验证 | 未验证 | 未验证 | 缺权重、prior、AIME 输入与磁盘空间 |

## 运行命令

```bash
cd /mnt/data/hemengzhao/CoT-KVGuard
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/mnt/data/ices204_conda_envs/hmz/bin/python

# 全部 CPU 测试（当前 48 passed, 2 GPU deselected）
PYTHONPATH=/tmp/pytest_vendor_hmz PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  $PY -m pytest -p no:cacheprovider -q runtime_work/tests -k test_cpu

# 单卡 GPU 测试（先看 nvidia-smi 选空闲卡）
CUDA_VISIBLE_DEVICES=1 $PY -m pytest -p no:cacheprovider -q runtime_work/tests/test_t03.py -k test_gpu
CUDA_VISIBLE_DEVICES=2 $PY -m pytest -p no:cacheprovider -q runtime_work/tests/test_t10.py -k test_gpu

# 只读基线（创建独占 run）
$PY -m runtime_work.bench.preflight --create-run

# V mask16 穷举寻址
$PY -m runtime_work.bench.check_layout --output runtime_work/runs/<id>/checks.json

# 碰撞场景与三策略模拟指标
$PY -m runtime_work.bench.collision --output runtime_work/runs/<id>/collision.json

# 本地服务（仅 127.0.0.1，FakeExecutor 后端）
$PY -m runtime_work.kvguard.serve.server --port 8000
$PY -m runtime_work.bench.client --url http://127.0.0.1:8000 --prompt xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx --max-tokens 5 --stream
```

## 性能口径与限制

- **TTFT** = 首个有效输出时刻 − 到达时刻（含排队）；**TPOT** = (末 token − 首 token)/(输出数−1)，<2 输出为 `N/A`；**ITL** = 同请求相邻 token 就绪时间差，分别给全体间隔与逐请求最差值；**输出吞吐** = 成功输出 token 总数 / 同一观察秒数；**Goodput** = 成功且满足预设 SLO 的请求数 / 同一秒数。
- 单位为 seconds 与 bytes；客户端/服务端分别统计不相减；P99 使用排序后第 `ceil(0.99N)` 项，样本 <100 标为 `insufficient(<100 samples)`，零成功时延迟为 `N/A` 而非 0。
- 所有模拟指标（FakeExecutor、虚拟耗时）都带 `simulated=true`，**禁止**与 GPU 实测混表。本 README 不报告整模 GPU 性能数字；真实数值需补齐模型权重与 `results/freeze/sealed.pt` 后在单卡上按 T02/T08/T18 重跑。
- 解析验算（非实测性能）：T03 的 BF16 KV 容量 4356 MiB 来自 `bf16_kv_bytes(32,8,32800+2048)` 的精确公式，原始列见 `runtime_work/kvguard/accounting.py` 与 `notes/T03.md`；V mask16 272 页索引理论差值原始列见 `runtime_work/runs/20261224T090919Z_b351a3/checks.json` 的 `hand_samples.index_mib_old_272x32x8` 与 `index_mib_new_272x32x8`，仅为地址空间核算，不是实测收益。
- 限制：T06/T07（mask16 Triton）、T08（真实模型 eager）、T11/T12（refresh 分组与碎片）、T15–T18（分块预填充/批处理/图/整模容量质量）均未完成；T02 原脚本复现与整模基线受阻于缺资产与磁盘。
