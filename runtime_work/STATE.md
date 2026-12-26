# KVGuard Runtime STATE

## 本地 RTX 3050 Ti 更新

见 [实验课与代码导航](docs/3050-lab.md)。Python 3.11 + PyTorch 2.7.1+cu118，运行 runtime_work/tests、tests/test_policy_bridge.py 和 tests/test_mixed_stream.py 共 69 项通过。新增测试包括 32 层 8 KV 头合成校准、非对齐输入、掩码分页内核、刷新取消与槽复用、单层批处理和图重放、真实张量 A/B/C 冲突、本地 HTTP/SSE。两层随机 Llama 严格路径经过 390 步 logits 零误差验证。融合路径存在已知数值偏差，服务默认严格。正式模型权重、真实先验和大卡性能未验证。

当前分块按活跃 decode 数调整单层投影长度，尚未拟合耗时模型。K 按全局预算连续分配，每层迁移后释放暂存；一次调度动作执行整个刷新。显存准入示例按页池预算预留，未覆盖进程总峰值。尚未完成整模多层 runner、真实服务负载下的三策略消融和质量评测。旧版模拟记录单列。

## 以下为早期服务器记录

- 当前版本：`146858545969ae04925950e5ac1a0f35cefc29e0` + `runtime_work/`（未提交）
- 已通过卡（CPU）：T00、T01、T03、T04、T05、T09、T10、T13、T14、T19、T20、T21、T22、T23（文档）
- 已通过卡（GPU 子项）：T03（`test_gpu_tensor_storage_accounting`）、T10（`test_gpu_stable_device_table_and_masked_read`），单张空闲 4090
- 阻塞/未实现卡：T02（缺模型权重、sealed.pt、AIME JSON，`/mnt/data` 仅 8.5GB 无法下载 16GB 权重）；T06/T07（mask16 Triton 内核未实现）；T08（缺模型/先验）；T11/T12（依赖 T06/T08 与真实 cache）；T15–T18（缺模型/真实内核）
- 下一张卡：在补齐模型权重 + `results/freeze/sealed.pt` + `results/aime60_round1/bf16/aime2025_1.json` 并释放磁盘后，按 T02→T06→T07→T08→T11→T12→T15→T16→T17→T18 推进；否则保持阻塞并仅维护 CPU/模拟项
- 最近有效命令（前缀 `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=/tmp/pytest_vendor_hmz /mnt/data/ices204_conda_envs/hmz/bin/python -m pytest -p no:cacheprovider -q`）：
  - `runtime_work/tests -k test_cpu` → **48 passed, 2 deselected, 4 warnings in 22.18s**，exit 0
  - T03 GPU `-k test_gpu`（CUDA_VISIBLE_DEVICES=1）→ 1 passed；T10 GPU `-k test_gpu`（CUDA_VISIBLE_DEVICES=2）→ 1 passed
  - `python -m runtime_work.bench.preflight --create-run` → run `20261224T090156Z_a55043`
  - `python -m runtime_work.bench.check_layout --output runtime_work/runs/20261224T090919Z_b351a3/checks.json` → exit 0，失败计数全 0
  - `python -m runtime_work.bench.collision --output runtime_work/runs/<id>/collision.json`（命令见 README；测试覆盖同逻辑）
- 默认开关：layout=legacy；V mask16 仅 CPU 寻址；服务端仅 127.0.0.1 + FakeExecutor/FIFOPlanner；chunk=4；alpha=1.0；所有虚拟指标 `simulated=true`，不得进入 GPU 报表
- 环境：hmz Python 3.11.18，torch 2.11.0+cu128，transformers 4.57.6，triton 3.6.0，numpy 2.4.6，aiohttp 3.14.5，httpx 0.29.0，pytest 缺失（临时借用隔离纯 Python pytest，用户称将安装到 hmz，尚未安装）；GPU 8×RTX 4090 24GB
- 资产：缺 DeepSeek-R1-Distill-Llama-8B 权重、`results/freeze/sealed.pt`、`results/aime60_round1/bf16/aime2025_1.json`；`artifacts/offline_head_prior.pt` 非 all_sealed；`/mnt/data` 剩 8.5GB
- 全部修改仅在 `/mnt/data/hemengzhao/CoT-KVGuard/runtime_work/`；文档见 `runtime_work/README.md`、`runtime_work/docs/audit.md`、`walkthrough.md`、`interview.md`、`demo.md`
