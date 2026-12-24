# KVGuard Runtime 演示脚本

所有演示均在 CPU + FakeExecutor 上运行，输出带 `simulated=true`，不当作 GPU 性能。

## 1. A/B 同时就绪与调度器对照

```bash
cd /mnt/data/hemengzhao/CoT-KVGuard
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=/mnt/data/ices204_conda_envs/hmz/bin/python
$PY -m runtime_work.bench.collision --output runtime_work/runs/<new_id>/collision.json
# 已生成证据：runtime_work/runs/20261224T093635Z_5476a9/collision.json
```

- `ab.ab_ready`：A、B 都在 `L=2592` 就绪，`A.W=512`、`B.W=385`，证明刷新边界处没有多算一步。
- `ab.max_refresh_per_round <= 1`：Aware 的 `max_refresh_inflight=1` 生效，不会假设两个刷新并行。
- `combined`：FIFO / TokenBudget / Aware 在固定四请求轨迹上的模拟指标。

**负结果说明**：当前模拟工作负载里三策略的 `goodput_req_per_s`、`max_wait_ns` 等相同；原因是 FakeExecutor 使用相同虚拟耗时且没有真实分池竞争，调度器差异尚未被工作负载放大。不能宣称“调度器已提升吞吐”；下一步需要真实 KV 池/整模耗时后重跑 T14/T21。

## 2. 切换策略看优先级（CPU 单元测试）

```bash
PYTHONPATH=/tmp/pytest_vendor_hmz PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  $PY -m pytest -p no:cacheprovider -q runtime_work/tests/test_t14.py -k test_cpu_fifo_token_budget_and_aware_priorities -s
```

观察：即将超时的 decode 先于刷新、刷新先于普通 decode、超龄可行动作被提升、被 `max_refresh_inflight` 挡住的刷新有显式 reason 且不阻挡 prefill。

## 3. D 取消、E 复用与旧回调

```bash
$PY -c "from runtime_work.bench.collision import run_de_scenario; import json; print(json.dumps(run_de_scenario(), ensure_ascii=False, indent=2))"
```

观察：D 取消进入 RETIRING 后 E 申请失败；D 完成事件到达后 E 获得同 id、generation=2；再投递 D 旧回调返回 False，`stale_callbacks=1`，E 的 payload/refcount 不变。

## 4. 一个代价/失败场景

```bash
$PY -m pytest -p no:cacheprovider -q runtime_work/tests/test_t19.py -k test_cpu_queue_limit_cancel_slow_consumer_and_shutdown_mid_request -s
```

观察：慢消费者队列满超时记录 `slow_consumer=1`，另一个请求仍完成 4 token；队列满返回 429；运行中 shutdown 后 `pending_events=0`、`slots_occupied=0`。

时间线异常定位示例：

```bash
$PY -m pytest -p no:cacheprovider -q runtime_work/tests/test_t20.py -k test_cpu_timeline_chrome_html_and_delayed_reclaim_diagnosis -s
```

观察：`diagnose_reclaim_delay` 报告请求 R1、page=7、ticket=42、reason=`pending_event`、delay_ns=2800；HTML 含 `slow_consumer/stale_callback/insufficient_memory/duplicate_cancel` 事件与 `diagnostic_sync/loadtest` 标注。
