# T23 读者独立练习

所有故障/扰动只在测试副本或测试注入 failpoint 中做，不改原目录与真实模型。

## 练习 1：改一个 mask 让对照失败

- 入口：`runtime_work/tests/test_t05.py` / `runtime_work/bench/check_layout.py`
- 做法：把 `v_layout.validate_mask` 临时改为接受任意 popcount，再运行穷举检查。
- 预期：非法 popcount 检查失败，或 group/channel 计数出现非零失败；恢复后 `checks.json` 三类失败计数回到 0。
- 常见错因：只改测试预期而不恢复 `validate_mask` 的有限枚举校验。

## 练习 2：将 B 延后 1 步观察冲突变化

- 入口：`runtime_work/bench/collision.py::run_ab_scenario`
- 做法：在副本中把 `engine.add("B", ... arrival_step=now)` 的 now 改为 `now+1` 或调整 B 的 arrival。
- 预期：A、B 不再在 L=2592 同时就绪（硬断言失败或 A.W/B.W 不再同时为 512/385），需要重新对齐 127/385 锁步差。
- 常见错因：以为延后 1 步仍会恰好同时到达边界，忽略 127 token 差值。

## 练习 3：故意投递旧事件验证代次

- 入口：`runtime_work/tests/test_t09.py::test_cpu_acceptance_d_cancel_e_reuse_and_old_event`
- 做法：在 E 获得同 id 新代次后，先调用 `retire.deliver_event(d, ev_d)`，再检查 E 的 `slot_state(e).payload/refcount/owners`。
- 预期：返回 False，`stale_callbacks=1`，E 数据与引用数不变；若删掉 generation 校验会污染 E 或触发 DoubleFree。
- 常见错因：只检查异常未抛，不检查 E 的 payload/引用。

## 练习 4：从 JSONL 手算 TTFT 与 goodput

- 入口：`runtime_work/bench/summary.py` 与 `runtime_work/tests/test_t21.py::test_cpu_handcrafted_metric_acceptance_and_p99_insufficient`
- 做法：用 arrival=0ms、输出 20/30/50ms 的一条记录，手算 TTFT、TPOT、ITL；再用 2 秒窗口 4 请求 2 达标，手算 goodput。
- 预期：TTFT=20ms，TPOT=15ms，ITL=[10,20]ms；goodput=1 req/s；样本 <100 时 P99 返回 `insufficient(<100 samples)` 而非伪数值。
- 常见错因：把到达后的排队时间不算进 TTFT，或把失败/拒绝从分母剔除。

## 练习 5：从图中找一次性能退化

- 入口：`runtime_work/bench/timeline.py` 与 `runtime_work/tests/test_t20.py`
- 做法：构造一份包含 `cancel -> retire_wait(reason=pending_event, page, ticket) -> free` 的事件，调用 `diagnose_reclaim_delay` 与 `events_to_html`。
- 预期：诊断定位请求、页号、提交 ticket、延迟原因与 delay_ns；HTML 标出 `simulated/diagnostic_sync/loadtest`。
- 常见错因：把 GPU elapsed_time 加到 CPU monotonic_ns 上导致时间线错位；这是手册明令禁止的。
