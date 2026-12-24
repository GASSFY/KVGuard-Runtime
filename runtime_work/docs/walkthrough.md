# T23 调用链讲解：从输入 2207 到释放

以 P=2207、M=3（输出上限 3，强制继续到边界用于讲解刷新）为例，追踪模块与张量/表更新：

1. **到达与准入**：`Request("R", P=2207, max_new=3)` 构造时校验 P≥32、M≥1，`boundary = 32 + 128 * calibration_pages(2207) = 2592`。`Engine._receive_messages` 记录 arrival；`_admit` 通过 `SlotTable.bind` 得到 `slot` 与 `generation`，`Request.admit` 置 PREFILLING。
2. **预填充**：调度器生成 `Action(kind="PREFILL", estimated_new_bytes, estimated_duration_ns)`；`FakeExecutor` 返回虚拟 `CompletionEvent(simulated=true)`；提交完成时 `Request.complete_prefill(first_token)` → CALIBRATING，`W=0, emitted=1`。此时 L=P=2207，`layout(2207) = (16, 127)`：16 个完整逻辑页，尾长 127。
3. **解码写入**：第一次 decode 的 `next_write(2207)` 得 `write_position=2207, tail_slot=159, visible=2208, read_packed_pages=16`；先读旧 16 页，再写入本地尾槽 159；提交后 L=2208，`(L-32)%128 == 0`，封存第 16 页（0-based），`layout(2208)=(17,0)`。
4. **V 与 K 的存储差异**：刷新前 V 已按页压缩（旧布局 `vc/vm/vb/vo`，新布局目标 `vc/vm/mask` mask 16-bit 每页每头）；K 暂存在 `RefreshCache.keys` 高精度 BF16（32层×8头×boundary×128）。这解释了为何 T03 要把 `refresh.keys/refresh.q` 作为 staging 单列，而不能只信 `RefreshCache.nbytes()`。
5. **继续 385 次追加**：每步提交后 L 增 1；第 385 次追加后 L=2592=boundary，`Request.append_decode` 自动转 REFRESH_READY；此后在 `Engine._validate_plan` 中 phase REFRESH_READY 只允许 `REFRESH_GROUP`，禁止再多算一步 decode。
6. **刷新分组与发布**：调度器（T14）受 `max_refresh_inflight=1` 限制，生成 `REFRESH_GROUP`；提交时 `start_refresh` 置 REFRESHING。按 T10 的顺序：为每组目标页在对应池 `reserve` → 写码与元数据 → 记录事件 → `PageTable.publish(slot, layer, logical, physical_id, generation)`（同时更新稳定地址的 `device_ids` int32 表）。失败时 `rollback_pending` 撤销未发布预留并等待在途事件。K 的 levels 来自 `levels_from_cache`（全局一次，alpha=1.0，不能每层组各自按 2.453125 定档）。
7. **完成刷新与释放**：所有组完成 → `finish_refresh` → PACKED；继续 decode 到输出上限后 `finish("max_new")` → FINISHING；下一步 `RELEASE` 动作完成 → `release_resources` 要求 `pending_events` 为空 → RELEASED → `SlotTable.unbind` 释放 slot。被取消的请求先进入 CANCELLING，仍等待在途事件；旧 generation 回调经 `RetireQueue.deliver_event` 只记 `stale_callbacks`，不触碰复用后的新页。

## 被拒绝请求如何解释原因

- 诊断格式：`RequestDemand` 超过空系统容量 → `MemoryAdmission.admit_request` 返回 `(False,"too_large")`；临时池不足进入有界等待，超过 `max_wait_rounds` 返回 `(False,"rejected_wait_timeout")`；服务队列满由 `WorkerBridge.submit` 抛 `BridgeError(429,"server queue full","queue_full")`。
- 原因可来自 `MemoryAdmission.rejected[rid]`、`Engine.summary()` 对应请求的 `final_reason`、或 HTTP 错误 JSON 的 `error.type`（不包含 prompt 与路径）。
- 示例：`runtime_work/tests/test_t14.py` 验证 too_large/wait_timeout；`test_t19.py` 验证 413/429/422；`test_t20.py` 验证 `insufficient_memory` 事件与时间线显式 reason。
