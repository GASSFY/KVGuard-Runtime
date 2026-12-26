# 一个请求什么时候需要重新量化历史 K？

本页先讲稠密参考路径。掌握后继续阅读 [3050 Ti 上的真正打包与调度](3050-lab.md)。

先只看一个请求。模型读入 2207 个 token 后已经能预测第一个输出。此时缓存里仍只有 2207 个位置，因为刚预测出的 token 还没有作为下一轮输入。输出上限为 3 时只能再追加两次 KV，最终长度 2209，根本不会刷新。

## 先预测，再跑固定输入回放

运行 `python -m runtime_work.bench.refresh_replay --prompt 2207`。这个实验用两层、每层两个 KV 头的随机张量和合成先验。它会对照论文回调检查整条历史的 K/V 和精度图。输出 ID 固定，只用于推动状态机。

1. 先保留 32 个 sink。剩余 2175 个位置能装满 16 页，还余 127 个。Q 的统计到这里结束。
2. 下一步先把新 K/V 写入尾槽 159，注意力看见自身以及旧历史，算完再封页。V 可以立即量化，K 仍保留高精度。
3. 在 512 步窗口内，最后一个完整页结束于 32 + 20 × 128 = 2592。此时共追加 385 次 KV，已经产生第 386 个输出。
4. 用 prompt 的 Q、20 页 K 的逐通道平均极差和头先验做一次全局分配。回放的精度图形状为 [2,2,128]。同一张图作用于历史完整页和之后封存的 K 页。回放再追加 257 步，最终长度 2849。

练习：把 2207 改成 2208，先猜刷新点为什么会跳到 2720。根据完整页数再算一次。

## 再看两个请求交错执行

运行 `python -m runtime_work.bench.tiny_decode --device cpu`。这次每一步都把上一步实际预测的 ID 喂给单层注意力。159 和 160 只相差一个位置，刷新时却分别需要追加 385 和 512 步。测试还会检查交错生成与单独生成的 ID 序列是否一致。

两个例子都保留稠密 K/V。原始打包实现见 bench/efficiency/refresh_stream.py。新引擎的动态页表发布、分组迁移和 GPU 异步回收尚未接入这两个例子。普通 FakeExecutor 只演示状态变化，不能用来验证量化或模型质量。
## 被拒绝请求如何解释原因

- 诊断格式：`RequestDemand` 超过空系统容量 → `MemoryAdmission.admit_request` 返回 `(False,"too_large")`；临时池不足进入有界等待，超过 `max_wait_rounds` 返回 `(False,"rejected_wait_timeout")`；服务队列满由 `WorkerBridge.submit` 抛 `BridgeError(429,"server queue full","queue_full")`。
- 原因可来自 `MemoryAdmission.rejected[rid]`、`Engine.summary()` 对应请求的 `final_reason`、或 HTTP 错误 JSON 的 `error.type`（不包含 prompt 与路径）。
- 示例：`runtime_work/tests/test_t14.py` 验证 too_large/wait_timeout；`test_t19.py` 验证 413/429/422；`test_t20.py` 验证 `insufficient_memory` 事件与时间线显式 reason。
