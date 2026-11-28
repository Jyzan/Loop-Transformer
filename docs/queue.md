# GPU 队列

队列入口是 `python -m scripts.queue`。实验入口负责生成任务。状态和尝试日志在 `artifacts/.queue/`，多次启动 watcher 时只有一个实例接管。

```json
{
  "name": "example.seed42",
  "argv": [".venv/bin/python", "-u", "runs/example/main.py", "worker",
           "--microbatch", "{batch_size}", "--gradient-accumulation", "{gradient_accumulation}"],
  "priority": 50,
  "gpu_count": 1,
  "effective_batch_size": 32,
  "batch_profiles": [
    {"batch_size": 16, "peak_mib": 76000, "samples_per_second": 8.4},
    {"batch_size": 8, "peak_mib": 52000, "samples_per_second": 7.9}
  ],
  "complete": "artifacts/example/COMPLETE.json",
  "max_retries": 2
}
```

示例数值仅用于说明格式。正式任务的 `batch_profiles` 来自目标机器上的预检。每组峰值显存加上 `reserve_mib` 后必须低于卡的当前空闲显存，默认额外预留 1024 MiB。选项也支持 `token_budget`，命令用 `{token_budget}` 传给长度感知装批。

- `gpu_indices` 限制物理卡号。队列重新检查 GPU 的计算进程、显存和利用率，并把 UUID 写入任务的 CUDA_VISIBLE_DEVICES。独占机器空载时仍有驱动显存开销，可以依据空载实测调整 `LOOP_QUEUE_IDLE_MIB`。进程与利用率检查继续生效。
- 优先级越高越早取。同级按提交时间。排队中的任务可用 `edit` 调优先级，用 `pop` 取出改动后重新提交。队列硬件状态无法约束队列外其他用户同时启动的进程。
- `after` 接受已提交任务的 ID。依赖全部完成才启动。CPU 汇总可设 `gpu_count: 0`，Omni-Judge 合并评分按一张 GPU 调度。
- OOM 根据日志回落到更小的已测候选。其他退出错误延迟重试。达到重试上限后记录失败并释放卡。训练从最近保存的优化器 checkpoint 继续，Dory 从已落盘的题目继续。
- `complete` 指定 `status=COMPLETE` 的 JSON。是否完成以回执和退出状态为准。GPU 令牌及队列状态不会写入 Git。
