# Qwen3-0.6B LoopBehind

冻结后训练版 Qwen3-0.6B。零基 Prelude 0–6、循环块 7–20、Coda 21–27。块级阻尼 Euler 步长固定为 0.5。记录 MuSiQue 留出集三跳、四跳各 64 题的配对结果。 [模型卡](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [阻尼更新的论文定义](https://arxiv.org/html/2605.23872v1#S2)

| 条件 | 当前 token 的 Coda 路径 | 循环块历史 KV |
| --- | --- | --- |
| 原生 K1 | 一次原生块前向后进入 Coda | 每层一槽 |
| 同步 Loop2，独立 KV | 两次半步之后进入 Coda | 每轮独立槽 |
| 同步 Loop2，末轮 KV | 两次半步之后进入 Coda | 后一轮覆盖同位置 |
| LoopBehind 刷新 Coda | 当前 token 先用原生首轮输出读出，下一步用两步终点刷新历史 token 的 Coda KV | 后台第二轮同位置覆盖，当前首轮在同一块前向中读取 |

最后一个 token 之前的 prompt 前缀只执行一轮，原生全幅块输出写 Coda KV。独立 KV 组的两张循环缓存起初都使用这次前缀 KV，第二张由复制填入。三个 Loop2 条件的最后一个 prompt token 同步做完两次半步后过 Coda，得到第一个生成 token。LB 从后续生成位置开始流水调度。循环两轮用同一位置编号，后台行只访问因果前缀。预检比较 K1 与 Transformers 带缓存解码、LB 与同步末轮对照的最后 prompt token，以及 LB 打包与串行参考的历史 Coda KV 写入。

使用以 `Answer:` 结尾的 MuSiQue 短答模板，关闭 thinking，贪心解码，最多生成 96 个新 token。模型的官方原生上下文为 32,768 token。短答预算沿用 Warmup / Key Replay 的实验口径。 [Qwen3-0.6B 生成建议](https://huggingface.co/Qwen/Qwen3-0.6B#best-practices)

在独立开发题确认输出格式后，从冻结留出集中排除 `57b3c5b` 原模板试跑的 128 道题，再以固定 seed 抽取这轮的 128 题。整体答复继续用相同的 MuSiQue EM/F1 规则评分。校准候选覆盖原试跑可用的批大小，答复速度按对应前缀重新实测。

## 在 ai4s 提交

在一份包含该实验的 Git checkout 的根目录运行。使用 ai4s 上兼容 BF16 和 PyTorch SDPA 的环境，优先复用已有 `models/Qwen3-0.6B` 权重。入口会在模型缺失时下载固定 revision。

```bash
mkdir -p artifacts/.queue
nohup python -u -m scripts.queue watch >> artifacts/.queue/watcher.log 2>&1 </dev/null &
python runs/qwen06b_loopbehind/main.py --gpus 0 1 2 3 4 5 6 7
watch -n 30 'python runs/qwen06b_loopbehind/main.py progress'
```

已有同一 checkout 的 watcher 时，直接提交实验即可。入口先准备固定面板，再用一张卡 smoke 和校准。四个条件各两分片，均使用该卡型的实测候选 batch。队列按实时空闲显存选 batch，出现 CUDA OOM 时会尝试较小的实测候选。

## 读取结果

`artifacts/qwen06b_loopbehind/PROFILE.json` 保留全部显存候选，最终 `REPORT.md` 比较 batch 1 和全组能容纳的最大共同 batch。在同一张卡上用相同 prompt 和固定 16 步续写测三次，分别报告 TTFT、TPOT 和吞吐。KV 指标区分有效 token 负载、预分配 KV 张量和整个进程的峰值 CUDA 保留显存。同步末轮 KV 与 LB 刷新 Coda 的 KV 张量数相同，LB 另外保留一行后台状态。

八个分片都通过完整性检查后，脚本自动发布 EM、F1、逐题改对/改错、按跳数分层的配对区间和速度对照，并更新根目录 `RESULTS.md`。
