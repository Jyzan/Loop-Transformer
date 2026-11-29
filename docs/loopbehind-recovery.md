# LoopBehind 恢复实验

## 提交

在 Vesta 的仓库根目录启用现有 `.venv`。等同一 checkout 上的实验完成后拉取代码并重启 watcher，使其读取已获准共用的保活配置。

```bash
git pull --ff-only
source .venv/bin/activate
mkdir -p artifacts/.queue
python -m scripts.queue stop
nohup python -u -m scripts.queue watch --keepalive-gpus 0 1 2 3 >> artifacts/.queue/watcher.log 2>&1 </dev/null &
python runs/dory_loopbehind_recovery/main.py
watch -n 30 'python runs/dory_loopbehind_recovery/main.py progress'
```

Vesta 默认使用 GPU 0–3，按脚本的绝对路径以及与设备 UUID 对应的 `--worker-gpu` 参数识别 `vision_opd.py`。允许每卡一条不超过 1024 MiB（1 GiB）的已确认保活 worker，队列按实测剩余显存选 batch，并在任务尝试中记录共用进程。其他 GPU 进程沿用占用检查。

只补 BBEH 的 CPU 统计时，用 `python runs/dory_loopbehind_recovery/main.py --stats-only`。脚本校验冻结计划、逐题 ID、seed 和汇总答对数，再按 23 个子任务分层做 5,000 次配对 bootstrap。输出在 `artifacts/dory_loopbehind_recovery/bbeh_paired/`，包括改对/改错计数、总体与子任务区间。

默认评测 IMO-AnswerBench 400 题和 Omni-MATH 难度至少 7 且有答案的 907 题，沿用五种策略与固定的生成预算。Omni-Judge 先检查官方 `tokenizer.json` 的 ByteLevel 编解码往返，再用一对已知正误答案完成 GPU smoke。若全量补判全部返回 unresolved，汇总任务会报错并保留逐题 judge 记录。

机制线使用固定 seed 从 BBEH-Mini 的每个子任务抽 4 道，共 92 道，用于筛选。K4 在完整刷新与只刷新 SWA、只刷新 Full Attention、只刷新 K、只刷新 V 之间配对。选择性写入作用于已进入后台循环的 token，当前 token 正常写入 K 和 V，各组保留相同的 Coda 计算路径。深度线比较 K2/K4 上的 `native_last`、`lb_o1` 和 `lb_progress`，prefill 和解码使用各自的深度。可显式追加 `--depths 2 4 6 8` 做超出官方 1–4 轮示例范围的外推。可在首次正式提交时加 `--extra-seeds 1042 2042`，对两个基准用三条核心策略补两次采样，种子区间与基准种子互不重叠。 [Dory 官方模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16#best-practices)

首次 GPU 提交会冻结 `artifacts/dory_loopbehind_recovery/STUDY.json`。同一计划可以重提以复用完成回执。各策略的实测显存和吞吐来自对应深度与刷新规则的校准。结果按基准、种子或消融条件写入实验目录，所有条件完成后自动发布配对比较和速度汇总到 `summary/REPORT.md` 与根目录 `RESULTS.md`。

清华恢复连通后，可在该机具有可用 Dory 环境和模型权重的 Git checkout 上分担 IMO。Vesta 首次正式提交可用 `--benchmarks omni_math`，将 IMO 留给清华。

```bash
python runs/dory_loopbehind_recovery/main.py --site tsinghua --gpus 0 1 \
  --benchmarks imo_answerbench --no-ablations --skip-bbeh-stats
```

## Ouro 与 Dory 的机制对照

清华已完成的 Ouro-1.4B GSM8K 实验用 1,319 道官方测试题，8-shot、贪心解码。共享一槽的滞后解码答对 5 题（0.38%），循环槽隔离的三槽版本答对 940 题（71.27%），两轮原生基线答对 851 题（64.52%）。三槽版本在固定解码步数的 TPOT 对照中比四轮原生快 1.51×–1.90×，具体倍数随 batch 变化。两轮原生基线用于准确率对比。

Dory 的 Vesta BBEH-Mini 实验用同一批 460 道题，`lb_o1` 答对 229 题（49.78%），`lb_progress` 答对 252 题（54.78%）。两者采用同一个 Output KV 槽的布局，`lb_progress` 随循环推进刷新历史位置。延迟和显存用各策略的正式分片与短程校准分别报告。待检验的统一假设是，滞后循环的退化出现在读出路径中与当前循环深度失配的缓存位置，可能在循环块边界，也可能在 Coda。两个模型分别在各自的基准内验证干预效果。
