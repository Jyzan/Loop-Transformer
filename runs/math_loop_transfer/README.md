# GSM8K 与 MATH-500

在 H200 工作目录 `/workspace/fudan/jiangyanzuo/Loop-Transformer` 使用已有 `.venv`。
`datasets/math_loop_transfer/` 随 Git 提供。GSM8K 为 ai4s 已冻结的 512 道官方测试题，MATH-500 为同一版本的 500 道官方测试题。

```bash
cd /workspace/fudan/jiangyanzuo/Loop-Transformer
git pull --ff-only
source .venv/bin/activate
mkdir -p tmp/math_loop_transfer
```

将桌面仓库的 `tmp/math_loop_transfer/ai4s-resume.tar.gz` 上传到远端同一路径，然后提交。

```bash
python runs/math_loop_transfer/main.py submit \
  --resume tmp/math_loop_transfer/ai4s-resume.tar.gz \
  --download-missing \
  --gpus 0 1 2 3 4 5 6 7
```

入口校验题目和分片 ID，复用完整回执，有断点的分片从缺失题目续跑。它会启动本项目的队列 watcher，准备缺失权重，再依次完成 GPU 校准、评测、汇总和发布。已经在运行的 watcher 沿用其配置。

Qwen 启用 Thinking，保留原来的 32,768 总上下文。Llama 使用 Instruct 短答，新增 token 上限为 256。队列用实际输入长度测显存和吞吐，并根据完整上下文的 KV1 容量筛选候选。推理出现显存不足时会尝试更小的 batch。权重和逐题结果存在服务器的 `models/` 与 `artifacts/` 下。

```bash
python runs/math_loop_transfer/main.py progress
```

产物在 `artifacts/math_loop_transfer/`。全部分片通过检查后，报告会自动追加到根目录的 `RESULTS.md`。报告标记了各组复用 ai4s 记录的数量，以便核对跨设备比较。
