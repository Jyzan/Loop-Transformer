# Loop Transformer

研究连续循环、跨轮 KV 复用和循环后缀缩减。仓库包含清华的 Dory Paged LoopBehind 评测，以及 Qwen3-4B 的 Warmup / Key Replay 训练与评测。

## 目录

| 目录 | 用途 |
|---|---|
| `runs/<实验名>/` | `main.py`、实验协议、模型实现及专用评分逻辑 |
| `scripts/train/` | 通用阶段执行和 checkpoint 交接 |
| `scripts/eval/` | 通用评分前分片合并与完整性核对 |
| `scripts/smoke/` | CUDA 环境检查和队列预检提交 |
| `scripts/report/` | 进度查询、完整结果汇总、更新 `RESULTS.md` |
| `scripts/queue.py` | Linux 本机 GPU 优先队列 |
| `artifacts/<实验名>/` | 日志、分片输出、checkpoint、profile、完成回执 |
| `datasets/` | 冻结数据和来源说明 |
| `models/` | 在服务器本地下载的权重 |
| `tmp/` | 临时探针与手动传输文件 |

新克隆的仓库可以按需用 `mkdir -p artifacts models tmp` 创建本地目录。

## 环境

在服务器 VS Code 的 Linux 终端进入仓库根目录。推荐 Python 3.11。先用 `nvidia-smi` 核对驱动、GPU 型号、卡号和空闲容量。CUDA wheel 按服务器驱动选择。清华 Dory 的已知兼容配置使用 vLLM 0.25.1 的 CUDA 12.9 变体，PyTorch 2.11，Transformers 5.14.1。安装后用项目 smoke 检查实际 CUDA、BF16 和 paged FA2 接口。 [PyTorch 安装](https://pytorch.org/get-started/previous-versions/) · [vLLM CUDA 安装](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)

只跑 Warmup 时可以单独安装 PyTorch。下面给出 CUDA 12.8 wheel 的方式。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.smoke.environment --out tmp/environment.json
```

需要 Dory 时建议按 vLLM 发布页在独立环境安装可兼容的 wheel，让其解析匹配的 PyTorch。以下命令使用 `uv`，适用于支持 CUDA 12.9 的 Linux 驱动。

```bash
python3.11 -m venv .venv-dory
source .venv-dory/bin/activate
python -m pip install uv
uv pip install 'vllm==0.25.1+cu129' --extra-index-url https://wheels.vllm.ai/0.25.1/cu129 --torch-backend=cu129
uv pip install -r requirements.txt
uv pip check
python -m scripts.smoke.environment --paged-fa2 --out tmp/environment-dory.json
```

现有的厂商镜像环境也可以使用。以环境检查与实验预检记录的版本为准。四张卡的可用显存取自实测，每项提交保留工作区间。 [NVIDIA H200 硬件说明](https://www.nvidia.com/en-us/data-center/h200/)

## 实验约定

- 从仓库根目录执行 `python runs/<实验名>/main.py ...`。实验目录拥有数据划分、模型、层号、采样和判分口径。
- 独立 seed、策略或分片各用一张卡。队列在启动前检查进程、显存和利用率，按优先级使用空闲的可见卡。共享服务器通过 `--gpus` 指定获准使用的卡。
- watcher 可通过 `--keepalive-gpus` 在获准使用的空闲卡上保留 CUDA 上下文。任务启动前自动释放选中卡的保活。 [队列说明](docs/queue.md#空闲-gpu-保活)
- 补交有断点的任务时使用同一份冻结协议。每组报告实际 commit、运行配置、选点和配对结果。生成任务区分输出上限、模型上下文和推理上限。
- 正式报告从完整 `COMPLETE.json` 和 `RESULTS.json` 生成。保持逐题输出、checkpoint 与协议可追溯，按独立 dev 选点。短版与完整面板分别报告。
- 权重、checkpoint、队列状态和临时 GPU 日志存在服务器本地。GitHub 普通 Git 在单文件超过 50 MiB 时提示，超过 100 MiB 时阻止上传。本仓库包含适用于两套迁移实验的小文件和压缩面板。 [GitHub 文件限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) · [数据来源](datasets/README.md)

### 新实验统一入口

新实验通过 `python runs/<实验名>/main.py submit ...` 一次提交。实验协议和配置放在 `runs/<实验名>/`，入口复用 `scripts/` 中的通用流程，所有日志和产物写入 `artifacts/<实验名>/`。

1. 入口先将 smoke 和显存校准交给通用队列。在目标卡型上用有代表性的序列长度验证实际执行路径，测量候选 batch 的峰值显存和吞吐。训练实验的 smoke 还要覆盖前向、反向、保存、重载和评测。
2. 预检通过后，入口自动将各设置、seed 或评测分片提交为独立任务，由队列按优先级和可用 GPU 调度。训练任务完成后自动评测由 dev 选出的 checkpoint，纯评测任务直接进入推理和评分。队列按实时空闲显存和实测吞吐选 batch，遇到 OOM 时尝试更小的已测候选，训练保持协议规定的有效 batch size。
3. 所有必需任务完成后自动合并结果。报告任务读取完整的 `COMPLETE.json` 和 `RESULTS.json`，生成实验的 `REPORT.md`，再更新根目录的 `RESULTS.md`。根报告只收录北京时间最近两个自然日完成的实验。
4. 各阶段通过队列依赖和完成回执接续。上游失败达到重试上限时，阻止依赖它的阶段启动，独立任务继续调度。重提同一实验时核对 commit、协议和已有产物，复用通过的阶段并从可用断点继续。用 `progress` 查看阶段、日志和基于实测吞吐的预计完成时间。

Qwen3-4B Warmup / Key Replay 短版使用统一入口。启动 watcher 并准备模型后可直接提交。

```bash
python runs/warmup_key_replay_deadline/main.py submit --gpus 0 1 2 3
python runs/warmup_key_replay_deadline/main.py progress
```

`submit` 负责准备冻结数据，预检通过后按数据线、组别和 seed 提交训练与评测。最终报告回执为 `artifacts/warmup_key_replay_deadline/REPORT_COMPLETE.json`。`runs/warmup_key_replay/main.py` 可用同一命令提交完整版。排查预检时可单独用 `prepare`、`submit-smoke` 和 `submit-workers`。

### Dory 的手动提交与显存校准

1. 手动提交实验的 `submit-smoke`，查看 `progress` 和日志，等模型预检完成。Dory 的回执为 `artifacts/dory_loopbehind/smoke/SMOKE.json`。
2. 手动提交 `submit-calibration`。它在一张卡上逐个测试五种策略，默认用 8,192 和 16,384 token 的输入测并发请求数 8、16、24、32。每个配置先跑 prefill，再用固定续写测短程解码吞吐和 CUDA 保留显存峰值。报告为 `artifacts/dory_loopbehind/calibration/PROFILE.json`。等报告状态为 `COMPLETE`，并确认每种待跑策略至少有一个 `ok` 候选。
3. 检查预检和校准对应当前 Git commit、模型权重和目标卡型，再手动执行 `submit`。队列按任务实际获配的显存，选出预留空间后仍能容纳、且实测吞吐最高的候选。CUDA OOM 时可降到较小的实测候选。训练任务维持协议指定的有效 batch size。
4. 提交后用 `progress`、队列日志和 GPU 负载确认任务已启动。以实际吞吐更新预计完成时间。评测合并完成后检查 `COMPLETE.json` 与 `RESULTS.json`，再生成报告。

从下载权重到提交、查进度和生成报告的逐行命令见 [guide.txt](guide.txt)。

LoopBehind 主线的逐题统计、跨基准和消融使用 `python runs/dory_loopbehind_recovery/main.py`。 [恢复实验运行说明](docs/loopbehind-recovery.md)

迁移来源为清华 Dory 实现 `2310f4c`、Warmup 训练实现 `0662be1` 和短版面板 `77827ce`。Dory 保留原始生成和评分口径，分片、断点记录与 GPU 调度在新仓库中执行。

GSM8K ? MATH-500 ? H200 ????? [?????????](runs/math_loop_transfer/README.md)?
