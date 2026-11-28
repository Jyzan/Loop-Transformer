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

- 从仓库根目录执行 `python runs/<实验名>/main.py ...`。实验目录拥有数据划分、模型、层号、采样和判分口径。先完成该实验的 smoke，再提交正式任务。
- 独立 seed、策略或分片各用一张卡。队列在启动前检查进程、显存和利用率，按优先级使用空闲的可见卡。显存校准记录 batch、长上下文峰值和吞吐。OOM 可改用较小的已测候选，训练有效 batch 和数据顺序保持一致。
- 补交有断点的任务时使用同一份冻结协议。每组报告实际 commit、运行配置、选点和配对结果。生成任务区分输出上限、模型上下文和推理上限。
- 正式报告从完整 `COMPLETE.json` 和 `RESULTS.json` 生成。保持逐题输出、checkpoint 与协议可追溯，按独立 dev 选点。短版与完整面板分别报告。
- 权重、checkpoint、队列状态和临时 GPU 日志存在服务器本地。GitHub 普通 Git 在单文件超过 50 MiB 时提示，超过 100 MiB 时阻止上传。本仓库包含适用于两套迁移实验的小文件和压缩面板。 [GitHub 文件限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) · [数据来源](datasets/README.md)

从下载权重到提交、查进度和生成报告的逐行命令见 [guide.txt](guide.txt)。

迁移来源为清华 Dory 实现 `2310f4c`、Warmup 训练实现 `0662be1` 和短版面板 `77827ce`。Dory 保留原始生成和评分口径，分片、断点记录与 GPU 调度在新仓库中执行。
