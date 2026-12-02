# Qwen3-1.7B 全参 SFT 的比较口径

G0、G1、G3a、G3b 共用同一份 Vesta 训练清单和顺序。G2 使用官方发布的 LoopRes 权重。两边都取 Qwen3-8B 教师回复。Vesta 先分层留出 1,500 条；按公开代码用相同长度数组及 seed=42 重建未留出的前 192,000 包，监督 token 为 2,396,222,619，Vesta 为 2,396,009,480。两份清单重合 360,531 条，占 Vesta 454,035 条训练对话的 79.41%。作者没有发布原训练的逐步样本清单。[官方打包实现](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/3e94a59d648ebb54007cd8d7da10e1d3a539c715/loopres/data.py#L78)

在 Vesta 仓库根目录执行：

```bash
.venv-loopres/bin/python runs/qwen17b_loop_shrink_16k/main.py prompt-manifest
.venv-loopres/bin/python -m runs.qwen17b_loop_shrink_16k.generation_quality --arm G2_official --tier seven
```

全量输入保存在 `artifacts/qwen17b_loop_shrink_16k/prompt_manifest/manifest.jsonl`。每行代表一道题，包含官方聊天模板生成的文本、实际 token IDs、长度、指纹、逐次 seed 和两种长度上限。固定 G2 发布版 tokenizer。历史 G2 的完整生成回执齐全时，第一条命令还会核对当时的请求。自训组从同一清单取 token IDs；客户端在发送前核对输入及 seed，完成时核对整组请求。G2 的 HF 预检使用注册的 LoopRes 类，正式生成使用官方 minisgl 的 LoopRes 实现。

七项共 1,817 题、4,187 次请求。数学主榜按官方解析器处理整段回复；代码主榜采用 EvalPlus 扩展测试的 pass@1，同时保留 Base 测试得分。每题先平均多次采样，每个基准先平均各题，七项再等权平均。另行输出 EOS、截断、思考闭合、持续复读、平均输出长度、逻辑层数乘 token 数以及生成阶段壁钟时间。辅助统计保存在各 checkpoint 的 `QUALITY_TIER1` 和 `QUALITY_SEVEN` 回执中。[官方评测配置](https://github.com/NUS-HPC-AI-Lab/LoopRes/blob/3e94a59d648ebb54007cd8d7da10e1d3a539c715/configs/eval.yaml)
