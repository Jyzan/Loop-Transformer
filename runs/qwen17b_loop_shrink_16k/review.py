"""Render the training release review from complete H200 and official-scoring receipts."""

import os
from pathlib import Path
from statistics import mean

from scripts.common import ROOT, read
from scripts.report.append_results import table


def render(protocol, smoke, profile, result):
    official = protocol["arms"]["G2_official"]
    evaluation = protocol["evaluation"]
    reference = evaluation["reference_percent"]
    if any(receipt["status"] != "COMPLETE" for receipt in (smoke, profile, result)):
        raise ValueError("The review requires complete preflight, calibration and G2 reconciliation")
    if (set(result["benchmarks"]) != set(reference["order"])
            or result["arm"] != "G2_official" or result["checkpoint"] != official["revision"]
            or result["scorer_revision"] != evaluation["upstream_revision"]):
        raise ValueError("The seven-benchmark result does not match the frozen protocol")

    benchmarks = []
    for name in reference["order"]:
        r = result["benchmarks"][name]
        lo, hi = r["question_bootstrap_95_percent"]
        benchmarks.append([name, f"{r['problems']} × {r['samples']}", f"{r['percent']:.2f}",
                           f"{lo:.2f}–{hi:.2f}", f"{r['card_percent']:.1f}", f"{r['delta_card_pp']:+.2f}",
                           f"{r['paper_percent']:.1f}", f"{r['delta_paper_pp']:+.2f}",
                           f"{r['truncated']}/{r['requests']} ({r['truncated_fraction']:.2%})"])
    lo, hi = result["seven_macro_question_bootstrap_95_percent"]
    benchmarks.append(["**七项宏平均**", f"{result['requests']:,} 次生成", f"**{result['seven_macro_percent']:.2f}**",
                       f"{lo:.2f}–{hi:.2f}", reference["model_card_macro"], f"{result['delta_card_pp']:+.2f}",
                       reference["paper_macro"], f"{result['delta_paper_pp']:+.2f}",
                       f"{result['truncated']}/{result['requests']} ({result['truncated_fraction']:.2%})"])

    training = []
    labels = {"G0": "G0 Standard", "G1": "G1 Full loop", "G3a": "G3a Res-Bridge", "G3b": "G3b Concat-Bridge"}
    for arm in ("G0", "G1", "G3a", "G3b"):
        arch = protocol["arms"][arm]
        measured = profile["training"][arm]
        trial = next(t for t in measured["trials"] if t["microbatch"] == measured["selected_microbatch"])
        val = smoke["step_zero"][arm]["validation"]
        path = " → ".join(f"{first}–{last}" for first, last in arch["core"])
        training.append([labels[arm], path, arch["layer_calls"], f"{arch['trainable_parameters']:,}",
                         f"{val['all']['nll']:.6f}", f"{val['Math']['nll']:.6f}", f"{val['Code']['nll']:.6f}",
                         f"{trial['world']} × {trial['microbatch']} × {trial['grad_accum']}",
                         f"{mean(trial['step_seconds']):.2f}", f"{trial['peak_training_allocated_mib']/1024:.2f}",
                         f"{measured['estimated_train_val_save_seconds']/3600:.2f}"])

    data, budget = smoke["data_integrity"], smoke["budget"]
    train = protocol["training"]
    source = protocol["provenance"]
    isolation = max(v["isolation"]["max_second_document_logit_error"] for v in smoke["step_zero"].values())
    return "\n\n".join([
        "# Qwen3-1.7B-Base 全参 SFT 开训前对账",
        f"官方权重 `{official['id']}` 的七项宏平均为 **{result['seven_macro_percent']:.2f}%**。"
        f"与模型卡相差 {result['delta_card_pp']:+.2f} pp，与论文 Table 1 相差 {result['delta_paper_pp']:+.2f} pp。",
        table(["基准", "题数 × 采样", "实测 %", "逐题 95% CI", "模型卡 %", "差 pp",
               "论文 %", "差 pp", "触及长度上限 / 请求"], benchmarks),
        f"五项数学使用官方 math_verify，两项代码报告官方 EvalPlus Plus pass@1。"
        f"采样 seed={result['seed']}、temperature={evaluation['temperature']}、top_p={evaluation['top_p']}、"
        f"top_k={evaluation['top_k']}。请求新增 {result['nominal_generation_cap']:,} token，"
        "每题有效上限扣除 prompt，思考与最终答案共享预算。截断按长度终止统计，"
        "包括 minisgl 流水线少返回一个 token 的情形。七项均分按基准等权，截断率按请求计。",
        f"置信区间在各基准内整题重采样 {result['uncertainty']['draws']:,} 次，同一题的全部回复一起抽取。"
        "该区间衡量题目组成的不确定性。模型卡与论文公开了汇总分数，无法对其原始答案做配对检验。",
        "## 数据、初始化与 H200 校准",
        f"训练语料为 `{budget['source']}`。原始 {data['total_raw']:,} 条，因超过 16K 丢弃 "
        f"{data['filtered_overlength']:,} 条（{data['filtered_overlength_fraction']:.5%}），"
        f"硬截断 {data['hard_truncated']} 条。验证集 {data['validation']:,} 条，其中数学 "
        f"{data['val_math']} 条、代码 {data['val_code']} 条。训练/验证的思考闭合率为 "
        f"{data['train_close_think']:.2%}/{data['val_close_think']:.2%}，EOS 完整率 {data['eos_suffix_fraction']:.2%}。",
        f"四组共用 {budget['packs']:,} 个顺序打包的 16K 包，分配 {budget['allocated_positions']:,} 个槽位，"
        f"其中 {budget['nonpadding_tokens']:,} 个非 padding token、{budget['supervised_tokens']:,} 个监督 token。"
        f"覆盖 {budget['unique_training_conversations']:,}/{budget['eligible_training_conversations']:,}"
        f" 条训练对话（{budget['conversation_coverage']:.2%}）。",
        table(["组别", "核心层路径（0-based）", "层调用", "可训练参数", "Val@0 NLL", "Math NLL", "Code NLL",
               "卡 × micro × 累积", "秒/步", "峰值分配 GiB/卡", "预计小时"], training),
        f"四组 16K 隔离实测中，修改第一篇末尾 token 后，第二篇 logits 的最大绝对差为 {isolation:g}。"
        f"训练耗时按各组双卡完整训练步、验证和保存实测外推。四组八卡并发约 "
        f"{profile['four_groups_concurrent_eta_seconds']/3600:.2f} 小时，评测与排队另计。",
        f"四组从 `{protocol['base']['id']}` 开始全参 SFT，逐轮独立 KV，仅末轮 assistant token CE。"
        f"BF16 计算、FP32 AdamW 主权重与梯度归约，RMSNorm eps={protocol['base']['rms_norm_eps']:g}，"
        f"FA2 varlen，每篇独立 RoPE。"
        f"训练 seed={train['seed']}，{train['steps']:,} 步，每步 {train['global_sequences_per_step']} 个包。"
        f"学习率峰值 {train['lr']['peak']:g}，线性 warmup {train['lr']['warmup_steps']} 步，"
        f"余弦衰减至 {train['lr']['min']:g}，AdamW betas={tuple(train['betas'])}，eps={train['eps']:g}，"
        f"矩阵 weight decay={train['weight_decay']['matrices']:g}，bias 与 norm 为 0，梯度裁剪 {train['max_grad_norm']:g}。"
        f"每 {train['validation']['every_steps']:,} 步验证，完整 checkpoint 位于 {train['full_checkpoints']} 步。",
        f"预检 checkout `{smoke['checkout']}`，官方 G2 checkpoint `{result['checkpoint']}`，"
        f"官方推理与评分代码 `{result['scorer_revision']}`。训练细节核对见"
        f" [论文]({source['paper']})、[模型卡]({source['checkpoint_card']}) 和 [官方仓库]({source['repository']})。"
    ]) + "\n"


def main():
    experiment = Path(__file__).resolve().parent
    out = ROOT / "artifacts" / experiment.name
    baseline = out / "eval/G2_official"
    text = render(read(experiment / "protocol.json"), read(out / "smoke/SMOKE.json"),
                  read(out / "calibration/PROFILE.json"), read(baseline / "G2_RECONCILIATION.json"))
    destination = baseline / "G2_RECONCILIATION.md"
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
