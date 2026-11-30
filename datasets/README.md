# 数据来源

Dory 用清华同版本的公开文件。BBEH 只评 `mini=1` 的 460 题，IMO-AnswerBench 评 400 题，Omni-MATH 评有答案且难度至少为 7 的 907 题。

| 目录 | 来源与许可 |
|---|---|
| `bbeh/` | [BBEH/bbeh 固定版本](https://huggingface.co/datasets/BBEH/bbeh/tree/08e07a803851822c04399782ece3c4a07ce419f9)，Apache-2.0。判分脚本来自 [Google DeepMind BBEH](https://github.com/google-deepmind/bbeh#license-and-disclaimer)。 |
| `imo_answerbench/` | [OpenEvals/IMO-AnswerBench 固定版本](https://huggingface.co/datasets/OpenEvals/IMO-AnswerBench/tree/c5ca5519eff2921c18f365385f858715f92d0ff0)，CC BY 4.0。 |
| `omni_math/` | [KbsdJames/Omni-MATH 固定版本](https://huggingface.co/datasets/KbsdJames/Omni-MATH/tree/40ba231d8f16e29ecd40e6407e2c8640145a8f62)，Apache-2.0。 |
| `ouro_boundary_attnres/` | 清华同版本冻结数学划分：GSM8K（train/test，MIT）、SVAMP（test，MIT）、Hendrycks MATH（train/dev，MIT）与 MATH-500（test，MIT）。 |
| `qa_tflt_shrink/` | 清华同版本 512 题冻结多跳 QA 面板：HotpotQA-512（CC BY-SA 4.0）、2WikiMultiHopQA-512（Apache-2.0）、MuSiQue-Ans 3-hop `local_test_3hop` 512 题（CC BY 4.0）。 |
| `science_mc_tflt_shrink/` | 基于清华同版本 `lm-eval 0.4.11` 导出的 tokenizer 无关原始 `(context, continuation)` 科学选择题面板：GPQA-Main 448 题（0-shot）、OpenBookQA 500 题（0-shot）、SciQ 1000 题（0-shot）、ARC-Challenge 1172 题（25-shot）。 |

Warmup 压缩包保留了清华完整面板的原始问题 ID、数据来源、划分和审计记录。运行 `prepare` 解包。短版从完整面板按固定 seed 和家族抽取。合成机制面板由原实验生成器产生。

- MuSiQue-Ans 按单跳组件隔离训练、开发与评测。使用 [MuSiQue 官方项目](https://github.com/StonyBrookNLP/musique) 的公开标注版本，CC BY 4.0。
- HotpotQA 使用 hard bridge distractor。训练面板中有段落重排。原始数据与相关改动保留 CC BY-SA 4.0 许可。 [HotpotQA 官方项目](https://hotpotqa.github.io/)
- 2WikiMultiHopQA 使用 compositional 和 inference 训练数据，换边样本为项目新增的证据改写。原始数据采用 Apache-2.0。 [2Wiki 官方项目与许可](https://github.com/Alab-NII/2wikimultihop/blob/main/LICENSE)

原始大文件和模型在服务器本地获取。 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
