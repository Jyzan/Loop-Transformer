"""Dory's released tokenizer and chat formatting."""

from transformers import PreTrainedTokenizerFast

from scripts.common import ROOT, read


MODEL_DIR = ROOT / 'models/Dory1.0-4B-BF16'


def load_dory_tokenizer(model_dir):
    cfg = read(model_dir / 'tokenizer_config.json')
    return PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / 'tokenizer.json'),
        bos_token=cfg.get('bos_token', '<s>'),
        eos_token=cfg.get('eos_token', '</s>'),
        pad_token=cfg.get('pad_token', '<pad>'),
        unk_token=cfg.get('unk_token', '<unk>'),
        chat_template=(model_dir / 'chat_template.jinja').read_text(encoding='utf-8'),
    )


def format_chat(tok, user_text):
    rendered = tok.apply_chat_template([dict(role='user', content=user_text)], tokenize=False, add_generation_prompt=True)
    return tok.encode(rendered, add_special_tokens=False)
