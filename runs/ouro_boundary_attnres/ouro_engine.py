"""Self-contained pure-PyTorch Ouro engine and frozen math dataset loaders."""

import json
import math
from pathlib import Path
import random
import re

import pyarrow.parquet as pq
from safetensors import safe_open
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from runs.dory_loopbehind.grading import expression, last_box
from math_verify import verify
from scripts.common import ROOT, rows


DATA_DIR = ROOT / 'datasets/ouro_boundary_attnres'

GSM8K_FEW_SHOT = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8."),
]

MATH_FEW_SHOT = [
    ("Find the domain of the expression $\\frac{\\sqrt{x-2}}{\\sqrt{5-x}}$.",
     "The expressions inside each square root must be non-negative. Therefore, $x - 2 \\ge 0$, so $x \\ge 2$, "
     "and $5 - x \\ge 0$, so $x \\le 5$. Also, the denominator cannot be equal to zero, so $5 - x > 0$, which gives $x < 5$. "
     "Therefore, the domain of the expression is $\\boxed{[2,5)}$."),
    ("If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find $\\det (\\mathbf{A} \\mathbf{B}).$",
     "We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}.$"),
    ("Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?",
     "If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2\\cdot 12\\cdot 20 = 480$ pounds of weight. "
     "If he lifts two 15-pound weights instead for $n$ times, he will lift a total of $2\\cdot 15\\cdot n = 30n$ pounds of weight. "
     "Equating this to 480 pounds, we can solve for $n$: $30n = 480 \\Rightarrow n = \\boxed{16}.$"),
    ("If the system of equations\n\\begin{align*}\n6x-4y&=a,\\\\\n6y-9x &=b.\n\\end{align*}has a solution $(x, y)$ where $x$ and $y$ are both nonzero, find $\\frac{a}{b},$ assuming $b$ is nonzero.",
     "If we multiply the first equation by $-\\frac{3}{2}$, we obtain $6y - 9x = -\\frac{3}{2}a$. "
     "Since we also know that $6y - 9x = b$, we have $-\\frac{3}{2}a = b \\Rightarrow \\frac{a}{b} = \\boxed{-\\frac{2}{3}}.$"),
]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * y.to(x.dtype)


def norm_text(s: str) -> str:
    return ' '.join(str(s).strip().split())


def extract_last_number(text: str) -> str | None:
    nums = re.findall(r'-?\d[\d,]*(?:\.\d+)?', text)
    if not nums:
        return None
    val = nums[-1].replace(',', '')
    try:
        f = float(val)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return None


def format_gsm8k_prompt(question: str) -> str:
    parts = [f"Question: {q}\nAnswer: {a}" for q, a in GSM8K_FEW_SHOT]
    parts.append(f"Question: {question.strip()}\nAnswer:")
    return "\n\n".join(parts)


def format_math_prompt(problem: str) -> str:
    parts = [f"Problem:\n{q}\n\nSolution:\n{a}" for q, a in MATH_FEW_SHOT]
    parts.append(f"Problem:\n{problem.strip()}\n\nSolution:")
    return "\n\n".join(parts)


def clean_gsm8k_answer(raw: str) -> str:
    if '####' in raw:
        body, ans = raw.rsplit('####', 1)
        body = re.sub(r'<<[^>]*>>', '', body).strip()
        return f'{body} The answer is {ans.strip()}.'
    return raw.strip()


def grade_math(gold: str, text: str) -> tuple[bool, str]:
    ans = last_box(text)
    if ans is None:
        return False, 'no_box'
    g = str(gold).strip().strip('$')
    p = ans.strip().strip('$')
    if p == g:
        return True, 'exact'
    true = expression(g)
    pred = expression(p)
    if not true or not pred:
        return False, 'unparsed'
    try:
        if verify(true, pred, strict=True, timeout_seconds=2):
            return True, 'symbolic'
    except Exception:
        return False, 'verify_error'
    return False, 'mismatch'


def load_eval_datasets() -> dict[str, list[dict]]:
    gsm_raw = pq.read_table(DATA_DIR / 'gsm8k_test.parquet').to_pylist()
    assert len(gsm_raw) == 1319, f'Expected 1319 GSM8K test rows, got {len(gsm_raw)}'
    gsm8k = [
        dict(id=str(i), prompt=format_gsm8k_prompt(r['question']),
             gold=extract_last_number(r['answer']), stop='\nQuestion:', max_new=256)
        for i, r in enumerate(gsm_raw)
    ]
    svamp_raw = json.loads((DATA_DIR / 'svamp_test.json').read_text(encoding='utf-8'))
    assert len(svamp_raw) == 1000, f'Expected 1000 SVAMP test rows, got {len(svamp_raw)}'
    svamp = []
    for r in svamp_raw:
        q = f"{r['Body'].strip()} {r['Question'].strip()}".strip()
        svamp.append(dict(id=str(r['ID']), prompt=format_gsm8k_prompt(q),
                          gold=extract_last_number(str(r['Answer'])), stop='\nQuestion:', max_new=256))
    math500_raw = rows(DATA_DIR / 'math500_test.jsonl')
    assert len(math500_raw) == 500, f'Expected 500 MATH-500 rows, got {len(math500_raw)}'
    math500 = [
        dict(id=str(r.get('unique_id', i)), prompt=format_math_prompt(r['problem']),
             gold=str(r['answer']), level=r.get('level'), subject=r.get('subject'),
             stop='\nProblem:', max_new=512)
        for i, r in enumerate(math500_raw)
    ]
    return dict(gsm8k=gsm8k, svamp=svamp, math500=math500)


def build_train_dev_splits(tok, *, train_per_source: int = 1536, dev_per_source: int = 96,
                           max_tokens: int = 640, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Build strictly disjoint GSM8K + MATH train/dev token pairs with zero test leakage."""
    gsm_all = rows(DATA_DIR / 'gsm8k_train.jsonl')
    gsm_test_qs = {norm_text(r['question']) for r in pq.read_table(DATA_DIR / 'gsm8k_test.parquet').to_pylist()}
    svamp_raw = json.loads((DATA_DIR / 'svamp_test.json').read_text(encoding='utf-8'))
    svamp_qs = {norm_text(f"{r['Body'].strip()} {r['Question'].strip()}") for r in svamp_raw}
    blocked_gsm = gsm_test_qs | svamp_qs

    math_tr_raw = pq.read_table(DATA_DIR / 'math_train.parquet').to_pylist()
    math_dev_raw = rows(DATA_DIR / 'math_dev.jsonl')
    math_500_raw = rows(DATA_DIR / 'math500_test.jsonl')
    math_dev_qs = {norm_text(r['problem']) for r in math_dev_raw}
    math_500_qs = {norm_text(r['problem']) for r in math_500_raw}
    assert not (math_dev_qs & math_500_qs), 'MATH dev overlaps MATH-500 test'

    def encode_pair(source: str, idx: str, prompt_txt: str, sol_txt: str, sep: str):
        p_ids = tok.encode(prompt_txt, add_special_tokens=False)
        s_ids = tok.encode(sep + sol_txt.strip(), add_special_tokens=False) + [tok.eos_token_id]
        if len(p_ids) + len(s_ids) > max_tokens or len(s_ids) < 4:
            return None
        return dict(id=f'{source}_{idx}', source=source, prompt_ids=p_ids, sol_ids=s_ids)

    gsm_train_pool, gsm_dev_pool = [], []
    for i, r in enumerate(gsm_all):
        if norm_text(r['question']) in blocked_gsm:
            continue
        item = encode_pair('gsm8k', str(i), f"Question: {r['question'].strip()}\nAnswer:",
                           clean_gsm8k_answer(r['answer']), sep=' ')
        if item is None:
            continue
        (gsm_train_pool if i < 6400 else gsm_dev_pool).append(item)

    math_train_pool, math_dev_pool = [], []
    for i, r in enumerate(math_tr_raw):
        q = norm_text(r['problem'])
        if q in math_dev_qs or q in math_500_qs:
            continue
        item = encode_pair('math', f'tr_{i}', f"Problem:\n{r['problem'].strip()}\n\nSolution:",
                           r['solution'], sep='\n')
        if item is not None:
            math_train_pool.append(item)
    for i, r in enumerate(math_dev_raw):
        if norm_text(r['problem']) in math_500_qs:
            continue
        item = encode_pair('math', f'dev_{i}', f"Problem:\n{r['problem'].strip()}\n\nSolution:",
                           r['solution'], sep='\n')
        if item is not None:
            math_dev_pool.append(item)

    rng = random.Random(seed)
    rng.shuffle(gsm_train_pool)
    rng.shuffle(gsm_dev_pool)
    rng.shuffle(math_train_pool)
    rng.shuffle(math_dev_pool)

    assert len(gsm_train_pool) >= train_per_source, len(gsm_train_pool)
    assert len(math_train_pool) >= train_per_source, len(math_train_pool)
    assert len(gsm_dev_pool) >= dev_per_source, len(gsm_dev_pool)
    assert len(math_dev_pool) >= dev_per_source, len(math_dev_pool)

    train_items = gsm_train_pool[:train_per_source] + math_train_pool[:train_per_source]
    dev_items = gsm_dev_pool[:dev_per_source] + math_dev_pool[:dev_per_source]
    rng.shuffle(train_items)
    assert not ({r['id'] for r in train_items} & {r['id'] for r in dev_items})
    return train_items, dev_items


class OuroBatchEngine:
    """Pure-PyTorch batched Ouro engine supporting single or sharded safetensors and GQA."""

    def __init__(self, model_dir: Path, device: torch.device, dtype=torch.bfloat16):
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype = dtype
        self.tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
        cfg = json.loads((self.model_dir / 'config.json').read_text(encoding='utf-8'))
        self.num_layers = int(cfg['num_hidden_layers'])
        self.num_heads = int(cfg['num_attention_heads'])
        self.num_kv_heads = int(cfg['num_key_value_heads'])
        self.head_dim = int(cfg.get('head_dim', cfg['hidden_size'] // self.num_heads))
        self.hidden_size = int(cfg['hidden_size'])
        self.rms_eps = float(cfg['rms_norm_eps'])
        self.rope_theta = float(cfg.get('rope_theta', 1000000.0))
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        eos = cfg.get('eos_token_id', self.tok.eos_token_id)
        self.eos_id = int(eos[0] if isinstance(eos, list) else eos)
        self.use_gqa = self.num_kv_heads != self.num_heads

        shard_files = sorted(self.model_dir.glob('*.safetensors'))
        assert shard_files, f'No safetensors found in {self.model_dir}'
        weights = {}
        for sf in shard_files:
            with safe_open(str(sf), framework='pt', device='cpu') as f:
                for k in f.keys():
                    if k.startswith('model.early_exit_gate.'):
                        continue
                    weights[k] = f.get_tensor(k).to(device=device, dtype=dtype)

        self.embed_w = weights['model.embed_tokens.weight']
        self.norm_w = weights['model.norm.weight']
        self.lm_head_w = weights.get('lm_head.weight', self.embed_w)
        self.layers = []
        for li in range(self.num_layers):
            p = f'model.layers.{li}'
            self.layers.append(dict(
                in_ln=weights[f'{p}.input_layernorm.weight'],
                in_ln2=weights[f'{p}.input_layernorm_2.weight'],
                post_ln=weights[f'{p}.post_attention_layernorm.weight'],
                post_ln2=weights[f'{p}.post_attention_layernorm_2.weight'],
                q=weights[f'{p}.self_attn.q_proj.weight'],
                k=weights[f'{p}.self_attn.k_proj.weight'],
                v=weights[f'{p}.self_attn.v_proj.weight'],
                o=weights[f'{p}.self_attn.o_proj.weight'],
                gate=weights[f'{p}.mlp.gate_proj.weight'],
                up=weights[f'{p}.mlp.up_proj.weight'],
                down=weights[f'{p}.mlp.down_proj.weight'],
            ))

        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        pos_all = torch.arange(8192, device=device, dtype=torch.float32)
        freqs = torch.outer(pos_all, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_tbl = emb.cos().to(dtype)
        self.sin_tbl = emb.sin().to(dtype)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        d2 = x.shape[-1] // 2
        return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor):
        cos = self.cos_tbl[pos].unsqueeze(1)
        sin = self.sin_tbl[pos].unsqueeze(1)
        return (q * cos) + (self._rotate_half(q) * sin), (k * cos) + (self._rotate_half(k) * sin)

    def _prepare_left_padded(self, prompts: list[str]):
        tok_lists = [self.tok.encode(p, add_special_tokens=False) for p in prompts]
        max_p = max(len(x) for x in tok_lists)
        b = len(prompts)
        pad_lens = [max_p - len(x) for x in tok_lists]
        inp = torch.full((b, max_p), self.eos_id, dtype=torch.long, device=self.device)
        pos = torch.zeros((b, max_p), dtype=torch.long, device=self.device)
        for bi, ids in enumerate(tok_lists):
            pl = pad_lens[bi]
            inp[bi, pl:] = torch.tensor(ids, dtype=torch.long, device=self.device)
            pos[bi, pl:] = torch.arange(len(ids), dtype=torch.long, device=self.device)
        pad_t = torch.tensor(pad_lens, dtype=torch.long, device=self.device)
        p_lens_t = torch.tensor([len(x) for x in tok_lists], dtype=torch.long, device=self.device)
        return inp, pos, pad_t, p_lens_t, max_p
