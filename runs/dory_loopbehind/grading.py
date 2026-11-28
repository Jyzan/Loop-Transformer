"""Conservative final-answer grading for trajectory selection."""
from functools import lru_cache
import sympy as sp
from math_verify import parse, verify
from math_verify.parser import LatexExtractionConfig


def last_box(text):
    start = text.rfind('\\boxed{')
    if start < 0:
        return None
    start += 7
    depth = 1
    for i in range(start,len(text)):
        depth += (text[i] == '{') - (text[i] == '}')
        if depth == 0:
            return text[start:i].strip()
    return None


@lru_cache(maxsize=20000)
def expression(text):
    values = parse('\\boxed{'+text+'}', extraction_config=[LatexExtractionConfig()],
        fallback_mode='no_fallback', parsing_timeout=2)
    return [v for v in values if isinstance(v,sp.Basic)]


def closed_scalar(value):
    if isinstance(value,sp.Equality) and isinstance(value.lhs,sp.Symbol):
        value = value.rhs
    if isinstance(value,sp.Expr) and not value.free_symbols and value.is_finite is True:
        return value.xreplace({v:sp.Rational(str(v)) for v in value.atoms(sp.Float)})
    return None


def grade(gold, response, require_think=True):
    if require_think and '</think>' not in response:
        return dict(correct=False, determinate=False, reason='missing_think_end')
    final = response.rsplit('</think>',1)[-1]
    candidate = last_box(final)
    if candidate is None:
        return dict(correct=False, determinate=False, reason='missing_final_box')
    try:
        gs, ps = expression(gold), expression(candidate)
        if not gs or not ps:
            return dict(correct=False, determinate=False, reason='unparsed', candidate=candidate)
        correct = bool(verify(gs,ps,strict=True,timeout_seconds=2,raise_on_error=True))
        if correct:
            return dict(correct=True, determinate=True, reason='strict_symbolic_equal', candidate=candidate)
        g, p = closed_scalar(gs[0]), closed_scalar(ps[0])
        if g is not None and p is not None:
            # The package timeout also covers the independent scalar comparison.
            from math_verify.utils import timeout
            @timeout(timeout_seconds=2)
            def unequal():
                return sp.simplify(g-p).is_zero is False
            if unequal():
                return dict(correct=False, determinate=True, reason='exact_scalar_unequal', candidate=candidate)
        return dict(correct=False, determinate=False, reason='symbolic_mismatch_unconfirmed', candidate=candidate)
    except Exception as exc:
        return dict(correct=False, determinate=False, reason=type(exc).__name__, candidate=candidate)


def accepted(teacher, students):
    return (len(students) == 3 and teacher['finish_reason'] == 'stop'
        and teacher['grade']['correct'] and teacher['grade']['determinate']
        and all(s['finish_reason'] == 'stop' and s['grade']['determinate']
                and not s['grade']['correct'] for s in students))


def fixtures():
    cases = [('1/2',r'</think>\boxed{0.5}',True,True),
             ('37',r'</think>\boxed{38}',False,True),
             ('3',r'\boxed{3}',False,False),
             ('3',r'</think>not sure',False,False),
             (r'\sqrt{2}',r'</think>\boxed{\frac{2}{\sqrt{2}}}',True,True)]
    results = []
    for gold,response,correct,determinate in cases:
        r = grade(gold,response)
        assert (r['correct'],r['determinate']) == (correct,determinate), r
        results.append(r)
    return results
