"""Check generated English prose independently of verbatim source storage."""
import re

CJK = re.compile(r'[\u3400-\u9fff]')


def require_english(text, field):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'{field} must be nonempty English text.')
    if CJK.search(text):
        raise ValueError(f'{field} must be English; keep literal source text in evidence records.')


def validate_gaps(raw):
    gaps = raw.get('evidence_gaps')
    if not isinstance(gaps, list) or len(gaps) > 12:
        raise ValueError('Return evidence_gaps as a list of at most 12 gap/experiment pairs.')
    for item in gaps:
        if not isinstance(item, dict):
            raise ValueError('Each evidence gap must be an object.')
        require_english(item.get('gap'), 'Evidence gap')
        require_english(item.get('suggested_experiment'), 'Suggested experiment')
    return gaps
