"""V4 candidate identification, mapping and trend-specific literature questions."""
from __future__ import annotations
import json,re
from typing import Any,Dict,List

FACTORS = ['surfactant_in_water', 'ratio_of_surfactant_in_water', 'oil_type', 'surfactant_in_oil', 'ratio_of_surfactant_in_oil', 'ion_concentration_in_water']
PARAMETER_QUESTION = '\nConsider a particle cluster being driven from one liquid phase into another\nacross a water-oil interface.\n\nFocus specifically on the crossing event at the interface: why the cluster\ncan cross, become trapped, or remain partially retained at the interface.\nDo not focus on how the cluster travels through either bulk liquid.\n\nWhat physical quantities most directly govern the interfacial resistance to\ncrossing and the energetic favorability of crossing? Identify up to five\ndistinct quantities, each expressed as a short, specific noun phrase. If five\ndistinct quantities are justified, return five. Prioritize quantities that\ndescribe the interaction between the particle cluster and the interface.\nAvoid generic material-property lists, vague umbrella terms, and synonymous\nentries. Do not treat related quantities as necessarily independent. Return\nnames only, without explanations.\n'.strip()

def parse_json_response(raw: str) -> Any:
    text = (raw or '').strip()
    text = re.sub('^```(?:json)?\\s*', '', text, flags=re.IGNORECASE)
    text = re.sub('\\s*```$', '', text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        starts = [p for p in (text.find('{'), text.find('[')) if p >= 0]
        if not starts:
            raise ValueError(f'AGICTO did not return JSON:\n{raw}')
        start = min(starts)
        for end in range(len(text), start, -1):
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                continue
        raise ValueError(f'Could not parse AGICTO JSON:\n{raw}')

def clean_parameter_names(value: Any) -> List[str]:
    """Normalize the several JSON envelopes returned by different providers.

    The prompt requests a JSON object, but some AGICTO models wrap the list
    under keys such as ``physical_parameters`` or ``quantities``.  This helper
    accepts those equivalent envelopes without changing the model request.
    """
    if isinstance(value, dict):
        preferred_keys = ('parameters', 'candidate_parameters', 'candidate_physical_parameters', 'physical_parameters', 'quantities', 'items', 'results', 'data')
        extracted = None
        for key in preferred_keys:
            candidate = value.get(key)
            if isinstance(candidate, list):
                extracted = candidate
                break
        if extracted is None:
            list_values = [item for item in value.values() if isinstance(item, list)]
            if len(list_values) == 1:
                extracted = list_values[0]
        value = extracted
    if not isinstance(value, list):
        keys = list(value.keys()) if isinstance(value, dict) else []
        raise ValueError(f'The parameter response did not contain a recognized JSON list (object keys: {keys}).')
    names: List[str] = []
    for item in value:
        if isinstance(item, str):
            name = item
        elif isinstance(item, dict):
            name = item.get('name') or item.get('parameter') or item.get('quantity') or item.get('physical_quantity') or item.get('label') or ''
        else:
            name = ''
        name = str(name).strip()
        name = re.sub('^[-•\\d.)\\s]+', '', name).strip()
        if name and name.lower() not in {x.lower() for x in names}:
            names.append(name)
    if not 1 <= len(names) <= 5:
        raise ValueError(f'AGICTO returned {len(names)} usable parameters; expected between one and five.')
    return names[:5]

def extract_factor_blocks(associations: str) -> Dict[str, str]:
    paragraphs = [p.strip() for p in re.split('\\n\\s*\\n', associations) if p.strip()]
    blocks: Dict[str, str] = {}
    for factor in FACTORS:
        found = [p for p in paragraphs if re.search(f'(?<![A-Za-z0-9_]){re.escape(factor)}(?![A-Za-z0-9_])', p)]
        blocks[factor] = '\n\n'.join(found) if found else 'No explicit association paragraph found.'
    return blocks

def build_first_literature_query(parameters: List[str]) -> str:
    listed = ', '.join(parameters)
    return f'I am researching the phenomenon of particles crossing a liquid-liquid interface (specifically, a water-oil interface). I aim to investigate the relationship between particle crossing performance and the variables mentioned above ({listed}); please help me identify the most relevant literature.'

def build_mapping_prompt(parameters: List[str]) -> str:
    return f'\nThe following candidate physical quantities were identified as quantities\nrelated to the interfacial crossing event of particle clusters:\n\n{json.dumps(parameters, ensure_ascii=False)}\n\nThe six experimental input variables in the current study are:\n{json.dumps(FACTORS, ensure_ascii=False)}\n\nQuestion:\nFor each of the six input variables, select the single candidate quantity it\nis most likely to affect when influencing particle-cluster crossing performance.\nChoose from the candidate list above. Return a concise\nmapping only. Do not explain the physical relationship, do not claim evidence,\nand do not present the selection as an established causal mechanism. This is\na provisional best-candidate selection for literature searching, not proof.\nReturn one primary candidate for every input variable; do not return\n"undetermined", null, or an empty primary candidate. Different variables may\nshare a candidate, but are not required to do so. If an alternative is plausible,\ninclude at most one alternative. Do not assume a direction or response shape.\n\nReturn ONLY this JSON:\n{{\n  "factor_parameter_mapping": [\n    {{\n      "factor": "exact input-variable name",\n      "primary_parameter": "exact candidate parameter phrase",\n      "alternative_parameter": "exact candidate parameter phrase or null"\n    }}\n  ]\n}}\n'.strip()

def validate_mapping(value: Any, parameters: List[str]) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError('The factor-parameter response must be a JSON object.')
    rows = value.get('factor_parameter_mapping')
    if not isinstance(rows, list):
        raise ValueError('Missing factor_parameter_mapping list.')
    if len(rows) != len(FACTORS) or not all((isinstance(row, dict) for row in rows)):
        raise ValueError('Mapping must contain exactly six objects, one per input variable.')
    by_factor = {row.get('factor'): row for row in rows if isinstance(row, dict)}
    missing = [f for f in FACTORS if f not in by_factor]
    if missing:
        raise ValueError(f'Mapping omitted factors: {missing}')
    allowed = {p.lower() for p in parameters}
    for factor in FACTORS:
        row = by_factor[factor]
        primary = str(row.get('primary_parameter', '')).strip()
        if not primary:
            raise ValueError(f'Missing primary parameter for {factor}')
        if primary.lower() not in allowed:
            raise ValueError(f'Primary parameter for {factor} must be selected from the candidate list: {primary}')
    return {'factor_parameter_mapping': [by_factor[f] for f in FACTORS]}

def build_six_question_prompt(parameters: List[str], mapping: Dict[str, Any], factor_blocks: Dict[str, str]) -> str:
    return f'\nWe are studying particles crossing a water-oil interface.\n\nCandidate physical parameters:\n{json.dumps(parameters, ensure_ascii=False)}\n\nThe following mapping is a question-planning output, not experimental proof:\n{json.dumps(mapping, ensure_ascii=False, indent=2)}\n\nThe observed association for each input variable is copied below:\n{json.dumps(factor_blocks, ensure_ascii=False, indent=2)}\n\nGenerate exactly six independent literature-search questions, one for each\ninput variable. Each question must:\n1. name the exact input variable;\n2. preserve its observed trend or category pattern from the supplied association;\n3. name the primary candidate physical parameter assigned above;\n4. ask how the input variable could affect that candidate quantity at the\n   interface, and whether that could help explain the observed trend during\n   particle crossing.\n\nDo not answer the questions. Do not explain the mechanism. Do not add evidence\nthat is absent from the associations. Use a neutral form such as:\n"How might [input variable] affect [candidate parameter] at a water-oil\ninterface, and could this help explain the observed [trend] in particle\ncrossing performance?"\n\nReturn ONLY this JSON:\n{{\n  "questions": [\n    {{\n      "factor": "exact input-variable name",\n      "observed_trend": "short trend copied from the association",\n      "candidate_parameter": "exact parameter phrase",\n      "question": "one literature-search question"\n    }}\n  ]\n}}\n'.strip()

def validate_six_questions(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get('questions'), list):
        raise ValueError('The six-question response must contain a questions list.')
    rows = value['questions']
    by_factor = {row.get('factor'): row for row in rows if isinstance(row, dict)}
    missing = [f for f in FACTORS if f not in by_factor]
    if missing:
        raise ValueError(f'Six-question output omitted factors: {missing}')
    for factor in FACTORS:
        if not str(by_factor[factor].get('question', '')).strip():
            raise ValueError(f'Empty literature question for {factor}')
    return {'questions': [by_factor[f] for f in FACTORS]}
