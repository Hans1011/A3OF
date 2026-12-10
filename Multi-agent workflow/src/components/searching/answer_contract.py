"""Fixed model output contract. Unknown fields and labels are errors, never aliases."""

KINDS = ('observation', 'literature', 'inference', 'conditional')
ANSWER_SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'required': ['title', 'paragraphs', 'unresolved'],
    'properties': {
        'title': {'type': 'string', 'minLength': 1},
        'paragraphs': {'type': 'array', 'minItems': 1, 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['kind', 'text', 'evidence_ids'],
            'properties': {
                'kind': {'type': 'string', 'enum': list(KINDS)},
                'text': {'type': 'string', 'minLength': 1},
                'evidence_ids': {'type': 'array', 'uniqueItems': True,
                                 'items': {'type': 'string', 'minLength': 1}},
            },
        }},
        'unresolved': {'type': 'array', 'items': {'type': 'string', 'minLength': 1}},
    },
}


def validate_schema(value, schema=ANSWER_SCHEMA, path='$'):
    """Validate precisely the schema features used above without coercion or mutation."""
    kind = schema['type']
    expected = {'object': dict, 'array': list, 'string': str}[kind]
    if not isinstance(value, expected):
        raise ValueError(f'{path}: expected {kind}.')
    if kind == 'object':
        missing = set(schema['required']) - set(value)
        extra = set(value) - set(schema['properties'])
        if missing:
            raise ValueError(f'{path}: missing required fields {sorted(missing)}.')
        if extra:
            raise ValueError(f'{path}: additional fields are forbidden: {sorted(extra)}.')
        for key, spec in schema['properties'].items():
            validate_schema(value[key], spec, path + '.' + key)
    elif kind == 'array':
        if len(value) < schema.get('minItems', 0):
            raise ValueError(f'{path}: array must not be empty.')
        for index, item in enumerate(value):
            validate_schema(item, schema['items'], f'{path}[{index}]')
        if schema.get('uniqueItems') and len(value) != len(set(value)):
            raise ValueError(f'{path}: duplicate values are forbidden.')
    else:
        if len(value.strip()) < schema.get('minLength', 0):
            raise ValueError(f'{path}: string must not be empty.')
        if 'enum' in schema and value not in schema['enum']:
            raise ValueError(f'{path}: {value!r} is not permitted; choose exactly one of {schema["enum"]}.')
