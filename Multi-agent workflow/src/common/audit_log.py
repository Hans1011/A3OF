"""Append-only stage events and sanitized exception records, never credentials."""
from pathlib import Path
import json,datetime,traceback,re,uuid,os

def sanitize(text,env=None):
    text=str(text)
    for key,value in (env or {}).items():
        if any(token in key.upper() for token in ['KEY','TOKEN','PASSWORD','SECRET']) and isinstance(value,str) and len(value)>5:
            text=text.replace(value,'[REDACTED]')
    return re.sub(r'\bsk-[A-Za-z0-9_.-]{5,}','[REDACTED_KEY]',text)

def emit(out,stage,event,details=None,env=None):
    row={'id':uuid.uuid4().hex,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'stage':stage,'event':event,'details':details or {}}
    text=sanitize(json.dumps(row,ensure_ascii=False,default=str),env)
    path=Path(out)/'events.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(text+'\n');f.flush();os.fsync(f.fileno())
    return json.loads(text)

def exception(out,stage,exc,env=None,inputs=None):
    from .artifacts import save
    details={'exception_type':type(exc).__name__,'message':sanitize(exc,env),'inputs':inputs or {},
             'traceback':sanitize(''.join(traceback.format_exception(exc)),env),'recovered':False}
    row=emit(out,stage,'exception',details,env)
    save(Path(out)/'exceptions'/(row['id']+'.json'),row)
    return row
