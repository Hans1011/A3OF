"""Explicit typed agent hand-offs and immutable, content-addressed run artifacts."""
from dataclasses import dataclass,asdict
from pathlib import Path
import json,hashlib,os,datetime

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)

@dataclass
class Artifact:
    stage:str
    folder:str
    payload:str
    sha256:str
    parents:dict

    def data(self):
        if sha(self.payload)!=self.sha256:raise ValueError(f'Artifact changed: {self.payload}')
        manifest=Path(self.folder)/'files.json'
        if manifest.exists():
            for name,expected in read(manifest).items():
                path=Path(self.folder)/name
                if not path.is_file() or sha(path)!=expected:raise ValueError(f'Intermediate file changed: {path}')
        return read(self.payload)

def commit(stage,folder,value,parents):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);inputs={}
    for name,path in parents.items():
        if not Path(path).is_file():raise FileNotFoundError(path)
        inputs[name]={'path':str(Path(path).resolve()),'sha256':sha(path)}
    prior=folder/'contract.json'
    if prior.exists() and read(prior)['inputs']!=inputs:raise ValueError(f'{stage} inputs changed; use a new run')
    save(prior,{'stage':stage,'inputs':inputs})
    path=folder/'output.json';save(path,value)
    save(folder/'files.json',{str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*'))
                             if p.is_file() and p.name not in {'files.json','artifact.json'} and '__pycache__' not in p.parts})
    artifact=Artifact(stage,str(folder),str(path),sha(path),inputs)
    save(folder/'artifact.json',asdict(artifact))
    return artifact

def verify_tree(folder):
    problems=[];count=0
    for p in Path(folder).rglob('artifact.json'):
        item=read(p);count+=1
        if sha(item['payload'])!=item['sha256']:problems.append(str(p)+': payload')
        for row in item['parents'].values():
            if not Path(row['path']).is_file() or sha(row['path'])!=row['sha256']:problems.append(str(p)+': parent '+row['path'])
        manifest=p.parent/'files.json'
        if manifest.exists():
            for name,expected in read(manifest).items():
                child=p.parent/name
                if not child.is_file() or sha(child)!=expected:problems.append(str(p)+': file '+name)
    return {'artifacts':count,'problems':problems,'passed':not problems}
