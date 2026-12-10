"""Save full key-free requests/responses; replay ONLY an identical recorded request."""
from pathlib import Path
from .artifacts import read,save,digest
import time,json

class JsonModel:
    def __init__(self,env,config,folder,mode='live'):
        self.env,self.config,self.folder,self.mode=env,config,Path(folder),mode

    def call(self,stage,model,system,data,limit=6000,text=False,v4=False):
        import httpx
        from .audit_log import emit
        messages=[{'role':'user','content':data}] if text else [{'role':'system','content':system},{'role':'user','content':json.dumps(data,ensure_ascii=False)}]
        body={'model':model,'messages':messages,
              'response_format':{'type':'json_object'},'max_completion_tokens':limit}
        if text:body.pop('response_format');body['temperature']=1
        if not model.startswith('gpt-5'):
            body.pop('max_completion_tokens');body.update(max_tokens=limit,temperature=0,seed=self.config['query_seed'])
        if v4:
            body={'model':model,'temperature':0.0,'messages':[
                {'role':'system','content':system},{'role':'user','content':data}]}
        host=self.config['gpt_base_url'].rstrip('/')
        fingerprint=digest({'host':host,'body':body}); folder=self.folder/(stage+'_'+fingerprint[:20]);folder.mkdir(parents=True,exist_ok=True)
        request={'host':host,'body':body,'sha256':fingerprint};save(folder/'request.json',request)
        if (folder/'response.json').exists():return self.parse(read(folder/'response.json'),text,v4)
        if self.mode=='recorded':raise ValueError('No exact request-matched response: '+str(folder))
        key=self.env.get('AGICTO_API_KEY') or self.env.get('JUDGING_API_KEY') or self.env.get('QUERY_LLM_BINDING_API_KEY') or self.env.get('OPENAI_API_KEY')
        if not key:raise ValueError('Missing model credential; configure private .env')
        with httpx.Client(timeout=httpx.Timeout(600 if model.startswith('gpt-5') else 120,connect=20),trust_env=False) as client:
            attempts=1 if v4 else 3
            for attempt in range(attempts):
                emit(self.folder.parent,stage,'model_request',{'model':model,'request_hash':fingerprint,'attempt':attempt+1},self.env)
                try:response=client.post(host+'/chat/completions',json=body,headers={'Authorization':'Bearer '+key})
                except httpx.RequestError as exc:
                    emit(self.folder.parent,stage,'model_transport_error',{'type':type(exc).__name__,'attempt':attempt+1},self.env)
                    if attempt==attempts-1:raise RuntimeError(stage+': model transport failed') from None
                    continue
                if response.status_code in (429,500,502,503,504) and attempt<attempts-1:
                    emit(self.folder.parent,stage,'model_retry',{'http_status':response.status_code,'attempt':attempt+1},self.env)
                    time.sleep(2**attempt);continue
                if response.is_error:
                    save(folder/'failure.json',{'status':response.status_code,'stage':stage})
                    raise RuntimeError(f'{stage}: model HTTP {response.status_code}')
                raw=response.json()
                if not isinstance(raw,dict) or not raw.get('choices'):
                    code=str(raw.get('error',{}).get('code','invalid_response')) if isinstance(raw,dict) else 'invalid_response'
                    save(folder/'provider_error.json',{'stage':stage,'error_code':code})
                    raise RuntimeError(stage+': provider error '+code)
                save(folder/'response.json',raw)
                emit(self.folder.parent,stage,'model_response',{'model':model,'request_hash':fingerprint,'finish_reason':raw['choices'][0].get('finish_reason')},self.env)
                return self.parse(raw,text,v4)

    @staticmethod
    def parse(raw,as_text=False,v4=False):
        if raw['choices'][0].get('finish_reason')!='stop':raise ValueError('Incomplete model response retained')
        text=raw['choices'][0]['message']['content'].strip()
        if as_text:return text
        if v4:
            from components.query.query_v4 import parse_json_response
            return parse_json_response(text)
        if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
        result=json.loads(text)
        if not isinstance(result,dict):raise ValueError('Expected JSON object')
        return result
