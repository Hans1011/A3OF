"""Chroma evidence retrieval over the four extraction-summary documents."""
from pathlib import Path
import os,json,argparse,hashlib

def retrieve(science,question,host):
    import httpx
    from langchain_core.embeddings import Embeddings
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import Chroma
    science=Path(science)
    class OpenAIEmbeddings(Embeddings):
        def embed_documents(self,texts):
            # Match OpenAIEmbeddings() historical default model. Persist numeric
            # vectors and exact inputs so retrieval can also be inspected offline.
            body={'model':'text-embedding-ada-002','input':texts}
            token=os.environ['EXTRACTION_EMBEDDING_API_KEY']
            with httpx.Client(timeout=180,trust_env=False) as client:
                r=client.post(host.rstrip('/')+'/embeddings',json=body,headers={'Authorization':'Bearer '+token})
            if r.is_error:raise RuntimeError('Extraction embedding HTTP '+str(r.status_code))
            raw=r.json()
            if not raw.get('data'):raise RuntimeError('Extraction embedding returned no vectors')
            vectors=[x['embedding'] for x in sorted(raw['data'],key=lambda x:x['index'])]
            if len(vectors)!=len(texts):raise ValueError('Embedding vector count differs from inputs')
            fp=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest()
            dest=science/'embedding_calls';dest.mkdir(exist_ok=True)
            (dest/(fp+'.json')).write_text(json.dumps({'request':body,'response':raw},ensure_ascii=False),encoding='utf-8')
            return vectors
        def embed_query(self,text):return self.embed_documents([text])[0]
    names=['data_summary.txt','multimodal_shap_summary.txt','multimodal_shap_explanation.txt','category_mappings.txt']
    docs=[Document(page_content=(science/n).read_text(encoding='utf-8')) for n in names]
    splitter=RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=500,chunk_overlap=50)
    chunks=splitter.split_documents(docs)
    db=Chroma.from_documents(documents=chunks,collection_name='reward-rag-chroma-1',embedding=OpenAIEmbeddings(),persist_directory=str(science/'chroma'))
    selected=db.as_retriever().invoke(question)
    value={'method':'Chroma similarity, default k=4','embedding_model':'text-embedding-ada-002','chunk_size':500,'chunk_overlap':50,
           'documents':[d.page_content for d in chunks],'retrieved_documents':[d.page_content for d in selected],
           'context':str(selected)}
    (science/'retrieval_context.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--science',required=True);p.add_argument('--question',required=True);p.add_argument('--host',required=True);a=p.parse_args()
    retrieve(a.science,Path(a.question).read_text(encoding='utf-8'),a.host)
    print('Chroma extraction retrieval completed')
