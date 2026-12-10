"""One public config plus explicit technical defaults; resolved settings are snapshotted per run."""
from pathlib import Path
from copy import deepcopy
import json,os,sys

DEFAULTS = {'expected_rows': 192,
 'models': {'extraction': 'gpt-5',
            'query': 'gpt-4o-mini',
            'writing': 'qwen3.7-plus',
            'judging': 'gpt-5',
            'relevance': 'gpt-4o-mini'},
 'gpt_base_url': 'https://api.agicto.cn/v1',
 'qwen_base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
 'query_seed': 1,
 'mining_mode': 'consensus',
 'consensus_page_size': 100,
 'variables': ['surfactant_in_water',
               'oil_type',
               'surfactant_in_oil',
               'ratio_of_surfactant_in_water',
               'ratio_of_surfactant_in_oil',
               'ion_concentration_in_water'],
 'inputs': {'data': 'inputs/experiments/observations_192.csv',
            'oil': 'inputs/materials/oil_properties.csv',
            'images': None,
            'study': 'inputs/study.json',
            'card': 'inputs/materials/materials.json',
            'corpus': 'inputs/literature/corpus_manifest.json',
            'analysis_settings': '../SHAP analysis pipeline/config/model_selection.json',
            'refit_settings': '../SHAP analysis pipeline/config/association_refit.json'},
 'shap_method': 'full_data_refit_for_association_after_grouped_model_selection',
 'writing_concurrency': 2,
 'judging_concurrency': 2,
 'query_method': 'v4_candidate_mapping_six_questions',
 'query_max_retries': 3,
 'literature': {'download_new': True,
                'download_workers': 4,
                'download_timeout_seconds': 180,
                'acquisition_limit': None,
                'index_port': 9631,
                'indexing_model': 'qwen3.8-flash',
                'index_timeout_seconds': 1200,
                'download_python': None,
                'lightrag_server': 'lightrag-server',
                'lightrag_root': None},
 'shap_pipeline_root': '../SHAP analysis pipeline',
 'scientific_python': None,
 'private_env_files': [],
 'local_credential_root': None,
 'dependency_dir': None,
 'retrieval': {'retrieval': {'mode': 'mix',
                             'enable_rerank': True,
                             'max_entity_tokens': 12000,
                             'max_relation_tokens': 16000,
                             'max_total_tokens': 128000,
                             'chunk_top_k': 80},
               'max_writer_input_tokens': 30000,
               'max_output_tokens': 7000},
 'writing': {'version': 'v4_model_controlled_research',
             'enable_thinking': True,
             'thinking_budget': 4096,
             'max_writer_input_tokens': 96000,
             'max_steps': 14,
             'max_searches': 3,
             'max_pages': 4,
             'max_stalled_steps': 5,
             'candidate_page_size': 12,
             'max_evidence_tokens': 22000,
             'search_backend': 'serpapi_ai_mode',
             'google_topk': 10,
             'serpapi_timeout_seconds': 120,
             'serpapi_max_attempts': 2,
             'serpapi_hl': 'en',
             'serpapi_gl': 'us',
             'fact_batch_input_tokens': 18000,
             'autonomous_web_supplement': True,
             'automatic_revision': True,
             'completion_review_enabled': True,
             'completion_followup_budget': {'searches': 2, 'pages': 2, 'steps': 8}},
 'judging': {'model': 'gpt-5',
             'base_url': 'https://api.agicto.cn/v1',
             'temperature': 1,
             'max_tokens': 6000,
             'timeout_seconds': 240,
             'transport_attempts': 3,
             'schema_repairs': 2,
             'evidence_top_k': 24,
             'evidence_max_characters': 110000,
             'suitability_batch_size': 2,
             'max_input_characters': 150000,
             'relevance_pass_threshold': 80,
             'threshold_status': 'provisional_not_human_calibrated',
             'accuracy_policy': 'source_relations_and_bounded_inferences',
             'report_policy': 'full_context_fixed_components_literal_spans_v4',
             'relevance_model': 'gpt-4o-mini',
             'reasoning_effort': 'low',
             'claim_batch_size': 3}}

def merge(base,updates):
    result=deepcopy(base)
    for k,v in updates.items():
        result[k]=merge(result[k],v) if isinstance(v,dict) and isinstance(result.get(k),dict) else deepcopy(v)
    return result

def machine_settings():
    path=Path.home()/'.config/a3of/runtime.json'
    if not path.is_file():return {}
    raw=json.loads(path.read_text(encoding='utf-8-sig'))
    # Machine settings may locate programs/credentials, never alter scientific/model rules.
    allowed={'scientific_python','private_env_files','local_credential_root','dependency_dir'}
    value={k:v for k,v in raw.items() if k in allowed}
    value['literature']={k:v for k,v in raw.get('literature',{}).items() if k in {'download_python','lightrag_server','lightrag_root'}}
    return value

def load_config(path=None,use_local=True):
    project=Path(__file__).resolve().parents[2]
    path=Path(path) if path else project/'config.json'
    cfg=merge(DEFAULTS,machine_settings() if use_local else {})
    cfg=merge(cfg,json.loads(path.read_text(encoding='utf-8-sig')))
    cfg['scientific_python']=os.environ.get('A3OF_SCIENTIFIC_PYTHON') or cfg.get('scientific_python') or sys.executable
    cfg['literature']['download_python']=cfg['literature'].get('download_python') or sys.executable
    cfg['literature']['lightrag_root']=cfg['literature'].get('lightrag_root') or str(project.parent/'literature_workspace')
    cfg['judging']['model']=cfg['models']['judging']
    cfg['judging']['relevance_model']=cfg['models']['relevance']
    return cfg
