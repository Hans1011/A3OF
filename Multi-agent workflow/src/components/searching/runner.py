"""Read-only LightRAG workspace and document inventory."""
import httpx

def snapshot(library: dict) -> list[dict]:
    rows = []
    with httpx.Client(base_url=library['api_url'], trust_env=False, timeout=60,
                      headers={'LIGHTRAG-WORKSPACE': library['workspace']}) as client:
        health = client.get('/health')
        health.raise_for_status()
        config = health.json().get('configuration', {})
        if config.get('workspace') != library['workspace']:
            raise ValueError('Server workspace differs from configured library; refusing cross-library access.')
        if any(v != library['workspace'] for v in config.get('storage_workspaces', {}).values() if v):
            raise ValueError('Storage workspace isolation check failed.')
        page = 1
        while True:
            response = client.post('/documents/paginated', json={
                'page': page, 'page_size': 200, 'sort_field': 'file_path', 'sort_direction': 'asc'})
            if response.is_error:
                raise RuntimeError(f'Library status HTTP {response.status_code}')
            batch = response.json()['documents']
            rows.extend({k: d.get(k) for k in ('id', 'file_path', 'status', 'updated_at')} for d in batch)
            if len(batch) < 200:
                return sorted(rows, key=lambda d: d['id'])
            page += 1


