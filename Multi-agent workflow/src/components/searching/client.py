"""Searching HTTP/model transport and complete-passage selection."""
from __future__ import annotations
import hashlib, json, os, time
from pathlib import Path
from typing import Any
import httpx
import tiktoken
ENCODER = tiktoken.get_encoding("cl100k_base")

def serialized(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def digest(value: Any) -> str:
    return hashlib.sha256(serialized(value).encode("utf-8")).hexdigest()


def save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def token_count(text: str) -> int:
    return len(ENCODER.encode(text, disallowed_special=()))


def evidence_from_result(result: dict) -> list[dict]:
    if result.get("status") != "success":
        raise ValueError("Retrieval did not return success; no empty paper will be fabricated.")
    data = result.get("data", {})
    paths = {str(r["reference_id"]): r["file_path"] for r in data.get("references", [])}
    evidence = {}
    for chunk in data.get("chunks", []):
        path = paths.get(str(chunk.get("reference_id")))
        content = chunk.get("content")
        if not path or path == "unknown_source" or not isinstance(content, str) or not content.strip():
            continue
        identity = "E" + digest([path, content])[:16]
        evidence[identity] = {"id": identity, "file_path": path, "content": content}
    return list(evidence.values())


def select_evidence(groups: list[list[dict]], base: dict, budget: int) -> tuple[list[dict], list[str]]:
    # Round-robin preserves both retrieval questions; never silently cut a passage.
    selected, omitted, seen = [], [], set()
    used = token_count(serialized(base)) + 2000
    for i in range(max((len(g) for g in groups), default=0)):
        for group in groups:
            if i >= len(group):
                continue
            row = group[i]
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            cost = token_count(serialized(row)) + 8
            if used + cost <= budget:
                selected.append(row)
                used += cost
            else:
                omitted.append(row["id"])
    return selected, omitted


class Workflow:
    def __init__(self, folder: Path, env: dict, settings: dict, library: dict):
        self.folder, self.settings, self.library = folder, settings, library
        self.model = env.get("QUERY_LLM_MODEL") or env.get("LLM_MODEL")
        self.host = (env.get("QUERY_LLM_BINDING_HOST") or env["LLM_BINDING_HOST"]).rstrip("/")
        self.key = env.get("QUERY_LLM_BINDING_API_KEY") or env["LLM_BINDING_API_KEY"]
        self.client = httpx.Client(trust_env=False, timeout=600)
        self.retries = 0


    def close(self) -> None:
        self.client.close()


    def post(self, url: str, payload: dict, headers: dict) -> dict:
        from uuid import uuid4
        call=self.folder/'requests'/(digest({'url':url,'payload':payload})[:20]+'-'+uuid4().hex[:8])
        save(call/'request.json',{'url':url,'payload':payload})
        for attempt in range(3):
            try:
                response = self.client.post(url, json=payload, headers=headers)
            except httpx.RequestError as exc:
                save(call/f'attempt-{attempt+1}.json',{'type':type(exc).__name__,'reason':'transport failed before a complete response','retry':attempt<2})
                if attempt==2:raise RuntimeError('Transport failed after three attempts; request and attempts retained.') from None
                time.sleep(2**attempt)
                continue
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                save(call/f'attempt-{attempt+1}.json',{'http_status':response.status_code,'retry':True})
                time.sleep(2 ** (attempt + 1))
                continue
            if response.is_error:
                raise RuntimeError(f"API HTTP {response.status_code}; progress retained. Check provider/service status.")
            value=response.json()
            if isinstance(value,dict) and value.get('error'):
                save(call/f'attempt-{attempt+1}.json',{'provider_error_code':str(value['error'].get('code','unspecified')),'retry':False})
                raise RuntimeError('Provider returned an error object; sanitized error code retained.')
            save(call/'response.json',value)
            return value
        raise RuntimeError("Request attempts exhausted.")


    def llm(self, name: str, system: str, data: dict, limit: int, json_mode: bool = False) -> Any:
        payload = {"model": self.model, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": serialized(data)}],
            "max_tokens": limit, "enable_thinking": False}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        estimate = token_count(system + serialized(data))
        if estimate > self.settings["max_writer_input_tokens"]:
            raise ValueError(f"{name}: estimated input exceeds configured writing budget ({estimate}).")
        fingerprint = digest({'host':self.host,'payload':payload})
        path = self.folder / "cache" / f"{name}-{fingerprint[:16]}.json"
        save(path.with_suffix('.request.json'),{'endpoint':self.host+'/chat/completions','payload':payload,'request_hash':fingerprint})
        if path.exists():
            response = load(path)["response"]
        else:
            print(f"LLM {name}: approximately {estimate} input tokens", flush=True)
            response = self.post(self.host + "/chat/completions", payload,
                                 {"Authorization": "Bearer " + self.key})
            # Save immediately, including malformed/truncated outputs, for inspection.
            save(path, {"request_hash": fingerprint, "estimated_input_tokens": estimate,
                        "response": response})
        if response["choices"][0].get("finish_reason") != "stop":
            raise ValueError(f"{name}: incomplete model output; retained for inspection.")
        content = response["choices"][0]["message"]["content"]
        return json.loads(content) if json_mode else content


    def retrieve(self, name: str, query: str) -> dict:
        payload = {**self.settings["retrieval"], "query": query}
        path = self.folder / "retrieval" / f"{name}-{digest(payload)[:16]}.json"
        if path.exists():
            return load(path)
        print(f"Retrieve {name}", flush=True)
        result = self.post(self.library["api_url"].rstrip("/") + "/query/data", payload,
                           {"LIGHTRAG-WORKSPACE": self.library["workspace"]})
        if result.get("status") != "success":
            save(path.with_suffix(".failure.json"), result)
            raise ValueError(f"{name}: retrieval failed; failure retained separately.")
        save(path, result)
        return result


