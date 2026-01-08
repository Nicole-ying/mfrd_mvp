from __future__ import annotations
from typing import Dict, Any, Optional
import os, json, requests

class OpenAIClient:
    def __init__(self, model: str, api_key: Optional[str]=None, api_base: Optional[str]=None):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        self.api_base = api_base or "https://api.openai.com/v1"

    def complete_json(self, system: str, user: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
        url = f"{self.api_base}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages":[{"role":"system","content":system},{"role":"user","content":user}],
                "response_format":{"type":"json_object"}}
        r = requests.post(url, headers=headers, data=json.dumps(body), timeout=180)
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        return json.loads(content)
