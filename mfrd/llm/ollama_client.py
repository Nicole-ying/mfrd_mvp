from __future__ import annotations
from typing import Dict, Any, Optional
import json, requests

class OllamaClient:
    def __init__(self, model: str, host: str = "http://localhost:11434", schema: Optional[dict] = None):
        self.model = model
        self.host = host.rstrip("/")
        self.schema = schema

    def complete_json(self, system: str, user: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
        url = f"{self.host}/api/chat"
        body: Dict[str, Any] = {
            "model": self.model,
            "messages":[{"role":"system","content":system},{"role":"user","content":user}],
            "options":{"temperature": temperature, "num_predict": max_tokens},
            "stream": False,
        }
        if self.schema is not None:
            body["format"] = self.schema
        r = requests.post(url, data=json.dumps(body), timeout=240)
        r.raise_for_status()
        data = r.json()
        content = data["message"]["content"]
        return json.loads(content)
