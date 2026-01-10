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
        
        print(f"\n{'='*60}")
        print(f"DEBUG: Sending request to Ollama")
        print(f"Model: {self.model}")
        print(f"URL: {url}")
        print(f"Max tokens: {max_tokens}")
        print(f"Has schema: {self.schema is not None}")
        print(f"{'='*60}\n")
        
        try:
            r = requests.post(url, data=json.dumps(body), timeout=240)
            r.raise_for_status()
        except requests.exceptions.RequestException as e:
            print(f"ERROR: Request to Ollama failed: {e}")
            raise
        
        data = r.json()
        
        # Debug: print full response
        print(f"\n{'='*60}")
        print(f"DEBUG: Full Ollama API response:")
        print(f"{'='*60}")
        print(json.dumps(data, indent=2))
        print(f"{'='*60}\n")
        
        content = data.get("message", {}).get("content", "")
        
        # Debug: print the raw content
        print(f"\n{'='*60}")
        print(f"DEBUG: Raw Ollama response content:")
        print(f"{'='*60}")
        print(repr(content))
        print(f"{'='*60}\n")
        
        # Handle empty content
        if not content or not content.strip():
            raise ValueError(f"Ollama returned empty content. Full response: {json.dumps(data, indent=2)}")
        
        # Try to clean markdown-wrapped JSON if present
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            print(f"ERROR: Failed to parse JSON. Content length: {len(content)}")
            print(f"First 500 chars: {content[:500]}")
            raise ValueError(f"Invalid JSON from Ollama: {e}") from e
