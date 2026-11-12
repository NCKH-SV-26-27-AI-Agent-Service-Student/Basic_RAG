import httpx

class LLMTimeout(Exception): pass
class LLMUnavailable(Exception): pass
class OpenAICompatClient:
    def __init__(self, base_url, model, *, api_key=None, timeout=60, temperature=.1, max_tokens=700, client=None):
        self.model=model; self.base_url=base_url.rstrip("/"); self.temperature=temperature; self.max_tokens=max_tokens
        headers={"Authorization":f"Bearer {api_key}"} if api_key else {}
        self.client=client or httpx.AsyncClient(timeout=timeout, headers=headers)
    async def generate(self,messages):
        try:
            r=await self.client.post(self.base_url+"/chat/completions",json={"model":self.model,"messages":messages,"temperature":self.temperature,"max_tokens":self.max_tokens})
            r.raise_for_status(); content=r.json()["choices"][0]["message"]["content"]
            if not isinstance(content,str): raise ValueError("invalid content")
            return content
        except httpx.TimeoutException as e: raise LLMTimeout() from e
        except Exception as e: raise LLMUnavailable() from e
    async def close(self): await self.client.aclose()
