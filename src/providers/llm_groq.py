"""
Enhanced LLM Provider with Async Support
All features configurable via .env file.
"""
import requests
from typing import List, Dict, Optional
import time


class GroqLLM:
    """
    Enhanced Groq LLM client with async support and retries.
    """
    
    def __init__(
        self,
        enabled: bool = True,
        api_key: str = "",
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.2,
        max_tokens: int = 350,
        timeout: float = 60.0,
        max_retries: int = 2,
        enable_async: bool = True,
    ):
        if enabled and not api_key:
            raise RuntimeError('GROQ_API_KEY is missing in .env')
        
        self.enabled = enabled
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.enable_async = enable_async
        self.url = 'https://api.groq.com/openai/v1/chat/completions'
        # Reused across calls so repeat requests keep the TCP/TLS connection
        # alive instead of re-handshaking every turn — the fresh-handshake
        # cost is small direct-to-Groq but doubles behind a MITM proxy
        # (e.g. Zscaler), which re-terminates TLS on its own hop.
        self._session = requests.Session()

        # Stats
        self._stats = {
            "completions": 0,
            "total_tokens": 0,
            "total_time_sec": 0.0,
            "retries": 0,
            "errors": 0,
        }
    
    def complete(self, messages: List[Dict[str, str]]) -> str:
        """
        Complete chat with JSON response format.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
        
        Returns:
            JSON string response
        """
        if not self.enabled:
            # Return minimal valid JSON when disabled
            return '{"intent":"handoff","say":"LLM disabled","script_blocks":["handoff_main"]}'

        # orchestrator.py calls this from a plain synchronous loop, never
        # from inside a running event loop, so the aiohttp/asyncio.run path
        # this used to take bought no real concurrency — it only cost a
        # fresh event loop + fresh TCP/TLS connection on every single turn.
        # self._session below reuses one connection across all calls instead.
        return self._complete_sync(messages)
    
    def _complete_sync(self, messages: List[Dict[str, str]]) -> str:
        """Synchronous completion with retries."""
        start_time = time.time()
        
        payload = {
            'model': self.model,
            'messages': messages,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'stream': False,
            'response_format': {'type': 'json_object'}
        }
        
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }
        
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self._session.post(
                    self.url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout
                )
                r.raise_for_status()
                
                response_data = r.json()
                content = response_data['choices'][0]['message']['content']
                
                # Update stats
                processing_time = time.time() - start_time
                self._stats["completions"] += 1
                self._stats["total_time_sec"] += processing_time
                if attempt > 0:
                    self._stats["retries"] += attempt
                
                # Track tokens if available
                if 'usage' in response_data:
                    self._stats["total_tokens"] += response_data['usage'].get('total_tokens', 0)
                
                return content
            
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    wait_time = 2 ** attempt  # Exponential backoff
                    print(f"[LLM] Retry {attempt + 1}/{self.max_retries} after {wait_time}s: {e}")
                    time.sleep(wait_time)
        
        # All retries failed
        self._stats["errors"] += 1
        print(f"[LLM] All retries failed: {last_error}")
        raise last_error
    
    def get_stats(self) -> dict:
        """Return LLM statistics."""
        stats = self._stats.copy()
        if stats["completions"] > 0:
            stats["avg_time_sec"] = stats["total_time_sec"] / stats["completions"]
        return stats
    
    def reset_stats(self):
        """Reset statistics."""
        self._stats = {
            "completions": 0,
            "total_tokens": 0,
            "total_time_sec": 0.0,
            "retries": 0,
            "errors": 0,
        }
    
    def get_config(self) -> dict:
        """Return current configuration."""
        return {
            "enabled": self.enabled,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "enable_async": self.enable_async,
        }

    def stream_complete(self, messages: List[Dict[str, str]]):
        """
        Stream tokens from Groq via SSE (Server-Sent Events).
        Yields text strings as they arrive — no response_format=json_object
        since streaming is used for plain-text TTS pipeline only.

        Usage:
            for token in llm.stream_complete(messages):
                buffer += token
        """
        if not self.enabled:
            yield '{"intent":"handoff","say":"LLM disabled"}'
            return

        payload = {
            'model':       self.model,
            'messages':    messages,
            'temperature': self.temperature,
            'max_tokens':  self.max_tokens,
            'stream':      True,
            # NO response_format — plain text stream for TTS pipeline
        }
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type':  'application/json',
        }

        import json as _json
        try:
            r = self._session.post(
                self.url,
                headers=headers,
                json=payload,
                stream=True,
                timeout=self.timeout,
            )
            r.raise_for_status()

            for line in r.iter_lines():
                if not line:
                    continue
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    data = line[6:]
                    if data == '[DONE]':
                        break
                    try:
                        chunk = _json.loads(data)
                        delta = chunk['choices'][0]['delta'].get('content', '')
                        if delta:
                            yield delta
                    except Exception:
                        pass

        except Exception as e:
            self._stats['errors'] += 1
            print(f'[LLM] Stream error: {e}')
            raise