"""
In-house LLM Client - Supports Ollama and local HuggingFace models.
No external API calls - everything runs locally.
"""

import os
import json
import logging
import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, AsyncIterator
from enum import Enum

import aiohttp

logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    """Supported LLM providers."""
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    VLLM = "vllm"


@dataclass
class LLMConfig:
    """Configuration for in-house LLM."""
    
    provider: LLMProvider = LLMProvider.OLLAMA
    
    # Model settings
    model_name: str = "llama3.1:8b"  # Ollama model name
    model_path: Optional[str] = None  # For HuggingFace local path
    
    # Server settings (for Ollama/vLLM)
    base_url: str = "http://localhost:11434"  # Ollama default
    
    # Generation settings
    temperature: float = 0.1  # Low for SQL generation
    max_tokens: int = 1024
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1
    
    # Timeouts
    timeout_seconds: int = 120
    
    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load config from environment variables."""
        provider_str = os.getenv("LLM_PROVIDER", "ollama").lower()
        provider = LLMProvider(provider_str)
        
        return cls(
            provider=provider,
            model_name=os.getenv("LLM_MODEL", "llama3.1:8b"),
            model_path=os.getenv("LLM_MODEL_PATH"),
            base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434"),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "1024")),
        )


@dataclass
class LLMResponse:
    """Response from LLM generation."""
    
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    generation_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "generation_time_ms": self.generation_time_ms,
        }


class BaseLLMClient(ABC):
    """Base class for LLM clients."""
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate completion from prompt."""
        pass
    
    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream completion tokens."""
        pass
    
    @abstractmethod
    async def health_check(self) -> bool:
        """Check if LLM service is available."""
        pass


class OllamaClient(BaseLLMClient):
    """
    Ollama LLM client for local model inference.
    
    Ollama runs models like Llama 3, Mistral, CodeLlama locally.
    Install: curl -fsSL https://ollama.com/install.sh | sh
    Run model: ollama run llama3.1:8b
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig.from_env()
        self.base_url = self.config.base_url.rstrip("/")
        self._session: Optional[aiohttp.ClientSession] = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session
    
    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
    
    async def health_check(self) -> bool:
        """Check if Ollama is running."""
        try:
            session = await self._get_session()
            async with session.get(f"{self.base_url}/api/tags") as resp:
                return resp.status == 200
        except Exception as e:
            logger.warning(f"Ollama health check failed: {e}")
            return False
    
    async def list_models(self) -> List[str]:
        """List available models in Ollama."""
        try:
            session = await self._get_session()
            async with session.get(f"{self.base_url}/api/tags") as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
        return []
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate completion using Ollama API."""
        import time
        
        model = model or self.config.model_name
        start_time = time.perf_counter()
        
        # Build request payload
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature or self.config.temperature,
                "num_predict": max_tokens or self.config.max_tokens,
                "top_p": self.config.top_p,
                "top_k": self.config.top_k,
                "repeat_penalty": self.config.repeat_penalty,
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        session = await self._get_session()
        
        try:
            async with session.post(
                f"{self.base_url}/api/generate",
                json=payload
            ) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise RuntimeError(f"Ollama error: {error_text}")
                
                data = await resp.json()
                
                generation_time = (time.perf_counter() - start_time) * 1000
                
                return LLMResponse(
                    text=data.get("response", ""),
                    model=model,
                    prompt_tokens=data.get("prompt_eval_count", 0),
                    completion_tokens=data.get("eval_count", 0),
                    total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                    generation_time_ms=generation_time,
                    metadata={
                        "done": data.get("done", True),
                        "context": data.get("context"),
                    }
                )
        except aiohttp.ClientError as e:
            raise RuntimeError(f"Failed to connect to Ollama: {e}")
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream completion tokens from Ollama."""
        model = model or self.config.model_name
        
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        session = await self._get_session()
        
        async with session.post(
            f"{self.base_url}/api/generate",
            json=payload
        ) as resp:
            async for line in resp.content:
                if line:
                    try:
                        data = json.loads(line)
                        token = data.get("response", "")
                        if token:
                            yield token
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue
    
    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Chat completion using Ollama chat API."""
        import time
        
        model = model or self.config.model_name
        start_time = time.perf_counter()
        
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            }
        }
        
        session = await self._get_session()
        
        async with session.post(
            f"{self.base_url}/api/chat",
            json=payload
        ) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise RuntimeError(f"Ollama chat error: {error_text}")
            
            data = await resp.json()
            generation_time = (time.perf_counter() - start_time) * 1000
            
            message = data.get("message", {})
            
            return LLMResponse(
                text=message.get("content", ""),
                model=model,
                prompt_tokens=data.get("prompt_eval_count", 0),
                completion_tokens=data.get("eval_count", 0),
                total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                generation_time_ms=generation_time,
            )


class HuggingFaceLocalClient(BaseLLMClient):
    """
    Local HuggingFace model client using transformers.
    Loads model directly into memory - no external server needed.
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig.from_env()
        self._model = None
        self._tokenizer = None
        self._loaded = False
    
    def _load_model(self):
        """Lazy load the model."""
        if self._loaded:
            return
        
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError("transformers and torch required for HuggingFace client")
        
        model_path = self.config.model_path or self.config.model_name
        
        logger.info(f"Loading model: {model_path}")
        
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        
        self._loaded = True
        logger.info("Model loaded successfully")
    
    async def health_check(self) -> bool:
        """Check if model can be loaded."""
        try:
            self._load_model()
            return True
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate completion using local model."""
        import time
        import torch
        
        self._load_model()
        start_time = time.perf_counter()
        
        # Combine system prompt and user prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt
        
        inputs = self._tokenizer(full_prompt, return_tensors="pt").to(self._model.device)
        prompt_tokens = inputs.input_ids.shape[1]
        
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        
        generated = outputs[0][prompt_tokens:]
        text = self._tokenizer.decode(generated, skip_special_tokens=True)
        
        generation_time = (time.perf_counter() - start_time) * 1000
        completion_tokens = len(generated)
        
        return LLMResponse(
            text=text,
            model=self.config.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            generation_time_ms=generation_time,
        )
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream tokens from local model."""
        # For simplicity, generate full response then yield
        response = await self.generate(prompt, system_prompt, **kwargs)
        for char in response.text:
            yield char
            await asyncio.sleep(0.01)  # Simulate streaming


class VLLMClient(BaseLLMClient):
    """
    vLLM client for high-performance inference.
    vLLM is optimized for production serving with PagedAttention.
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig.from_env()
        self.base_url = self.config.base_url.rstrip("/")
        self._session: Optional[aiohttp.ClientSession] = None
    
    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session
    
    async def health_check(self) -> bool:
        try:
            session = await self._get_session()
            async with session.get(f"{self.base_url}/health") as resp:
                return resp.status == 200
        except Exception:
            return False
    
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate using vLLM OpenAI-compatible API."""
        import time
        
        start_time = time.perf_counter()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        
        session = await self._get_session()
        
        async with session.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload
        ) as resp:
            data = await resp.json()
            
            generation_time = (time.perf_counter() - start_time) * 1000
            choice = data.get("choices", [{}])[0]
            usage = data.get("usage", {})
            
            return LLMResponse(
                text=choice.get("message", {}).get("content", ""),
                model=self.config.model_name,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                generation_time_ms=generation_time,
            )
    
    async def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream from vLLM."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": True,
        }
        
        session = await self._get_session()
        
        async with session.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload
        ) as resp:
            async for line in resp.content:
                line = line.decode().strip()
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue


def get_llm_client(config: Optional[LLMConfig] = None) -> BaseLLMClient:
    """Factory function to get appropriate LLM client."""
    config = config or LLMConfig.from_env()
    
    if config.provider == LLMProvider.OLLAMA:
        return OllamaClient(config)
    elif config.provider == LLMProvider.HUGGINGFACE:
        return HuggingFaceLocalClient(config)
    elif config.provider == LLMProvider.VLLM:
        return VLLMClient(config)
    else:
        raise ValueError(f"Unknown provider: {config.provider}")


# Singleton instance
_llm_client: Optional[BaseLLMClient] = None


def get_default_client() -> BaseLLMClient:
    """Get or create default LLM client."""
    global _llm_client
    if _llm_client is None:
        _llm_client = get_llm_client()
    return _llm_client
