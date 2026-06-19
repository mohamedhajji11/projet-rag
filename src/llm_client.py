#!/usr/bin/env python3
"""
Unified LLM Client wrapper for Ollama & Groq API.
Designed as a drop-in replacement for ollama.Client.
"""

import os
import requests
import ollama

class LLMClient:
    """Wrapper class for Ollama and Groq APIs to provide a unified interface.
    
    Behaves similarly to ollama.Client.
    """
    
    def __init__(self, host: str = None, model: str = None, temperature: float = None):
        self.host = host or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = model or os.getenv("OLLAMA_MODEL", "mistral:7b-instruct")
        self.temperature = temperature if temperature is not None else float(os.getenv("TEMPERATURE", "0.0"))
        
    def generate(self, model: str, prompt: str, system: str = None, stream: bool = False, options: dict = None) -> dict:
        """Generate response matching ollama.Client.generate response schema."""
        groq_models = [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "gemma2-9b-it"
        ]
        
        # Check if the requested model is a Groq model (or prefixed with groq/)
        is_groq = False
        target_model = model
        if target_model.startswith("groq/"):
            target_model = target_model.replace("groq/", "")
            is_groq = True
        elif target_model in groq_models:
            is_groq = True
            
        if is_groq:
            # Groq API implementation
            # Reload environment variable to ensure we pick up runtime edits to .env
            from dotenv import load_dotenv
            load_dotenv()
            
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                return {"response": "Erreur : GROQ_API_KEY n'est pas configuré dans votre fichier .env. Veuillez configurer la clé d'API Groq pour utiliser ce modèle."}
                
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            url = "https://api.groq.com/openai/v1/chat/completions"
            if api_key.startswith("sk-or-v1-"):
                url = "https://openrouter.ai/api/v1/chat/completions"
                headers["HTTP-Referer"] = "http://localhost:8000"
                headers["X-Title"] = "P4 RAG Hybrid"
                
                # Map standard Groq models to OpenRouter model names
                model_mapping = {
                    "llama-3.3-70b-versatile": "meta-llama/llama-3.3-70b-instruct",
                    "llama-3.1-8b-instant": "meta-llama/llama-3.1-8b-instruct",
                    "mixtral-8x7b-32768": "mistralai/mixtral-8x7b-instruct",
                    "gemma2-9b-it": "google/gemma-2-9b-it"
                }
                target_model = model_mapping.get(target_model, target_model)
            
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            
            temp = self.temperature
            if options and "temperature" in options:
                temp = options["temperature"]
                
            payload = {
                "model": target_model,
                "messages": messages,
                "temperature": temp
            }
            
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=30)
                r.raise_for_status()
                res = r.json()
                content = res["choices"][0]["message"]["content"]
                return {"response": content}
            except Exception as e:
                provider_name = "OpenRouter" if api_key.startswith("sk-or-v1-") else "Groq"
                return {"response": f"Erreur de communication avec l'API {provider_name} : {str(e)}"}
        else:
            # Delegate to standard local Ollama
            try:
                client = ollama.Client(host=self.host)
                return client.generate(
                    model=model,
                    prompt=prompt,
                    system=system,
                    stream=stream,
                    options=options
                )
            except Exception as e:
                return {"response": f"Erreur de connexion à Ollama ({self.host}) : {str(e)}. Assurez-vous qu'Ollama est démarré localement (ollama serve)."}

    def embeddings(self, model: str, prompt: str) -> dict:
        """Delegate embeddings to local Ollama client."""
        try:
            client = ollama.Client(host=self.host)
            return client.embeddings(model=model, prompt=prompt)
        except Exception as e:
            # Provide empty fallback embedding of 768 dimensions in case Ollama is offline
            # nomic-embed-text size is 768.
            print(f"Embedding generation via Ollama failed: {e}. Using zero-vector fallback.")
            return {"embedding": [0.0] * 768}

def get_llm_client(host: str = None) -> LLMClient:
    """Helper factory function to get LLMClient instance."""
    return LLMClient(host=host)
