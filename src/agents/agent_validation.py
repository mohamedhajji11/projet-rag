#!/usr/bin/env python3
"""
Agent Validation.
Reçoit la question, la réponse générée et les sources utilisées.
Vérifie la "Faithfulness" (fidélité) de la réponse vis-à-vis des sources
pour détecter les hallucinations.
"""

import time
import json
import ollama

class AgentValidation:
    def __init__(self, ollama_host: str = "http://localhost:11434", llm_model: str = "mistral:7b-q4_K_M"):
        self.ollama_host = ollama_host
        self.llm_model = llm_model
        self.client = ollama.Client(host=self.ollama_host)
        
        self.system_prompt = (
            "Tu es un agent expert en validation (LLM-as-a-judge). "
            "Ta seule tâche est de vérifier si la réponse fournie est ENTIÈREMENT "
            "supportée par les sources (chunks) fournies.\n\n"
            "Analyse chaque affirmation de la réponse.\n"
            "Si toutes les affirmations sont présentes dans les sources, réponds 'STATUS: PASS'.\n"
            "Si au moins une affirmation n'est pas dans les sources (hallucination), réponds 'STATUS: FAIL'.\n"
            "Donne ensuite une brève justification.\n"
            "Format strict attendu:\n"
            "STATUS: [PASS/FAIL]\n"
            "JUSTIFICATION: [Ton explication]"
        )

    def validate(self, question: str, answer: str, sources_texts: list) -> dict:
        """
        Valide la réponse en fonction des sources.
        """
        start_time = time.perf_counter()
        
        # S'il n'y a pas de réponse valide ou s'il y a une erreur
        if not answer or answer.startswith("Error"):
            return {
                "status": "FAIL",
                "justification": "Pas de réponse valide générée.",
                "validation_time_ms": 0
            }
            
        # S'il n'y a pas de sources
        if not sources_texts:
            return {
                "status": "FAIL",
                "justification": "Aucune source fournie pour vérifier la réponse.",
                "validation_time_ms": 0
            }

        # Build context
        context_str = "\n\n".join([f"Source {i+1}:\n{text}" for i, text in enumerate(sources_texts)])
        
        prompt = f"""Question originale: {question}

Réponse générée à vérifier:
{answer}

Sources disponibles:
{context_str}

Évalue la réponse selon les instructions du système."""

        try:
            response = self.client.generate(
                model=self.llm_model,
                prompt=prompt,
                system=self.system_prompt,
                stream=False,
                options={
                    "temperature": 0.0, # Must be 0 for reproducible validation
                }
            )
            
            val_text = response.get("response", "")
            
            # Parsing the output
            status = "UNKNOWN"
            if "STATUS: PASS" in val_text.upper():
                status = "PASS"
            elif "STATUS: FAIL" in val_text.upper():
                status = "FAIL"
                
            justification = val_text.split("JUSTIFICATION:")[-1].strip() if "JUSTIFICATION:" in val_text else val_text
            
            validation_time_ms = (time.perf_counter() - start_time) * 1000
            
            return {
                "status": status,
                "justification": justification,
                "raw_output": val_text,
                "validation_time_ms": validation_time_ms
            }
            
        except Exception as e:
            return {
                "status": "ERROR",
                "justification": f"Validation LLM call failed: {e}",
                "validation_time_ms": (time.perf_counter() - start_time) * 1000
            }

# Standalone test
if __name__ == "__main__":
    agent = AgentValidation()
    res = agent.validate(
        "Qu'est-ce que le RAG ?", 
        "Le RAG est un système hybride.", 
        ["Le RAG (Retrieval-Augmented Generation) est un système hybride."]
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
