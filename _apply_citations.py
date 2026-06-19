"""Apply all changes for Interactive Citations + Hybrid Fusion Inspector."""
import re

# ============================================================================
# Common new system prompt (citation-aware)
# ============================================================================
NEW_SYSTEM_PROMPT = (
    '"Tu es un assistant IA expert. Réponds uniquement en fonction du contexte fourni. "'
    '\n        "Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant '
    "le numéro de la source entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...'). \""
    '\n        "Si l\'information n\'est pas disponible dans le contexte, réponds: '
    "\\\"Je ne dispose pas de cette information dans le corpus.\\\"'\""
)

NEW_CONTEXT_TEMPLATE = '''        # Build context
        context_text = "\\n\\n".join([
            f"[Source {i}]: [{chunk['source_file']}]\\n{chunk['text']}"
            for i, chunk in enumerate(chunks, 1)
        ])'''

NEW_PROMPT_TEMPLATE = '''        # Build prompt
        prompt = f"""Contexte:
{context_text}

Question: {query}

Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources sous forme de numéros entre crochets (ex: [1], [2]).
"""'''

OLD_CONTEXT_PATTERN = r'''        # Build context\r?\n        context_text = "\\n\\n"\.join\(\[\r?\n            f"\[{chunk\['source_file'\]}\]\\n{chunk\['text'\]}"\r?\n            for chunk in chunks\r?\n        \]\)'''

OLD_CONTEXT_PATTERN2 = r'''        # Build context from reranked chunks\r?\n        context_text = "\\n\\n"\.join\(\[\r?\n            f"\[{chunk\['source_file'\]}\]\\n{chunk\['text'\]}"\r?\n            for chunk in chunks\r?\n        \]\)'''

OLD_PROMPT_PATTERN = r"""        # Build prompt\r?\n        prompt = f\"\"\"Contexte:\r?\n\{context_text\}\r?\n\r?\nQuestion: \{query\}\r?\n\r?\nRéponds en utilisant UNIQUEMENT les informations du contexte\. Cite toujours tes sources\.\r?\n\"\"\""""

# ============================================================================
# 1. Update V1 (different structure — uses self.config.system_prompt inline)
# ============================================================================
print("=" * 60)
print("[1/5] Updating V1 (v1_lexical.py)")

with open("src/rag/v1_lexical.py", "r", encoding="utf-8") as f:
    v1 = f.read()

# Update system prompt
old_v1_prompt = '''self.system_prompt = """Tu es un assistant IA expert en répondre aux questions basées sur un corpus fourni.

Règles CRITIQUES :
1. Réponds UNIQUEMENT en utilisant les extraits fournis ci-dessous.
2. Si l'information n'est pas dans les extraits, dis explicitement : "Cette information n'est pas disponible dans le corpus fourni."
3. Pour CHAQUE affirmation, cite la source entre parenthèses : [Source: nomfichier.pdf page X]
4. Ne génère jamais d'informations qui ne sont pas dans les extraits.
5. Sois concis et précis."""'''

new_v1_prompt = '''self.system_prompt = """Tu es un assistant IA expert en répondre aux questions basées sur un corpus fourni.

Règles CRITIQUES :
1. Réponds UNIQUEMENT en utilisant les extraits fournis ci-dessous.
2. Si l'information n'est pas dans les extraits, dis explicitement : "Cette information n'est pas disponible dans le corpus fourni."
3. Pour CHAQUE affirmation, cite TOUJOURS la source en insérant le numéro entre crochets, par exemple [1] ou [2] (ex: 'Selon la source [1], ...').
4. Ne génère jamais d'informations qui ne sont pas dans les extraits.
5. Sois concis et précis."""'''

v1 = v1.replace(old_v1_prompt, new_v1_prompt)

# Update context format in V1 generate (already uses numbered format [i])
# The V1 context already uses `[{i}]` notation — just add "[Source {i}]:" prefix
old_v1_ctx = '''context_parts.append(f"[{i}] {chunk['source_file']} (type: {chunk['source_type']})")'''
new_v1_ctx = '''context_parts.append(f"[Source {i}]: [{chunk['source_file']}] (type: {chunk['source_type']})")'''
v1 = v1.replace(old_v1_ctx, new_v1_ctx)

# Update the prompt instruction
old_v1_instr = '''Réponse (cite les sources):"""'''
new_v1_instr = '''Réponse (cite toujours tes sources sous forme de numéros entre crochets, ex: [1], [2]):"""'''
v1 = v1.replace(old_v1_instr, new_v1_instr)

with open("src/rag/v1_lexical.py", "w", encoding="utf-8") as f:
    f.write(v1)
print("  [OK] V1 updated")

# ============================================================================
# 2. Update V2 (v2_dense.py)
# ============================================================================
print("[2/5] Updating V2 (v2_dense.py)")

with open("src/rag/v2_dense.py", "r", encoding="utf-8") as f:
    v2 = f.read()

# System prompt
v2 = v2.replace(
    '"Cite toujours tes sources: [Source: filename]. "',
    '"Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant le numéro de la source entre crochets, par exemple [1] ou [2] (ex: \'Selon la source [1], ...\'). "'
)

# Context format
v2 = v2.replace(
    '''f"[{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for chunk in chunks''',
    '''f"[Source {i}]: [{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for i, chunk in enumerate(chunks, 1)'''
)

# Prompt instruction
v2 = v2.replace(
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources.",
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources sous forme de numéros entre crochets (ex: [1], [2])."
)

with open("src/rag/v2_dense.py", "w", encoding="utf-8") as f:
    f.write(v2)
print("  [OK] V2 updated")

# ============================================================================
# 3. Update V3 (v3_hybrid.py) — system prompt already done, just context + prompt
# ============================================================================
print("[3/5] Updating V3 (v3_hybrid.py)")

with open("src/rag/v3_hybrid.py", "r", encoding="utf-8") as f:
    v3 = f.read()

# Context format
v3 = v3.replace(
    '''f"[{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for chunk in chunks''',
    '''f"[Source {i}]: [{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for i, chunk in enumerate(chunks, 1)'''
)

# Prompt instruction
v3 = v3.replace(
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources.",
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources sous forme de numéros entre crochets (ex: [1], [2])."
)

with open("src/rag/v3_hybrid.py", "w", encoding="utf-8") as f:
    f.write(v3)
print("  [OK] V3 updated")

# ============================================================================
# 4. Update V4 (v4_hybrid_reranker.py)
# ============================================================================
print("[4/5] Updating V4 (v4_hybrid_reranker.py)")

with open("src/rag/v4_hybrid_reranker.py", "r", encoding="utf-8") as f:
    v4 = f.read()

# System prompt
v4 = v4.replace(
    '"Cite toujours tes sources: [Source: filename]. "',
    '"Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant le numéro de la source entre crochets, par exemple [1] ou [2] (ex: \'Selon la source [1], ...\'). "'
)

# Context format — V4 uses "Build context from reranked chunks"
v4 = v4.replace(
    '''f"[{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for chunk in chunks''',
    '''f"[Source {i}]: [{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for i, chunk in enumerate(chunks, 1)'''
)

# Prompt instruction
v4 = v4.replace(
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources.",
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources sous forme de numéros entre crochets (ex: [1], [2])."
)

with open("src/rag/v4_hybrid_reranker.py", "w", encoding="utf-8") as f:
    f.write(v4)
print("  [OK] V4 updated")

# ============================================================================
# 5. Update V5 (v5_hybrid_qr.py)
# ============================================================================
print("[5/5] Updating V5 (v5_hybrid_qr.py)")

with open("src/rag/v5_hybrid_qr.py", "r", encoding="utf-8") as f:
    v5 = f.read()

# System prompt
v5 = v5.replace(
    '"Cite toujours tes sources: [Source: filename]. "',
    '"Pour chaque fait ou information importante que tu donnes, cite TOUJOURS la source en insérant le numéro de la source entre crochets, par exemple [1] ou [2] (ex: \'Selon la source [1], ...\'). "'
)

# Context format
v5 = v5.replace(
    '''f"[{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for chunk in chunks''',
    '''f"[Source {i}]: [{chunk[\'source_file\']}]\\n{chunk[\'text\']}"
            for i, chunk in enumerate(chunks, 1)'''
)

# Prompt instruction
v5 = v5.replace(
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources.",
    "Réponds en utilisant UNIQUEMENT les informations du contexte. Cite toujours tes sources sous forme de numéros entre crochets (ex: [1], [2])."
)

with open("src/rag/v5_hybrid_qr.py", "w", encoding="utf-8") as f:
    f.write(v5)
print("  [OK] V5 updated")

print("\n" + "=" * 60)
print("All 5 RAG variants updated with citation-aware prompts!")
print("=" * 60)
