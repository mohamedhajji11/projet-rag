#!/usr/bin/env python3
"""
Agent Retrieval.
Reçoit la question de l'utilisateur, interroge le serveur MCP pour faire du RAG
et retourne une réponse sourcée prête pour l'Agent Validation.
"""

import json
from pathlib import Path
import sys

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError:
    print("mcp-python sdk missing. pip install mcp")
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[2]

class AgentRetrieval:
    def __init__(self, mcp_server_path: str = None):
        if mcp_server_path is None:
            self.mcp_server_path = str(ROOT / "src" / "mcp_server" / "server.py")
        else:
            self.mcp_server_path = mcp_server_path

        # Get python from venv if exists
        venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
        if venv_python.exists():
            self.python_cmd = str(venv_python)
        else:
            self.python_cmd = "python"

    async def retrieve_answer(self, question: str, variant: str = "v3") -> dict:
        """
        Interroge le serveur MCP via stdio pour obtenir une réponse RAG.
        """
        # Configure le client stdio pour lancer le serveur MCP en subprocess
        server_params = StdioServerParameters(
            command=self.python_cmd,
            args=[self.mcp_server_path]
        )

        try:
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    # Initialisation
                    await session.initialize()
                    
                    # Appel de l'outil
                    result = await session.call_tool("retrieve_and_answer", arguments={
                        "query": question,
                        "variant": variant
                    })
                    
                    # Result content is usually a list of text content objects
                    if result and hasattr(result, "content") and len(result.content) > 0:
                        json_str = result.content[0].text
                        data = json.loads(json_str)
                        return data
                    else:
                        return {"error": "Empty or invalid response from MCP server"}
                        
        except Exception as e:
            return {"error": f"Failed to call MCP server: {str(e)}"}

# For standalone testing
if __name__ == "__main__":
    import asyncio
    
    async def test():
        agent = AgentRetrieval()
        print("Interrogation de l'Agent Retrieval (Variant V3)...")
        res = await agent.retrieve_answer("Qu'est ce que le RAG ?")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        
    asyncio.run(test())
