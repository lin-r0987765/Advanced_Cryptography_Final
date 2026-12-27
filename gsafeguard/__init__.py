"""G-Safeguard (ACL 2025) re-implementation: detect and isolate attacked agents in an LLM
multi-agent system (MAS) with an edge-featured graph attention network.

Pipeline:  generate (MAS dialogues)  ->  train (GNN)  ->  evaluate (MAS with/without defense)  ->  summarize
"""
__version__ = "1.0.0"
