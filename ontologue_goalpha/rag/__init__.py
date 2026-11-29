"""Retrieval backends for blind / low-identity proteins."""

from ontologue_goalpha.rag.faiss_index import FaissHNSWIndex
from ontologue_goalpha.rag.go_text import GOTextIndex

__all__ = ["FaissHNSWIndex", "GOTextIndex"]
