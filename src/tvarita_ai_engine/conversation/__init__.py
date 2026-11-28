"""Unified role-based conversational orchestration and grounded RAG."""
from .engine import AgentRole, ConversationEngine, ChatResult, classify_intent, chat
from .rag import KnowledgeBase, KnowledgeDocument, RetrievedChunk, retrieve_knowledge, generate_grounded_response
from .tools import ToolRequest, generate_tool_request, generate_product_listing, extract_entities

__all__ = ["AgentRole", "ConversationEngine", "ChatResult", "KnowledgeBase", "KnowledgeDocument", "RetrievedChunk", "ToolRequest", "chat", "classify_intent", "extract_entities", "generate_tool_request", "generate_product_listing", "retrieve_knowledge", "generate_grounded_response"]
