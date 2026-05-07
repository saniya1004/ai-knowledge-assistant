"""
Agent tools — each tool is a self-contained callable with a strict interface:
  - `name`: unique identifier used by the planner
  - `description`: natural-language description the planner uses to select this tool
  - `execute(input_str)`: async, returns a string result
  - `schema`: JSON schema for structured input validation (future extensibility)

Design: tools don't know about each other or the LLM.
The agent executor wires them together.
"""
from __future__ import annotations

import asyncio
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.exceptions import ToolExecutionError, UnsupportedFileTypeError
from app.core.logging import get_logger
from app.core.schemas import SourceChunk

logger = get_logger(__name__)


# ── Tool base class ────────────────────────────────────────────────────────────

class BaseTool(ABC):
    """Contract every tool must satisfy."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @abstractmethod
    async def execute(self, tool_input: str) -> str: ...

    def to_schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description}


# ── Tool: Knowledge Retrieval ──────────────────────────────────────────────────

class RetrievalTool(BaseTool):
    """
    Searches the RAG knowledge base using semantic similarity.
    The agent should use this when the user's query requires factual
    grounding from ingested documents.
    """

    name = "retrieve_knowledge"
    description = (
        "Searches the knowledge base for relevant information. "
        "Use this when you need facts, details, or context from documents. "
        "Input: a specific search query string."
    )

    async def execute(self, tool_input: str) -> str:
        from app.services.rag_pipeline import get_rag_pipeline

        pipeline = get_rag_pipeline()
        try:
            chunks: list[SourceChunk] = await pipeline.retrieve(tool_input)
            if not chunks:
                return "No relevant information found in the knowledge base for this query."

            parts = []
            for i, chunk in enumerate(chunks, 1):
                parts.append(
                    f"[Result {i} — {chunk.document_name}, score={chunk.score:.2f}]\n"
                    f"{chunk.content}"
                )
            return "\n\n".join(parts)
        except Exception as e:
            raise ToolExecutionError(f"Retrieval failed: {e}", tool=self.name) from e


# ── Tool: File Reader ──────────────────────────────────────────────────────────

class FileReaderTool(BaseTool):
    """
    Reads a file from the upload directory and returns its text content.
    Supports: txt, md, pdf, docx.
    Input format: filename (not full path — restricted to upload dir for security).
    """

    name = "read_file"
    description = (
        "Reads a file from the knowledge store and returns its text content. "
        "Use this when the user references a specific file by name. "
        "Input: filename (e.g. 'report.pdf' or 'notes.txt')."
    )

    async def execute(self, tool_input: str) -> str:
        filename = Path(tool_input.strip()).name  # Strip path traversal
        file_path = Path(settings.UPLOAD_DIR) / filename

        if not file_path.exists():
            return f"File '{filename}' not found in the knowledge store."

        ext = file_path.suffix.lstrip(".").lower()
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise UnsupportedFileTypeError(
                f"File type '{ext}' not supported", tool=self.name
            )

        try:
            from app.services.rag_pipeline import DocumentLoader

            loader = DocumentLoader()
            doc = await loader.load(file_path, filename)
            # Truncate to avoid flooding the agent context
            max_chars = 4000
            content = doc.content
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n\n[... truncated — {len(doc.content)} chars total]"
            return f"Content of '{filename}':\n\n{content}"
        except Exception as e:
            raise ToolExecutionError(f"File read failed: {e}", tool=self.name) from e


# ── Tool: Summarizer ───────────────────────────────────────────────────────────

class SummarizerTool(BaseTool):
    """
    Produces a concise summary of a given text using the LLM.
    Use this when retrieved content is long and needs condensation before
    passing it to a subsequent reasoning step.
    Input: text to summarize (up to 6000 chars).
    """

    name = "summarize_text"
    description = (
        "Summarizes a long piece of text into key points. "
        "Use this to condense lengthy retrieved passages before reasoning. "
        "Input: the text to summarize."
    )

    async def execute(self, tool_input: str) -> str:
        from app.services.llm_router import get_llm_router

        router = get_llm_router()
        text = tool_input[:6000]  # Hard cap before sending to LLM

        try:
            response = await router.complete(
                messages=[{"role": "user", "content": f"Summarize the following text concisely, preserving key facts:\n\n{text}"}],
                system="You are a precise summarizer. Return a bullet-pointed summary of the most important facts.",
                temperature=0.1,
                max_tokens=512,
            )
            return f"Summary:\n{response.content}"
        except Exception as e:
            raise ToolExecutionError(f"Summarization failed: {e}", tool=self.name) from e


# ── Tool: Calculator ───────────────────────────────────────────────────────────

class CalculatorTool(BaseTool):
    """
    Evaluates safe mathematical expressions.
    Input: a mathematical expression string (e.g. '(100 * 0.08) / 12').
    """

    name = "calculate"
    description = (
        "Evaluates a mathematical expression and returns the result. "
        "Use for arithmetic, percentages, conversions. "
        "Input: a valid Python math expression (no imports, no functions beyond basic math ops)."
    )

    # Allowlist of safe tokens
    _SAFE_CHARS = set("0123456789+-*/().% ,eE")

    async def execute(self, tool_input: str) -> str:
        expr = tool_input.strip()
        if not all(c in self._SAFE_CHARS for c in expr):
            return "Invalid expression — only basic arithmetic operators allowed."

        try:
            import math

            # Restricted eval — no builtins
            result = eval(expr, {"__builtins__": {}}, {  # noqa: S307
                "abs": abs, "round": round, "min": min, "max": max,
                "pow": pow, "sqrt": math.sqrt, "log": math.log,
                "pi": math.pi, "e": math.e,
            })
            return f"Result: {result}"
        except Exception as e:
            return f"Calculation error: {e}"


# ── Tool registry ──────────────────────────────────────────────────────────────

class ToolRegistry:
    """Central registry — tools are looked up by name at execution time."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool
        logger.info("Tool registered", tool=tool.name)

    def get(self, name: str) -> BaseTool:
        from app.core.exceptions import ToolNotFoundError

        if name not in self._tools:
            raise ToolNotFoundError(f"Tool '{name}' not registered")
        return self._tools[name]

    def list_tools(self) -> list[dict[str, str]]:
        return [t.to_schema() for t in self._tools.values()]

    def get_tools_prompt(self) -> str:
        """Format tool descriptions for inclusion in the agent's system prompt."""
        lines = ["Available tools:"]
        for tool in self._tools.values():
            lines.append(f"  - {tool.name}: {tool.description}")
        return "\n".join(lines)


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(RetrievalTool())
    registry.register(FileReaderTool())
    registry.register(SummarizerTool())
    registry.register(CalculatorTool())
    return registry


_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = build_default_registry()
    return _registry
