"""
Agent Executor — implements the ReAct (Reasoning + Acting) pattern.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from app.agents.tools import get_tool_registry
from app.core.exceptions import AgentMaxIterationsError, AgentError, ToolExecutionError
from app.core.logging import get_logger, Timer
from app.core.schemas import AgentStep, LLMProvider
from app.services.llm_router import get_llm_router, LLMResponse

logger = get_logger(__name__)


AGENT_SYSTEM_PROMPT = """\
You are a helpful AI research assistant with access to tools.

{tools_section}

You MUST respond with ONLY a valid JSON object. No extra text before or after.

If you need to use a tool:
{{"thought": "your reasoning", "action": "tool_name", "action_input": "input string"}}

If you have enough information to answer:
{{"thought": "your reasoning", "final_answer": "your complete answer"}}

Rules:
- Respond with JSON only, nothing else
- No markdown, no code blocks, no text outside JSON
- Keep responses concise
"""


class AgentExecutor:
    def __init__(self, max_iterations: int = 5) -> None:
        self._router = get_llm_router()
        self._registry = get_tool_registry()
        self._max_iterations = max_iterations

    def _build_system_prompt(self, available_tools: list[str] | None) -> str:
        tools_section = self._registry.get_tools_prompt()
        return AGENT_SYSTEM_PROMPT.format(tools_section=tools_section)

    def _parse_llm_output(self, text: str) -> dict[str, Any]:
        # Strip markdown fences
        stripped = re.sub(r"```(?:json)?\s*|\s*```", "", text.strip())

        # Direct parse
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        # Fix incomplete JSON (Ollama sometimes cuts off)
        try:
            open_count = stripped.count("{")
            close_count = stripped.count("}")
            if open_count > close_count:
                fixed = stripped + "}" * (open_count - close_count)
                return json.loads(fixed)
        except json.JSONDecodeError:
            pass

        # Extract JSON object
        match = re.search(r"\{[\s\S]*\}", stripped)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                try:
                    partial = match.group()
                    open_count = partial.count("{")
                    close_count = partial.count("}")
                    if open_count > close_count:
                        fixed = partial + "}" * (open_count - close_count)
                        return json.loads(fixed)
                except json.JSONDecodeError:
                    pass

        # Extract final_answer directly
        answer_match = re.search(r'"final_answer"\s*:\s*"([^"]*)"', stripped)
        if answer_match:
            return {"thought": "", "final_answer": answer_match.group(1)}

        # Extract action directly
        action_match = re.search(r'"action"\s*:\s*"([^"]*)"', stripped)
        input_match = re.search(r'"action_input"\s*:\s*"([^"]*)"', stripped)
        if action_match and input_match:
            return {
                "thought": "",
                "action": action_match.group(1),
                "action_input": input_match.group(1),
            }

        # Last resort — return raw text as final answer
        return {"thought": "", "final_answer": text.strip()}

    async def run(
        self,
        query: str,
        session_id: str,
        available_tools: list[str] | None = None,
    ) -> tuple[str, list[AgentStep]]:
        system = self._build_system_prompt(available_tools)
        messages: list[dict] = [{"role": "user", "content": query}]
        steps: list[AgentStep] = []

        logger.info(
            "Agent run started",
            session_id=session_id,
            query_preview=query[:100],
        )

        for iteration in range(self._max_iterations):
            logger.info("Agent iteration", step=iteration + 1)
            step_start = time.perf_counter()

            try:
                llm_response: LLMResponse = await self._router.complete(
                    messages=messages,
                    system=system,
                    temperature=0.0,
                    max_tokens=512,
                )
            except Exception as e:
                raise AgentError(
                    f"LLM call failed at iteration {iteration}: {e}"
                ) from e

            raw = llm_response.content
            parsed = self._parse_llm_output(raw)
            thought = parsed.get("thought", "")

            # Final answer path
            if "final_answer" in parsed:
                answer = parsed["final_answer"]
                logger.info(
                    "Agent reached final answer",
                    iterations=iteration + 1,
                    answer_preview=str(answer)[:100],
                )
                return str(answer), steps

            # Tool call path
            tool_name = parsed.get("action", "")
            tool_input = parsed.get("action_input", "")

            if not tool_name:
                return str(thought or raw), steps

            # Execute tool
            tool_start = time.perf_counter()
            try:
                tool = self._registry.get(tool_name)
                observation = await tool.execute(str(tool_input))
            except ToolExecutionError as e:
                observation = f"Tool error: {e.message}"
            except Exception as e:
                observation = f"Error from tool '{tool_name}': {e}"

            tool_latency = (time.perf_counter() - tool_start) * 1000

            logger.info(
                "Tool executed",
                tool=tool_name,
                latency_ms=round(tool_latency, 1),
                output_preview=observation[:150],
            )

            steps.append(AgentStep(
                step_number=iteration + 1,
                tool_name=tool_name,
                tool_input={"input": tool_input},
                tool_output=observation,
                reasoning=thought,
                latency_ms=round(
                    (time.perf_counter() - step_start) * 1000, 1
                ),
            ))

            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"[Tool: {tool_name}]\n"
                    f"Observation: {observation}\n\n"
                    f"Continue."
                ),
            })

            if len(messages) > 20:
                messages = messages[:1] + messages[-10:]

        raise AgentMaxIterationsError(
            f"Agent did not complete within {self._max_iterations} iterations",
            steps=len(steps),
        )