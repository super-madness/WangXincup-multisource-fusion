"""Qwen 控制层。

模型只负责选择已登记的确定性工具参数和处理校验反馈；大规模结果表仍由
``b04_pipeline`` 生成。未注入官方模型环境变量时，使用明确记录的本地安全计划，
方便在开发机上验证其余流程。B 榜/复赛运行时由评测服务注入环境变量。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ALLOWED_VARIANTS = ("full", "fusion", "local")
ALLOWED_POLICIES = ("initial", "balanced", "strict")
ALLOWED_STATE_MODES = ("plain", "context", "weighted", "smoothed")


@dataclass(frozen=True)
class AgentPlan:
    """Only values in this structure can affect the deterministic pipeline."""

    variant: str = "full"
    policy: str = "balanced"
    state_mode: str = "weighted"
    retry_on_validation_error: bool = True
    reason: str = "本地安全默认计划"
    source: str = "fallback"


class QwenAgent:
    """Small, auditable planner using the organizer-provided OpenAI-compatible gateway."""

    def __init__(self, log_path: Path | None = None):
        self.base_url = os.environ.get("LLM_BASE_URL", "").strip().rstrip("/")
        self.api_key = os.environ.get("LLM_API_KEY", "").strip()
        self.model = os.environ.get("LLM_MODEL", "").strip()
        self.use_schema = os.environ.get("LLM_USE_JSON_SCHEMA", "0") == "1"
        self.enable_thinking = os.environ.get("LLM_ENABLE_THINKING", "0") == "1"
        self.required = os.environ.get("LLM_AGENT_REQUIRED", "0") == "1"
        self.timeout = max(1, int(os.environ.get("LLM_TIMEOUT_SECONDS", "120")))
        self.max_attempts = max(1, int(os.environ.get("LLM_MAX_ATTEMPTS", "2")))
        self.log_path = log_path
        self.events: list[dict[str, Any]] = []

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def _event(self, event: str, **fields: Any) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        self.events.append(record)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text(
                json.dumps(self.events, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    @staticmethod
    def _schema() -> dict[str, Any]:
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "variant": {"type": "string", "enum": list(ALLOWED_VARIANTS)},
                "policy": {"type": "string", "enum": list(ALLOWED_POLICIES)},
                "state_mode": {"type": "string", "enum": list(ALLOWED_STATE_MODES)},
                "retry_on_validation_error": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["variant", "policy", "state_mode", "retry_on_validation_error", "reason"],
        }

    @staticmethod
    def _prompt(context: dict[str, Any], validation_error: str | None = None) -> str:
        error = f"\n上一次校验失败信息：{validation_error}\n请选择修复计划。" if validation_error else ""
        return (
            "你是 B04 电磁智能体的计划器。你只能从已登记的确定性工具参数中选择，"
            "不能生成结果 CSV，也不能改写代码。请仅输出 JSON。"
            "variant 可选 full/fusion/local；policy 可选 initial/balanced/strict；"
            "state_mode 可选 plain/context/weighted/smoothed。"
            "优先保证输出覆盖和关联约束，retry_on_validation_error 必须为布尔值。"
            f"\n任务上下文：{json.dumps(context, ensure_ascii=False, separators=(',', ':'))}"
            f"{error}"
        )

    def _call(self, prompt: str) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "你输出可解析的结构化计划。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "stream": False,
        }
        if self.enable_thinking:
            body["enable_thinking"] = True
        if self.use_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "b04_agent_plan", "strict": True, "schema": self._schema()},
            }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]

    @staticmethod
    def _parse(content: str) -> dict[str, Any]:
        content = content.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
        if fenced:
            content = fenced.group(1)
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("模型响应中没有 JSON 对象")
        parsed = json.loads(content[start : end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("模型计划不是 JSON 对象")
        return parsed

    @staticmethod
    def _validate(raw: dict[str, Any]) -> AgentPlan:
        variant = str(raw.get("variant", ""))
        policy = str(raw.get("policy", ""))
        state_mode = str(raw.get("state_mode", ""))
        if variant not in ALLOWED_VARIANTS:
            raise ValueError(f"非法 variant: {variant}")
        if policy not in ALLOWED_POLICIES:
            raise ValueError(f"非法 policy: {policy}")
        if state_mode not in ALLOWED_STATE_MODES:
            raise ValueError(f"非法 state_mode: {state_mode}")
        retry = raw.get("retry_on_validation_error", True)
        if not isinstance(retry, bool):
            raise ValueError("retry_on_validation_error 必须是布尔值")
        return AgentPlan(
            variant=variant,
            policy=policy,
            state_mode=state_mode,
            retry_on_validation_error=retry,
            reason=str(raw.get("reason", "模型计划"))[:500],
            source="qwen",
        )

    def plan(self, context: dict[str, Any]) -> AgentPlan:
        defaults = {
            "variant": context.get("default_variant", "full"),
            "policy": context.get("default_policy", "balanced"),
            "state_mode": context.get("default_state_mode", "weighted"),
        }
        if not self.configured:
            if self.required:
                raise RuntimeError("LLM_AGENT_REQUIRED=1，但官方 LLM 环境变量不完整")
            plan = AgentPlan(**defaults)
            self._event("fallback_plan", plan=asdict(plan), reason="LLM 环境变量未完整注入")
            return plan
        last_error = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                content = self._call(self._prompt(context))
                plan = self._validate(self._parse(content))
                self._event("plan", attempt=attempt, plan=asdict(plan))
                return plan
            except (OSError, urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                self._event("plan_error", attempt=attempt, error=last_error)
        if self.required:
            raise RuntimeError(f"Qwen 计划调用失败：{last_error}")
        plan = AgentPlan(**defaults, reason=f"Qwen 计划失败，使用本地安全计划：{last_error}")
        self._event("fallback_plan", plan=asdict(plan), reason=last_error)
        return plan

    def repair(self, context: dict[str, Any], validation_error: str) -> AgentPlan:
        fallback = AgentPlan(
            variant=context.get("default_variant", "full"),
            policy="initial",
            state_mode="plain",
            reason="校验失败后的本地保守重试",
        )
        if not self.configured:
            plan = fallback
            self._event("fallback_repair", plan=asdict(plan), error=validation_error[:1000])
            return plan
        try:
            content = self._call(self._prompt(context, validation_error))
            plan = self._validate(self._parse(content))
            self._event("repair_plan", plan=asdict(plan), error=validation_error[:1000])
            return plan
        except Exception as exc:  # 失败时由调用方决定是否终止，记录完整原因
            self._event("repair_error", error=str(exc))
            if self.required:
                raise RuntimeError(f"Qwen 修复计划失败：{exc}") from exc
            fallback = AgentPlan(
                variant=context.get("default_variant", "full"),
                policy="initial",
                state_mode="plain",
                reason="修复调用失败后的本地保守重试",
            )
            return fallback

    def finish(self, status: str, **fields: Any) -> None:
        self._event(status, **fields)
