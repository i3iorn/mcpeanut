from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from mcpeanut.config import OrchestrationConfig
from mcpeanut.config.orchestration_config import RoleConfig
from mcpeanut.orchestration.models import PlanStep
from mcpeanut.orchestration.step_executor import StepExecutor
from peanut_tools import ToolDefinition, ToolRegistry


def _config_with_roles(*roles: RoleConfig) -> OrchestrationConfig:
    base = OrchestrationConfig()
    return replace(base, roles=roles)


def test_roles_are_declared_in_config_and_verifier_is_optional():
    config = OrchestrationConfig()
    names = [role.name for role in config.roles]
    assert "planner" in names
    assert "tool_matcher" in names
    assert "synthesizer" in names
    assert "verifier" in names

    assert config.role("verifier").enabled is False
    assert "verifier" not in {role.name for role in config.active_roles()}


def test_extra_role_is_supported_by_config_without_new_fields():
    planner = RoleConfig("planner", "", 32768, 1024)
    matcher = RoleConfig("tool_matcher", "", 32768, 512)
    synth = RoleConfig("synthesizer", "", 32768, 4096)
    critic = RoleConfig("critic", "critic-model", 8192, 256)

    config = _config_with_roles(planner, matcher, synth, critic)
    assert config.role("critic").model == "critic-model"
    assert config.role("critic").context_length == 8192
    assert "critic" in {role.name for role in config.active_roles()}


def test_step_executor_role_allowlist_and_shortlist():
    tools = ToolRegistry(
        [
            ToolDefinition(
                name="search_web",
                description="search the web for pages",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="read_file",
                description="read a local file",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="delete_file",
                description="delete a file",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="send_email",
                description="send email",
                input_schema={"type": "object", "properties": {}},
            ),
        ]
    )
    config = replace(
        OrchestrationConfig(),
        matcher_tool_limit=2,
        roles=tuple(
            replace(role, tools=("read_file",))
            if role.name == "tool_matcher"
            else role
            for role in OrchestrationConfig().roles
        ),
    )
    executor = StepExecutor(
        tool_matcher=SimpleNamespace(),
        tools=tools,
        executor=SimpleNamespace(),
        config=config,
    )
    step = PlanStep.from_raw(
        {"id": "1", "description": "read the file"},
        index=0,
    )
    selected = executor._available_tools(step, "please read_file now")
    assert [tool.name for tool in selected] == ["read_file"]


def test_step_executor_shortlist_ranks_relevant_tools():
    tools = ToolRegistry(
        [
            ToolDefinition(
                name="weather_lookup",
                description="get the current weather forecast",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="calendar_list",
                description="list calendar events",
                input_schema={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="email_send",
                description="send an email message",
                input_schema={"type": "object", "properties": {}},
            ),
        ]
    )
    config = replace(OrchestrationConfig(), matcher_tool_limit=1)
    executor = StepExecutor(
        tool_matcher=SimpleNamespace(),
        tools=tools,
        executor=SimpleNamespace(),
        config=config,
    )
    step = PlanStep.from_raw(
        {"id": "1", "description": "check the weather forecast"},
        index=0,
    )
    selected = executor._available_tools(step, "what is the weather?")
    assert [tool.name for tool in selected] == ["weather_lookup"]
