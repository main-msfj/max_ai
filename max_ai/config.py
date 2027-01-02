"""Global settings for MaxAI.

Every field can be set in the environment or ``.env`` with its uppercase
name, e.g. ``HARNESS_MAX_ITERATIONS=30``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global Settings for Max AI Framework"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # -------- HOST -------------------------------------------------------------
    max_ai_home: Path = Field(default_factory=lambda: Path.home() / ".max_ai")
    default_tokenizer: str = Field(
        default="o200k_base",
        description="tiktoken encoding; a model's tokenizer_base overrides it.",
    )

    # -------- TOOLS ------------------------------------------------------------
    tool_timeout_seconds: float = Field(
        default=360, gt=0, description="Max seconds one bash command may run."
    )
    harness_subagent_seconds: float = Field(
        default=360, gt=0, le=600, validation_alias="HARNESS_SUBAGENT_SECONDS",
        description="How long a subagent started with spawn_agent may work; at most 10 minutes.",
    )
    harness_parallel_subagents: int = Field(
        default=3, ge=1, le=8, validation_alias="HARNESS_PARALLEL_SUBAGENTS",
        description="Subagents of one user that may work at once, in the background too.",
    )

    # -------- HARNESS ----------------------------------------------------------
    harness_max_iterations: int = Field(
        default=50,
        ge=1,
        validation_alias="HARNESS_MAX_ITERATIONS",
        description="Model calls one turn may make, in the loop the harness creates.",
    )
    harness_parallel_tools: int = Field(
        default=8,
        ge=1,
        validation_alias="HARNESS_PARALLEL_TOOLS",
        description="Read-only calls of one reply that may run at once.",
    )
    harness_background_seconds: float = Field(
        default=60,
        gt=0,
        validation_alias="HARNESS_BACKGROUND_SECONDS",
        description="How long a turn waits for an MCP call before it goes on in the background.",
    )
    harness_background_calls: int = Field(
        default=5,
        ge=0,
        validation_alias="HARNESS_BACKGROUND_CALLS",
        description="MCP calls of one user in the background at once; the next one is waited for. 0: none.",
    )
    harness_tool_result_share: float = Field(
        default=0.015,
        gt=0,
        lt=0.5,
        validation_alias="HARNESS_TOOL_RESULT_SHARE",
        description="Share of the model's context window one tool result may take; "
        "a longer one is saved to a file and shown cut.",
    )
    harness_tool_result_line_chars: int = Field(
        default=200,
        ge=40,
        le=2_000,  # read_file shows no more of a line
        validation_alias="HARNESS_TOOL_RESULT_LINE_CHARS",
        description="Longest line in the saved copy of a long tool result.",
    )
    harness_session_compactions: int = Field(
        default=5,
        ge=1,
        validation_alias="HARNESS_SESSION_COMPACTIONS",
        description="Compactions after which a conversation is at its maximum length: "
        "the host takes no new message in it.",
    )
    harness_read_file_lines: int = Field(
        default=250,
        ge=1,
        validation_alias="HARNESS_READ_FILE_LINES",
        description="Lines read_file gives in one call at most.",
    )
    harness_tool_description_max_tokens: int = Field(default=100, ge=1)
    harness_tools_max_tokens: int = Field(
        default=20_000,
        ge=1,
        validation_alias="HARNESS_TOOLS_MAX_TOKENS",
        description="Most all the loaded tools together may take in a request.",
    )
    harness_deferred_tools_min_tokens: int = Field(
        default=5_000,
        ge=0,
        validation_alias="HARNESS_DEFERRED_TOOLS_MIN_TOKENS",
        description="Deferred tools that take less than this together are loaded directly.",
    )
    harness_prompt_min_tokens: int = Field(
        default=2000, ge=0, description="Below this the provider's cache is not used well."
    )
    harness_prompt_max_share: float = Field(
        default=0.10,
        gt=0,
        le=1,
        validation_alias="HARNESS_PROMPT_MAX_SHARE",
        description="Most of the context window the prompt may take.",
    )
    harness_custom_prompt_max_tokens: int = Field(
        default=1500,
        ge=1,
        validation_alias="HARNESS_CUSTOM_PROMPT_MAX_TOKENS",
        description="Most the developer's own prompt layers may take; more belongs in a skill.",
    )
    harness_instructions_max_tokens: int = Field(default=100, ge=1)
    harness_description_max_tokens: int = Field(default=100, ge=1)
    harness_retry_attempts: int = Field(
        default=3,
        ge=1,
        validation_alias="HARNESS_RETRY_ATTEMPTS",
        description="Tries in total for one model call: the first one plus its retries.",
    )
    harness_task_watch_seconds: float = Field(
        default=5,
        gt=0,
        validation_alias="HARNESS_TASK_WATCH_SECONDS",
        description=(
            "The first wait before a host looks at the background tasks; each next "
            "wait is twice as long, up to HARNESS_TASK_WATCH_MAX_SECONDS."
        ),
    )
    harness_task_watch_max_seconds: float = Field(
        default=30,
        gt=0,
        validation_alias="HARNESS_TASK_WATCH_MAX_SECONDS",
        description="The longest wait between two looks at the background tasks.",
    )
    harness_sandbox_seconds: float = Field(
        default=600,
        gt=0,
        validation_alias="HARNESS_SANDBOX_SECONDS",
        description="How long a sandbox lives; no tool may run longer.",
    )
    harness_sandbox_idle_seconds: float = Field(
        default=90,
        gt=0,
        validation_alias="HARNESS_SANDBOX_IDLE_SECONDS",
        description="How long a sandbox stays on after a turn that left nothing running.",
    )
    harness_plan_approval: bool = Field(
        default=True,
        validation_alias="HARNESS_PLAN_APPROVAL",
        description="A plan of the agent waits for the user to accept it before it counts.",
    )
    summary_model: str = Field(
        default="",
        validation_alias="SUMMARY_MODEL",
        description="OpenRouter model that writes the summaries; empty: the agent's own.",
    )
    harness_memory_at_compaction: bool = Field(
        default=True,
        validation_alias="HARNESS_MEMORY_AT_COMPACTION",
        description="When messages leave, what the user said that is worth remembering "
        "is saved to the memory.",
    )
    harness_judge_model: str = Field(
        default="",
        validation_alias="HARNESS_JUDGE_MODEL",
        description="OpenRouter decisions model that judges a call without a rule that would ask, "
        "in the mode auto; empty: no judge, the user is asked.",
    )
    harness_judge_min_safe: float = Field(
        default=0.9,
        ge=0.5,
        le=1,
        validation_alias="HARNESS_JUDGE_MIN_SAFE",
        description="How sure the judge must be to run a command.",
    )
    harness_judge_seconds: float = Field(
        default=3,
        gt=0,
        validation_alias="HARNESS_JUDGE_SECONDS",
        description="Most the judge may take; after it the user is asked.",
    )

    harness_task_max: int = Field(
        default=3,
        ge=1,
        validation_alias="HARNESS_TASK_MAX",
        description="Background tasks one session may have running at once.",
    )
    harness_task_seconds: float = Field(
        default=240,
        ge=1,
        validation_alias="HARNESS_TASK_SECONDS",
        description="How long a background task may run: then it is stopped, or sleeps "
        "with a sandbox that freezes.",
    )
    harness_task_output_chars: int = Field(
        default=100_000,
        ge=1_000,
        validation_alias="HARNESS_TASK_OUTPUT_CHARS",
        description="Most that is kept of what a background task prints.",
    )

    # -------- COMPACTION -------------------------------------------------------
    compaction_summary_max_share: float = Field(
        default=0.10,
        gt=0,
        le=1,
        description="Most of the context window the summary may take; the model is told.",
    )
    compaction_live_message_keep_ratio: float = Field(
        default=0.15, gt=0, lt=1,
        description="Share of the context window the newest messages keep after a compaction.",
    )
    compaction_keep_groups: int = Field(
        default=2, ge=1, description="Last exchanges a compaction never touches."
    )


setting = Settings()
