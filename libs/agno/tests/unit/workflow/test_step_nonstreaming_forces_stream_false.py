"""A non-streaming workflow run must force its step executors to run non-streamed.

Regression tests for issue #12429: ``Step.execute``/``Step.aexecute`` called
``Agent.run``/``Team.arun`` without ``stream=``, so an executor built with
``stream=True`` fell back to its own streaming mode and returned a generator
instead of a run output. Every attempt then failed and the step was skipped.
"""

import asyncio
from typing import Any

import pytest

from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.run.team import TeamRunOutput
from agno.team import Team
from agno.workflow.step import Step
from agno.workflow.workflow import Workflow


def _spy_agent(captured: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Observe the stream flag the step passes to the agent, without a model."""

    def spy_run(self_agent, *args, **kwargs):
        captured.append(kwargs.get("stream"))
        if kwargs.get("stream", True):
            return iter([RunOutput(run_id="agent-run-id", content="streamed")])
        return RunOutput(run_id="agent-run-id", content="Hello from the model")

    async def spy_arun(self_agent, *args, **kwargs):
        captured.append(kwargs.get("stream"))
        if kwargs.get("stream", True):

            async def stream_output():
                yield RunOutput(run_id="agent-run-id", content="streamed")

            return stream_output()
        return RunOutput(run_id="agent-run-id", content="Hello from the model")

    monkeypatch.setattr(Agent, "run", spy_run)
    monkeypatch.setattr(Agent, "arun", spy_arun)


def _spy_team(captured: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Observe the stream flag the step passes to the team, without a model."""

    def spy_run(self_team, *args, **kwargs):
        captured.append(kwargs.get("stream"))
        if kwargs.get("stream", True):
            return iter([TeamRunOutput(run_id="team-run-id", content="streamed")])
        return TeamRunOutput(run_id="team-run-id", content="Hello from the model")

    async def spy_arun(self_team, *args, **kwargs):
        captured.append(kwargs.get("stream"))
        if kwargs.get("stream", True):

            async def stream_output():
                yield TeamRunOutput(run_id="team-run-id", content="streamed")

            return stream_output()
        return TeamRunOutput(run_id="team-run-id", content="Hello from the model")

    monkeypatch.setattr(Team, "run", spy_run)
    monkeypatch.setattr(Team, "arun", spy_arun)


class TestNonStreamingStepForcesStreamFalse:
    def test_agent_step_runs_non_streamed_on_sync_run(self, monkeypatch):
        """A stream=True agent still returns its answer on a plain workflow.run()."""
        captured: list[Any] = []
        _spy_agent(captured, monkeypatch)

        workflow = Workflow(name="wf", steps=[Step(name="write", agent=Agent(name="writer", stream=True))])
        result = workflow.run(input="Say hi")

        assert captured == [False]
        assert result.step_results[0].success is True
        assert result.step_results[0].content == "Hello from the model"

    def test_agent_step_runs_non_streamed_on_async_arun(self, monkeypatch):
        """A stream=True agent still returns its answer on a plain workflow.arun()."""
        captured: list[Any] = []
        _spy_agent(captured, monkeypatch)

        workflow = Workflow(name="wf", steps=[Step(name="write", agent=Agent(name="writer", stream=True))])
        result = asyncio.run(workflow.arun(input="Say hi"))

        assert captured == [False]
        assert result.step_results[0].success is True
        assert result.step_results[0].content == "Hello from the model"

    def test_team_step_runs_non_streamed_on_sync_run(self, monkeypatch):
        """A stream=True team still returns its answer on a plain workflow.run()."""
        captured: list[Any] = []
        _spy_team(captured, monkeypatch)

        workflow = Workflow(
            name="wf",
            steps=[Step(name="write", team=Team(name="writers", members=[Agent(name="writer")], stream=True))],
        )
        result = workflow.run(input="Say hi")

        assert captured == [False]
        assert result.step_results[0].success is True
        assert result.step_results[0].content == "Hello from the model"

    def test_team_step_runs_non_streamed_on_async_arun(self, monkeypatch):
        """A stream=True team still returns its answer on a plain workflow.arun()."""
        captured: list[Any] = []
        _spy_team(captured, monkeypatch)

        workflow = Workflow(
            name="wf",
            steps=[Step(name="write", team=Team(name="writers", members=[Agent(name="writer")], stream=True))],
        )
        result = asyncio.run(workflow.arun(input="Say hi"))

        assert captured == [False]
        assert result.step_results[0].success is True
        assert result.step_results[0].content == "Hello from the model"

    def test_step_kwargs_do_not_set_stream(self):
        """Document the contract the fix relies on: no other step kwarg sets stream."""
        from agno.workflow.step import _harness_step_kwargs
        from agno.workflow.workflow import WorkflowRunOutput

        agent = Agent(name="writer", stream=True)
        assert _harness_step_kwargs(agent, WorkflowRunOutput(run_id="r1", workflow_id="wf-1")) == {}
