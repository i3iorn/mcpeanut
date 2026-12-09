"""Tests for the runtime layer: model profiles, inference lock, and scheduler.

These tests validate the core components that enable reliable local model execution
within the resource constraints of the target hardware.
"""

import asyncio

import pytest
import pytest_asyncio

from mcpeanut.runtime.inference_lock import InferenceLock
from mcpeanut.runtime.model_profiles import MODEL_PROFILES, get_profile
from mcpeanut.runtime.scheduler import InferenceRequest, InferencePriority, INFERENCE_SCHEDULER


@pytest_asyncio.fixture(autouse=True)
async def _cleanup_scheduler():
    yield
    await INFERENCE_SCHEDULER.stop(drain=False)
    INFERENCE_SCHEDULER.clear_results()


@pytest.fixture
def model_profile():
    return get_profile("qwen3.8")  # should be the default profile


def test_model_profile_exists():
    profile = get_profile("qwen3.8")
    assert profile is not None
    assert profile.name == "qwen3.8"
    assert profile.context_length == 8192
    assert profile.max_output_tokens == 2048


def test_model_profile_unknown():
    assert get_profile("nonexistent") is None


def test_model_profile_immutable():
    profile = MODEL_PROFILES["qwen3.8"]
    # Frozen dataclass should prevent modification
    with pytest.raises(AttributeError):
        profile.name = "changed"  # type: ignore


def test_inference_lock_stats():
    lock = InferenceLock()
    stats = lock.stats()
    # stats is a LockStats dataclass, not a dict
    assert hasattr(stats, "total_acquisitions")
    assert hasattr(stats, "total_wait_time_sec")
    assert lock.is_locked() is False
    assert stats.total_acquisitions == 0


@pytest.mark.asyncio
async def test_inference_lock_acquire_release():
    lock = InferenceLock()
    async with lock.acquire("test-role") as token:
        assert lock.is_locked() is True
        assert lock.stats().current_holder == token
    assert lock.is_locked() is False


@pytest.mark.asyncio
async def test_scheduler_submit_and_run():
    # Mock the coro_factory to return a simple awaitable
    async def mock_coro():
        await asyncio.sleep(0.01)  # simulate work
        return "mock-result"

    request = InferenceRequest(
        role="test",
        coro_factory=mock_coro,
        priority=InferencePriority.HIGH,
    )
    
    # Submit and wait for result
    result = await INFERENCE_SCHEDULER.submit(request)
    
    assert result is not None
    assert result.success is True
    assert result.result == "mock-result"
    assert result.duration_sec > 0
    assert result.started_at > 0
    assert result.completed_at > result.started_at


@pytest.mark.asyncio
async def test_inference_request_priority_ordering():
    """Test that higher priority requests are dequeued first."""
    execution_order: list[str] = []
    
    async def track(role: str):
        execution_order.append(role)
        return role
    
    # Submit in reverse priority order WITHOUT waiting, so they all queue together.
    # Priority ordering only applies when multiple requests are queued simultaneously.
    low = InferenceRequest(role="low", coro_factory=lambda: track("low"), priority=InferencePriority.BACKGROUND)
    normal = InferenceRequest(role="normal", coro_factory=lambda: track("normal"), priority=InferencePriority.NORMAL)
    high = InferenceRequest(role="high", coro_factory=lambda: track("high"), priority=InferencePriority.HIGH)
    
    # Submit all at once - they'll all go into the priority queue
    await INFERENCE_SCHEDULER.submit(low, wait=False)
    await INFERENCE_SCHEDULER.submit(normal, wait=False)
    await INFERENCE_SCHEDULER.submit(high, wait=False)
    
    # Allow worker to process all queued requests
    await asyncio.sleep(0.5)
    
    # High priority should execute first
    assert execution_order[0] == "high"
    assert execution_order[1] == "normal"
    assert execution_order[2] == "low"


def test_inference_request_frozen():
    request = InferenceRequest(
        role="test",
        coro_factory=lambda: None,
        priority=InferencePriority.CRITICAL,
    )
    # Frozen dataclass should prevent modification via normal assignment
    with pytest.raises(AttributeError):
        request.role = "changed"  # type: ignore


@pytest.mark.asyncio
async def test_scheduler_stats():
    stats = INFERENCE_SCHEDULER.stats()
    assert "submitted" in stats
    assert "completed" in stats
    assert "failed" in stats
    assert "queue_size" in stats
    assert stats["queue_size"] >= 0


@pytest.mark.asyncio
async def test_scheduler_stop_drain():
    await INFERENCE_SCHEDULER.stop(drain=True)
    assert INFERENCE_SCHEDULER._worker_task is None


@pytest.mark.asyncio
async def test_scheduler_restart():
    # Start the scheduler again
    await INFERENCE_SCHEDULER.start()
    assert INFERENCE_SCHEDULER._worker_task is not None
    await INFERENCE_SCHEDULER.stop(drain=True)