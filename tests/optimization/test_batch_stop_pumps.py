"""Tests for robust batch pump stop with error isolation and status verification."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from bluesky.utils import RunEngineControlException

from xpd_tools.optimization.plans.runtime import _batch_stop_pumps, _unique_devices


class MockPump:
    """Mock pump for testing batch stop operations."""
    
    def __init__(self, name: str, should_fail_dispatch: bool = False, 
                 should_fail_verify: bool = False):
        self.name = name
        self.pump_stop = MagicMock()
        self.infusing = MagicMock()
        self.should_fail_dispatch = should_fail_dispatch
        self.should_fail_verify = should_fail_verify
    
    def __repr__(self):
        return f"MockPump({self.name})"


def test_batch_stop_pumps_all_receive_stop():
    """Verify every pump receives STOP despite group wait.
    
    This tests Root Cause #2: Partial atomicity & error isolation loss.
    Without the fix, one pump failure exits the loop, leaving others undispatched.
    With the fix, all pumps get dispatch attempts before waiting.
    """
    pumps = [MockPump(f"pump_{i}") for i in range(3)]
    
    # Mock Bluesky operations
    with patch('xpd_tools.optimization.plans.runtime.bps') as mock_bps:
        # Set up mock generators (bluesky plan stubs are generators)
        mock_bps.trigger.return_value = iter([])
        mock_bps.wait.return_value = iter([])
        mock_bps.wait_for.return_value = iter([])
        
        # Execute plan (convert to list to consume generator)
        list(_batch_stop_pumps(pumps))
        
        # Verify all pumps received STOP dispatch
        assert mock_bps.trigger.call_count == 3
        dispatch_calls = [call[0][0] for call in mock_bps.trigger.call_args_list]
        assert all(pump.pump_stop == call for pump, call in zip(pumps, dispatch_calls))


def test_batch_stop_pumps_one_fails_others_continue():
    """One pump dispatch raises; others still get STOP.
    
    This directly tests the fix for Root Cause #2.
    """
    pump_ok1 = MockPump("pump_1")
    pump_fail = MockPump("pump_2")
    pump_ok2 = MockPump("pump_3")
    pumps = [pump_ok1, pump_fail, pump_ok2]
    
    with patch('xpd_tools.optimization.plans.runtime.bps') as mock_bps:
        # Second pump raises during dispatch
        trigger_effects = [
            iter([]),  # pump_1 OK
            (lambda *a, **kw: exec('raise Exception("dispatch failed")')),  # pump_2 fails
            iter([]),  # pump_3 should still be attempted
        ]
        mock_bps.trigger.side_effect = [iter([]), Exception("dispatch failed"), iter([])]
        mock_bps.wait.return_value = iter([])
        mock_bps.wait_for.return_value = iter([])
        
        # Execute plan - should not raise yet, collects errors
        with pytest.raises(Exception, match="dispatch failed"):
            list(_batch_stop_pumps(pumps))
        
        # Verify all three pumps were attempted (not just first two)
        assert mock_bps.trigger.call_count == 3


def test_batch_stop_pumps_preserves_stop_abort_precedence():
    """RunEngineControlException re-raised before technical failures.
    
    Verifies that stop/abort commands get precedence when aggregating errors.
    """
    pumps = [MockPump("pump_1"), MockPump("pump_2")]
    
    with patch('xpd_tools.optimization.plans.runtime.bps') as mock_bps:
        mock_bps.trigger.return_value = iter([])
        # First wait() fails with technical error
        mock_bps.wait.side_effect = RuntimeError("comm error")
        # Then verify fails with stop/abort
        mock_bps.wait_for.side_effect = RunEngineControlException("stop requested")
        
        with pytest.raises(RunEngineControlException):
            list(_batch_stop_pumps(pumps))


def test_batch_stop_pumps_verifies_infusing_status():
    """Verify pump.infusing status checked for each pump.
    
    This tests Root Cause #3: Status verification restored.
    Without wait_for(pump.infusing), no way to know if pump actually stopped.
    """
    pumps = [MockPump("pump_1"), MockPump("pump_2")]
    
    with patch('xpd_tools.optimization.plans.runtime.bps') as mock_bps:
        mock_bps.trigger.return_value = iter([])
        mock_bps.wait.return_value = iter([])
        mock_bps.wait_for.return_value = iter([])
        
        list(_batch_stop_pumps(pumps))
        
        # Verify wait_for was called for each pump with correct parameters
        assert mock_bps.wait_for.call_count == 2
        for pump in pumps:
            mock_bps.wait_for.assert_any_call(
                pump.infusing,
                expected_value=False,
                timeout=10
            )


def test_batch_stop_pumps_uses_trigger_not_abs_set():
    """Confirm trigger() used, not abs_set() (Root Cause #1).
    
    The original problematic PR used bps.abs_set(pump.pump_stop, 1),
    which breaks FakePump interface. This verifies we use bps.trigger().
    """
    pumps = [MockPump("pump_1")]
    
    with patch('xpd_tools.optimization.plans.runtime.bps') as mock_bps:
        # If abs_set is called, we'll see it
        mock_bps.abs_set = MagicMock()
        mock_bps.trigger.return_value = iter([])
        mock_bps.wait.return_value = iter([])
        mock_bps.wait_for.return_value = iter([])
        
        list(_batch_stop_pumps(pumps))
        
        # abs_set should NOT have been called
        assert mock_bps.abs_set.call_count == 0
        # trigger should have been called
        assert mock_bps.trigger.call_count == 1


def test_unique_devices_deduplicates():
    """Verify _unique_devices removes duplicates by identity."""
    pump_a = MockPump("pump_a")
    pump_b = MockPump("pump_b")
    pumps = [pump_a, pump_b, pump_a, pump_b]  # Duplicates
    
    unique = _unique_devices(pumps)
    assert len(unique) == 2
    assert unique[0] is pump_a
    assert unique[1] is pump_b


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
