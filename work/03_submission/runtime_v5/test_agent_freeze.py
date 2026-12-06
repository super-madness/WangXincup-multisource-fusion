"""Ensure model orchestration cannot silently change the validated algorithm."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'02_algorithm'))
from agent_runner import run_frozen
from qwen_agent import QwenAgent, AgentPlan


class FrozenAgentTests(unittest.TestCase):
    def setUp(self):
        self.config=dict(variant='full',policy='balanced',state_mode='aligned',fusion_mode='legacy',
                         state_candidate='extended',state_one_weight=3.)
        self.model=dict(config=self.config.copy(),models=(None,None,SimpleNamespace(state_one_weight=3.,feature_mode='extended')))

    def test_fallback_uses_exact_frozen_parameters(self):
        with TemporaryDirectory() as d, patch.dict(os.environ,{},clear=True), \
             patch('agent_runner.joblib.load',return_value=self.model),patch('agent_runner.run') as call:
            run_frozen(Path('a'),Path('b'),Path('model'),self.config,Path(d)/'output',Path(d)/'audit')
            self.assertEqual(call.call_args.kwargs['state_mode'],'aligned')
            self.assertEqual(call.call_args.kwargs['fusion_mode'],'legacy')
            self.assertTrue((Path(d)/'audit/agent_trace.json').exists())

    def test_model_config_mismatch_fails_before_any_tool_call(self):
        self.model['config']['state_one_weight']=5.
        with TemporaryDirectory() as d, patch('agent_runner.joblib.load',return_value=self.model),patch('agent_runner.run') as call:
            with self.assertRaises(ValueError):
                run_frozen(Path('a'),Path('b'),Path('model'),self.config,Path(d),Path(d)/'audit')
            call.assert_not_called()

    def test_disallowed_plan_cannot_revert_to_legacy_state(self):
        with self.assertRaises(ValueError):
            QwenAgent._validate(dict(variant='full',policy='balanced',state_mode='weighted'))

    def test_required_gateway_does_not_silently_fallback(self):
        with patch.dict(os.environ,{'LLM_AGENT_REQUIRED':'1'},clear=True):
            with self.assertRaises(RuntimeError): QwenAgent().plan({})


if __name__=='__main__': unittest.main()
