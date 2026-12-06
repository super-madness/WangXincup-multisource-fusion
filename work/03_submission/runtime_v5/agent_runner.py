"""Constrained Qwen orchestration around the frozen, validated algorithm."""
from dataclasses import asdict
import subprocess
import joblib
from qwen_agent import QwenAgent
from run_iteration import run


def run_frozen(input_a, input_b, model_path, config, out, evidence_dir, context=None):
    stored = joblib.load(model_path)
    fields = ('variant','policy','state_mode','fusion_mode','state_candidate','state_one_weight')
    if any(stored['config'][k] != config[k] for k in fields):
        raise ValueError('冻结配置与模型内置配置不一致，拒绝产生混合版本结果。')
    state = stored['models'][2]
    if state.state_one_weight != config['state_one_weight'] or state.feature_mode != config['state_candidate']:
        raise ValueError('状态模型与冻结配置不一致。')
    del stored, state
    evidence_dir.mkdir(parents=True,exist_ok=True)
    agent = QwenAgent(evidence_dir/'agent_trace.json')
    context = {**(context or {}), 'default_variant':config['variant'],
               'default_policy':config['policy'],'default_state_mode':config['state_mode'],
               'frozen_config':config, 'input_a':str(input_a),'input_b':str(input_b),
               'workflow':['read_observations','group_and_fuse','classify_state','write_csv','validate_all_rows'],
               'algorithm_changes_allowed':False}
    plan=agent.plan(context)
    maximum=2 if plan.retry_on_validation_error else 1
    for attempt in range(1,maximum+1):
        if (plan.variant,plan.policy,plan.state_mode) != (config['variant'],config['policy'],config['state_mode']):
            raise ValueError('智能体计划偏离冻结算法。')
        agent.finish('tools_started',attempt=attempt,plan=asdict(plan),fusion_mode=config['fusion_mode'])
        try:
            run(input_a,input_b,model_path,out,variant=config['variant'],policy=config['policy'],
                state_mode=config['state_mode'],fusion_mode=config['fusion_mode'],
                evidence_dir=evidence_dir,filename_style='platform')
            agent.finish('completed',attempt=attempt,plan=asdict(plan))
            return
        except subprocess.CalledProcessError as exc:
            error=(exc.stdout or '')+(exc.stderr or '') or str(exc)
            agent.finish('validation_failed',attempt=attempt,error=error[:4000])
            if attempt==maximum:
                raise
            plan=agent.repair(context,error)
        except Exception as exc:
            agent.finish('failed',attempt=attempt,error=str(exc))
            raise
