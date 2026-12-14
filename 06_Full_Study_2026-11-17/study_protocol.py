"""Shared preflight for generation, fixture verification, and blinded rating."""

from hashlib import sha256 as digest_bytes
import json
from pathlib import Path
import sys


STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parent
PROJECT = ROOT / 'handoff_2026-10-28' / 'AgentPV_Project_2026-10-28'
FIXTURES = STUDY / 'frozen_fixtures'
BUDGET_PATH = STUDY / 'full_study_generation_budget.json'
LOCK_PATH = STUDY / 'BUDGET_SHA256.txt'
sys.path.insert(0, str(PROJECT))


def sha256(content):
    return digest_bytes(content).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def verify_prompt_templates(prompt_lock):
    from scripts.phase2_formal_pilot import CONDITIONS, _prompt

    class TemplateSnapshot:
        allowed_evidence_ids = ['{{ALLOWED_EVIDENCE_ID}}']

        def to_dict(self):
            return {'{{EVIDENCE_SNAPSHOT}}': True}

    for condition in CONDITIONS:
        prompt = _prompt(TemplateSnapshot(), condition)
        template = prompt.replace('{"{{EVIDENCE_SNAPSHOT}}":true}', '{{EVIDENCE_SNAPSHOT_JSON}}').replace(
            '["{{ALLOWED_EVIDENCE_ID}}"]', '{{ALLOWED_EVIDENCE_IDS_JSON}}')
        if template != prompt_lock['user_prompt_templates'][condition]:
            raise ValueError(f'Archived v4 prompt template changed: {condition}')


def require_budget():
    raw = BUDGET_PATH.read_bytes()
    budget_hash = sha256(raw)
    if LOCK_PATH.read_text(encoding='utf-8').split() != [budget_hash, BUDGET_PATH.name]:
        raise ValueError('Formal generation budget differs from its locked SHA-256')
    budget = json.loads(raw)
    prompt_path = (STUDY / budget['prompt_lock_file']).resolve()
    if sha256(prompt_path.read_bytes()) != budget['prompt_sha256']:
        raise ValueError('v4 prompt lock differs from the formal budget')
    prompt_lock = read_json(prompt_path)
    runner = PROJECT / 'scripts' / 'phase2_formal_pilot.py'
    if sha256(runner.read_bytes()) != prompt_lock['historical_runner_sha256']:
        raise ValueError('Archived v4 runner differs from the prompt lock')
    if sha256((STUDY / budget['approval_file']).read_bytes()) != budget['approval_sha256']:
        raise ValueError('Professor approval record differs from the formal budget')
    verify_prompt_templates(prompt_lock)
    return budget, budget_hash
