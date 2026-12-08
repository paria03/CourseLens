"""Repeat the predeclared v3 grounding regressions; makes up to 15 real API calls.

Run from the candidate repository root, supplying a local ignored env file and
an output directory outside the checkout. Credentials/headers are never saved.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    sys.path.insert(0, str(root))
    from qa.answering import HttpProvider, ProviderError, answer_question, describe_configuration
    from qa.record_grounding import build_cases, configured_secrets, load_dotenv, redact
    from qa.query_guidance import record_demo
    from qa.prompts import PROMPT_VERSION

    if PROMPT_VERSION != 'qa-v3-2026-12-08':
        raise SystemExit('Run this plan only against the declared v3 prompt.')
    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise SystemExit('The candidate worktree must be clean before the run.')
    env = load_dotenv(args.env_file)
    if env.get('COURSELENS_LLM_PROVIDER') != 'anthropic' or env.get('COURSELENS_LLM_MODEL') != 'claude-haiku-5-5':
        raise SystemExit('This comparison requires the recorded Anthropic Haiku model configuration.')
    if not env.get('ANTHROPIC_API_KEY', '').strip() or env['ANTHROPIC_API_KEY'].startswith('your-'):
        raise SystemExit('No configured provider key; no requests made.')
    env = dict(env, COURSELENS_LLM_MAX_TOKENS='1500', COURSELENS_LLM_THINKING='disabled', COURSELENS_LLM_TIMEOUT='30')
    secrets = configured_secrets(env)
    output = args.out_dir.resolve()
    if output.is_relative_to(root.resolve()):
        raise SystemExit('Keep outputs outside the clean checkout until testing is complete.')
    output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (output / name).write_text(json.dumps(redact(value, secrets), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    def event(value):
        with (output / 'provider_events.jsonl').open('a', encoding='utf-8') as file:
            file.write(json.dumps(redact(value, secrets), ensure_ascii=False) + '\n')
    def now():
        return datetime.now(timezone.utc).isoformat()
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    plan = {
        'plan': 'Three fresh-context four-turn conversations plus QA02 and QA04 per repetition; 15 planned provider calls; no application retries or extra repetitions.',
        'started_utc': now(), 'git_revision': revision, 'git_dirty': False,
        'python': platform.python_version(), 'configuration': describe_configuration(env),
        'exposure': 'Known regression and control cases; v3 was written after seeing the failures. Not held-out QA accuracy.',
        'runner_sha256': sha(Path(__file__)),
        'input_sha256': {name: sha(root / name) for name in ['data/chunks.csv', 'data/qa_cases.csv', 'qa/evidence_floors.json', 'qa/prompts.py', 'qa/answering.py', 'qa/query_guidance.py', 'app.py']},
    }
    save('plan.json', plan)
    original_complete = HttpProvider.complete
    calls = 0
    stage = ''
    def capture(client, system, user, settings):
        nonlocal calls
        calls += 1
        if calls > 15:
            raise RuntimeError('Predetermined call budget exceeded.')
        number = calls
        payload = json.loads(user[user.index('{'):])
        event({'event': 'request', 'call': number, 'stage': stage, 'utc': now(), 'system_prompt': system, 'payload': payload,
               'settings': {k: v for k, v in settings.items() if k != 'key_env'}})
        print(f'Call {number}/15 started: {stage}', flush=True)
        try:
            reply = original_complete(client, system, user, settings)
        except ProviderError as error:
            event({'event': 'provider_error', 'call': number, 'stage': stage, 'utc': now(), 'error_type': error.kind})
            print(f'Call {number}/15 provider error: {error.kind}', flush=True)
            raise
        event({'event': 'reply', 'call': number, 'stage': stage, 'utc': now(), 'raw_reply': reply})
        print(f'Call {number}/15 returned', flush=True)
        return reply
    cases = {c['case_id']: c for c in build_cases()}
    attempts = []
    with patch.object(HttpProvider, 'complete', capture):
        for repeat in range(1, 4):
            stage = f'conversation_{repeat}'
            record = record_demo('tfidf', 3, answers=True, out_dir=output / stage, env=env)
            record.pop('path', None)
            attempts.append({'kind': stage, 'record': record, 'human_review': None})
            save('attempts.json', attempts)
            print(f'Conversation {repeat} statuses: ' + ', '.join(t.get('answer', {}).get('status', t['status']) for t in record['turns']), flush=True)
            for case_id in ['QA02', 'QA04']:
                stage = f'{case_id}_{repeat}'
                case = cases[case_id]
                response = answer_question(case['question'], case['passages'], env=env, floors={})
                attempts.append({'kind': stage, 'case': case, 'response': response, 'human_review': None})
                save('attempts.json', attempts)
                print(f'{stage}: {response["status"]}', flush=True)
    if calls != 15:
        raise RuntimeError(f'Expected 15 calls, observed {calls}; preserve and investigate the difference.')
    save('execution.json', {'completed_utc': now(), 'calls': calls, 'attempt_groups': len(attempts), 'human_review': 'pending', 'all_attempts_retained': True})
    assert not subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()
    print('Completed all 15 planned calls. Outputs preserved; claim-level review remains pending.', flush=True)


if __name__ == '__main__':
    main()
