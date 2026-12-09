"""Replay saved V11 evidence selections through the context fix. No API calls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    sys.path.insert(0, str(root))
    from qa.evidence_answer import build_evidence_answer

    if subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise SystemExit('Use a clean committed checkout.')
    output = args.out_dir.resolve()
    if output.is_relative_to(root.resolve()):
        raise SystemExit('Keep replay outputs outside the checkout.')
    output.mkdir(parents=True, exist_ok=False)
    original = root / 'qa/runs/v11_regression_20261208'
    manifest = json.loads((original / 'artifact_sha256.json').read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((original / name).read_bytes()).hexdigest() == digest
    events = [json.loads(line) for line in (original / 'provider_events.jsonl').read_text().splitlines()]
    selections = []
    requests = {}
    for event in events:
        if event['event'] == 'request':
            requests[event['call']] = event
        elif event['event'] == 'reply' and requests[event['call']]['kind'] == 'evidence_selection':
            selections.append((requests[event['call']], json.loads(event['raw_reply'])))
    old_cases = json.loads((original / 'initial_review.json').read_text())['cases']
    results = []
    index = 0
    full_passages = 0
    with patch('urllib.request.urlopen', side_effect=AssertionError('Network is forbidden for this replay')):
        for number, old in enumerate(old_cases, 1):
            response = dict(old['response'])
            if response['status'] == 'answered':
                request, selection = selections[index]
                index += 1
                passages = request['payload']['passages']
                answer, source_ids = build_evidence_answer(selection, passages)
                assert source_ids == [s['chunk_id'] for s in response['sources']]
                by_id = {p['chunk_id']: p for p in passages}
                for chunk_id in source_ids:
                    assert answer.count('“' + by_id[chunk_id]['text'] + '”') == 1
                    full_passages += 1
                response['answer'] = answer
                if number in (1, 7, 18):
                    assert by_id['L04_p13']['text'] in answer
                    assert "In the slide's Laplace-smoothed Naive Bayes example" in answer
                    assert 'not treated as a validated general Naive Bayes estimator' in answer
                if old['scenario'].startswith('QA02'):
                    assert '= 0.35' in answer
                if old['scenario'] == 'replay_classifier_break':
                    assert 'break' not in answer.lower()
                if old['scenario'] == 'replay_zero_probability':
                    assert 'zero' not in answer.lower()
            else:
                assert response['status'] == 'insufficient_evidence'
            results.append({'scenario_number': number, 'scenario': old['scenario'], 'response': response,
                            'independent_semantic_review': None})
    assert index == 15 and len(results) == 18
    summary = {'mode': 'Offline renderer replay of saved V11 selections, not new model outputs.',
               'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
               'provider_calls': 0, 'scenarios': 18, 'answered': 15, 'refusals': 3,
               'flagged_contexts_preserved': '3/3', 'full_passages_preserved': full_passages,
               'formula_results_unchanged': '3/3 = 0.35', 'original_artifact_hashes_verified': len(manifest),
               'renderer_sha256': hashlib.sha256((root / 'qa/evidence_answer.py').read_bytes()).hexdigest(),
               'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'independent_semantic_review': 'Pending re-review; do not relabel the original V11 assessment.'}
    (output / 'results.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
