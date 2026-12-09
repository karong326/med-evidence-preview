"""Generate tiny synthetic observations for the offline evaluation CLI."""
import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for generated fixtures')
    directory = parser.parse_args().output
    directory.mkdir(parents=True)
    case = {'id': 'capacity-a', 'query': 'What is the limit in standard mode?',
            'relevant_evidence_keys': ['synthetic:standard'],
            'reference_answer': 'Standard mode allows 5 items.'}
    obs = {'id': case['id'], 'retrieval_depth': 1, 'evidence_keys': ['synthetic:standard'],
           'answer': 'Standard mode allows 5 items. [01-A.1]', 'citation_ids': ['01-A.1'],
           'cited_ids': ['01-A.1'],
           'citation_contexts': {'01-A.1': 'Standard mode allows 5 items.'}}
    for name, row in [('cases', case), ('observations', obs)]:
        (directory / f'{name}.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
