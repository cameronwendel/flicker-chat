"""Report corpus structure and simple leakage warnings, without judging semantic truth."""
from collections import Counter
import json
from .hermes_corpus import generate


def main():
    corpus = generate()
    threads = {item['name']: item for item in corpus['threads']}
    texts = Counter((' '.join(turn['user'].casefold().split()),
                     ' '.join(turn['assistant'].casefold().split()))
                    for thread in corpus['threads'] for turn in thread['turns'])
    negative_query_literal_in_thread = []
    for item in corpus['questions']:
        if item.get('expected_label') is not None:
            continue
        needle = ' '.join(item['query'].casefold().split())
        haystack = ' '.join(' '.join((turn['user'] + ' ' + turn['assistant']).casefold().split())
                            for turn in threads[item['thread']]['turns'])
        if needle and needle in haystack:
            negative_query_literal_in_thread.append(dict(thread=item['thread'], query=item['query']))
    summary = dict(
        threads=len(threads), turns=sum(len(t['turns']) for t in threads.values()),
        questions=len(corpus['questions']),
        split_counts=dict(Counter(q['split'] for q in corpus['questions'])),
        kind_counts=dict(Counter(q['kind'] for q in corpus['questions'])),
        corrections=sum(bool(t.get('replaces')) for th in threads.values() for t in th['turns']),
        duplicate_turn_pairs=sum(count - 1 for count in texts.values() if count > 1),
        negative_query_literal_in_thread=negative_query_literal_in_thread,
        limitation='Literal checks cannot establish that an answer is absent or detect semantic leakage. Human review is required.'
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
