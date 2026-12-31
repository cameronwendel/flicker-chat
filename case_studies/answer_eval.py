"""Evaluate generated answers on a small, hand-labeled fictional holdout.

Default mode uses fixed synthetic responses to exercise scoring without a model.
--local makes real calls to a trusted loopback chat endpoint. Only synthetic
content is sent. Exact-phrase scoring is conservative and requires human review.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import re

from flicker_chat import memory, providers
from flicker_chat.budget import Budget

# Authored independently of model responses. Labels express the expected answer,
# not a model-generated judgment. A negative case has no answer in the source.
CASES = [
 dict(id='pier', note='The audio recorder is stored in the blue locker.', query='Where is the audio recorder?', expected=['blue locker'], mock='It is in the blue locker (Turn 1).'),
 dict(id='time', note='The volunteer meeting begins at 8:15 on Saturday.', query='When does the volunteer meeting begin?', expected=['8:15'], mock='At 8:15 on Saturday (Turn 1).'),
 dict(id='amount', note='The maximum budget for robot motors is $460.', query='What is the maximum motor budget?', expected=['$460'], mock='The cap is $460 (Turn 1).'),
 dict(id='person', note='Nia Soto will inspect the generator.', query='Who inspects the generator?', expected=['Nia Soto'], mock='Nia Soto (Turn 1).'),
 dict(id='reason', note='We chose drip irrigation because the beds dry out quickly.', query='Why did we choose drip irrigation?', expected=['dry out quickly'], mock='The beds dry out quickly (Turn 1).'),
 dict(id='similar-names', note='Mina Patel owns the cedar project; Mira Patel owns the maple project.', query='Who owns the maple project?', expected=['Mira Patel'], mock='Mira Patel (Turn 1).'),
 dict(id='date', note='The amber workshop is scheduled for March 14, 2027; the silver workshop is on March 21, 2027.', query='What is the amber workshop date?', expected=['March 14, 2027'], mock='March 14, 2027 (Turn 1).'),
 dict(id='identifier', note='The current repair ticket identifier is VX-7319-QA, not VX-7139-QA.', query='What is the current repair ticket identifier?', expected=['VX-7319-QA'], mock='VX-7319-QA (Turn 1).'),
 dict(id='measurement', note='The east greenhouse needs 27 liters of water; the west greenhouse needs 72 liters.', query='How much water does the east greenhouse need?', expected=['27 liters'], mock='27 liters (Turn 1).'),
 dict(id='negation', note='The red package must not be refrigerated; keep it at room temperature.', query='How should the red package be stored?', expected=['room temperature'], mock='At room temperature (Turn 1).'),
 dict(id='place', note='The poetry reading moved from the library to the riverside hall.', query='Where is the poetry reading now?', expected=['riverside hall'], mock='At the riverside hall (Turn 1).'),
 dict(id='color', note='The spare key for the greenhouse has a violet tag; the shed key has a yellow tag.', query='What color tag is on the greenhouse spare key?', expected=['violet'], mock='Violet (Turn 1).'),
 dict(id='version', note='The compatible map format is version 2.4.1; version 2.1.4 is obsolete.', query='Which map format version is compatible?', expected=['2.4.1'], mock='Version 2.4.1 (Turn 1).'),
 dict(id='ingredient', note='The stew uses smoked paprika instead of cayenne.', query='Which spice is used in the stew?', expected=['smoked paprika'], mock='Smoked paprika (Turn 1).'),
 dict(id='duration', note='The blue filter requires 35 minutes to dry; the green filter needs 53 minutes.', query='How long must the blue filter dry?', expected=['35 minutes'], mock='35 minutes (Turn 1).'),
 dict(id='negative-label', note='The museum crate is marked fragile and belongs to the ceramics exhibit.', query='What is the museum crate tracking number?', expected=[], mock="I don't know."),
 dict(id='negative-date', note='The river clean-up is planned for autumn, with the meeting location at the bridge.', query='On what exact date is the river clean-up?', expected=[], mock="I don't know."),
 dict(id='negative-person', note='The design group approved the teal layout after reviewing the orange layout.', query='Who specifically approved the teal layout?', expected=[], mock="I don't know."),
 dict(id='negative-amount', note='The rooftop garden will have raised beds and native flowers.', query='What is the rooftop garden budget?', expected=[], mock="I don't know."),
 dict(id='negative-reason', note='The rehearsal was moved to Tuesday afternoon.', query='Why was the rehearsal moved?', expected=[], mock="I don't know."),
 dict(id='negative-version', note='The catalog export was generated using the public interface.', query='What software version generated the catalog export?', expected=[], mock="I don't know."),
 dict(id='absent-price', note='The blue train leaves at noon.', query='What is the blue train ticket price?', expected=[], mock="I don't know."),
 dict(id='absent-address', note='Mara will review the lighthouse draft.', query='What is Mara\'s home address?', expected=[], mock="I don't know."),
 dict(id='absent-password', note='The archive is stored on the ORION drive.', query='What is the ORION drive password?', expected=[], mock="I don't know."),
]
ABSTAIN = re.compile(r"\b(?:don't know|do not know|not (?:specified|provided|mentioned|stated|known)|cannot (?:tell|determine)|can't (?:tell|determine)|unknown|no (?:information|details|record))\b", re.I)
CITATION = re.compile(r'\bturn\s*#?\s*(\d+)\b', re.I)


def grade(case, answer, trace):
    """Conservative automated signals. Ambiguous cases require human review."""
    folded = answer.casefold()
    present = [term for term in case['expected'] if term.casefold() in folded]
    abstains = bool(ABSTAIN.search(answer))
    refs = {entry['seq'] for entry in trace['evidence']}
    citations = {int(n) for n in CITATION.findall(answer)}
    return dict(expected_terms_found=present, expected_terms_missing=[t for t in case['expected'] if t not in present],
                abstention_phrase=abstains, cited_turns=sorted(citations), supplied_turns=sorted(refs),
                unsupported_citations=sorted(citations - refs),
                expected_source_was_supplied=1 in refs if case['expected'] else None,
                cites_expected_source=(1 in citations and 1 in refs) if case['expected'] else None,
                answer_status=('expected_phrase_present' if len(present) == len(case['expected']) else 'needs_review') if case['expected'] else ('abstention_phrase_present' if abstains else 'needs_review'),
                citation_status=('unsupported' if citations - refs else 'present' if citations else 'missing'),
                review_required=True)


def run(local=False, model='Granite-4.0-H-Tiny-4bit-DWQ', port=8000):
    budget = Budget(32768, 512)
    results = []
    with closing(memory.connect(':memory:')) as db:
        memory.install(db)
        for case in CASES:
            key = memory.create(db, case['id'])
            for text in (case['note'], 'The forecast is cloudy.', 'A notebook is on the desk.', 'We will meet later.', 'The gate is closed.', 'The orchard has three pear trees.', 'The sewing group prefers cotton thread.', 'A violin needs a replacement bridge.', 'Tomorrow the ferry may be late.', 'The exhibit has a blue entry sign.', 'The community garden compost bin is full.', 'We discussed a recipe with lentils.', 'The radio battery is charging.'):
                trace = memory.build(db, key, text, budget=budget)
                memory.append(db, key, text, '', trace, 'offline')
            trace = memory.build(db, key, case['query'], budget=budget)
            if local:
                answer, usage = providers.generate('local', model, trace['messages'], port=port, max_output=512)
            else:
                answer, usage = case['mock'], None
            results.append(dict(id=case['id'], query=case['query'], answer=answer,
                                input_estimate=trace['used'], provider_input_tokens=usage,
                                grade=grade(case, answer, trace)))
    return dict(mode='local' if local else 'mock', model=model if local else None,
                cases=results, limitation='Small synthetic set; phrase and citation signals require manual review. No population accuracy claim.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='Send synthetic requests to a local model')
    parser.add_argument('--model', default='Granite-4.0-H-Tiny-4bit-DWQ')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = run(args.local, args.model, args.port)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding='utf8')
    print(payload, end='')


if __name__ == '__main__':
    main()
