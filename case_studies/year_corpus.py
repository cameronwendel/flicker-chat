"""Deterministic fictional conversations and separately specified recall questions.

Dates are UTC. Labels identify source turns within each conversation. The runner
should create the correction links through the application ledger and should
index the complete stored user/assistant turns through the normal vector queue.
"""
from datetime import datetime, timedelta, timezone

PROJECTS = [
    ('lighthouse audio', 'lighthouse', 'harbor recording'),
    ('wetland restoration', 'wetland', 'habitat restoration'),
    ('community garden', 'garden', 'community garden'),
    ('museum exhibition', 'museum', 'museum exhibition'),
    ('mountain trail survey', 'trail', 'trail survey'),
    ('school robotics fair', 'robotics', 'robotics fair'),
    ('village oral history', 'history', 'oral history project'),
    ('river water study', 'river', 'river monitoring'),
    ('independent film', 'film', 'independent film shoot'),
    ('library archive', 'library', 'library archive'),
    ('neighborhood workshop', 'workshop', 'neighborhood workshop'),
    ('farmers market', 'market', 'farmers market'),
]
PEOPLE = ['Mira Chen','Elias Reid','Nadia Torres','Owen Bell','Priya Shah','Caleb Moore',
          'June Park','Tomas Green','Leila Grant','Hugo Blake','Rina Cole','Felix Nash']
PLACES = ['east pier','cedar shelter','glass greenhouse','north gallery','ridge cabin','blue classroom',
          'old station','south footbridge','stone courtyard','map room','brick hall','orchard gate']
TOOLS = ['windscreen','soil probe','seed trays','display panels','survey tripod','motor controllers',
         'digital recorder','sample bottles','camera batteries','acid-free folders','wood clamps','weighing scales']
COLORS = ['indigo','amber','jade','copper','silver','crimson','violet','teal','ochre','navy','coral','ivory']


def generate():
    threads, questions = [], []
    origin = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    for i, (name, short, long_name) in enumerate(PROJECTS):
        person, place, tool, color = PEOPLE[i], PLACES[i], TOOLS[i], COLORS[i]
        facts = [
            (f'{person} is coordinating the {long_name}.', f'Who is coordinating the {short} project?'),
            (f'For the {long_name}, meet at the {place}.', f'Where is the meeting point for the {short} work?'),
            (f'The {tool} are stored in the {color} cabinet.', f'Where do we keep the {tool}?'),
            (f'The approved budget for the {short} project is {1200 + i * 137} dollars.', f'How much money was allocated to the {short} project?'),
            (f'Order the {tool} before the spring planning meeting.', f'What equipment must we order before spring planning?'),
            (f'The {short} team meets at {8 + i % 5}:30 in the morning.', f'What time is the {short} team meeting?'),
            (f'The {short} files are filed under project code VELA-{101 + i}.', f'What is the project code for the {short} files?'),
            (f'Our {short} briefing needs a diagram of the {place}.', f'What illustration belongs in the {short} briefing?'),
            (f'The reason for the {short} delay is a late delivery of the {tool}.', f'Why was the {short} schedule delayed?'),
            (f'{person} will review the {short} checklist on Friday.', f'Who reviews the {short} checklist and when?'),
        ]
        turns = []
        # One exchange every 12 days per thread, interleaved across the year.
        for j in range(30):
            date = (origin + timedelta(days=min(364, j * 364 // 29 + i % 5))).isoformat().replace('+00:00', 'Z')
            if j < 20 and j % 2 == 0:
                k = j // 2
                user, query = facts[k]
                label = f'{short}-fact-{k}'
                assistant = [f'I will list {person} as the coordinator.',
                             f'I will put the {place} on the meeting notice.',
                             f'I have noted the {color} cabinet as the storage location.',
                             'I will use that allocation when preparing the spending plan.',
                             f'I will add the {tool} to the purchasing list.',
                             'I will add the morning time to the team calendar.',
                             'I will use that code when filing the project documents.',
                             f'I will include a diagram of the {place}.',
                             'I will explain the delivery issue in the schedule update.',
                             f'I will remind {person} to review the checklist.'][k]
                questions.append(dict(thread=name, query=query, expected_label=label, kind='answerable'))
            elif j == 22:
                label = f'{short}-meeting-correction'
                user = f'Update the meeting point for the {short} work: use the {color} pavilion instead of the {place}.'
                assistant = f'Understood. The updated meeting point is the {color} pavilion.'
                questions.append(dict(thread=name, query=f'Where is the current meeting point for the {short} work?', expected_label=label, kind='correction'))
            else:
                label = f'{short}-filler-{j}'
                user = [f'I am checking the next steps for the {short} project.',
                        f'Please keep the {short} schedule easy for everyone to review.',
                        f'The {short} team can discuss the remaining details at the next meeting.',
                        f'Let us keep a short progress note for the {long_name}.'][j % 4]
                assistant = ['I will keep that in the project notes.', 'That sounds like a sensible next step.',
                             'I can help organize the remaining work.', 'I have noted the update.'][j % 4]
            turns.append(dict(date=date, user=user, assistant=assistant, label=label,
                              replaces=f'{short}-fact-1' if j == 22 else None))
        # The question for the superseded location is replaced by a current-location query.
        questions[:] = [q for q in questions if not (q['thread'] == name and q['expected_label'] == f'{short}-fact-1')]
        for query in (f'What is the {short} project password?', f'How much did the {short} team spend on airline tickets?',
                      f'Who won the chess tournament for the {short} team?', f'What is the recipe for the {short} celebration cake?'):
            questions.append(dict(thread=name, query=query, expected_label=None, kind='unanswerable'))
        threads.append(dict(name=name, turns=turns))
    # One continuous conversation interleaves all projects through the year.
    # The separate project threads remain useful for conversation-isolation checks.
    combined = sorted((dict(turn) for thread in threads for turn in thread['turns']),
                      key=lambda turn: (turn['date'], turn['label']))
    threads.insert(0, dict(name='year-long mixed conversation', turns=combined))
    questions.extend(dict(q, thread='year-long mixed conversation') for q in list(questions))
    return dict(threads=threads, questions=questions)
