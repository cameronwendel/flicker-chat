"""Deterministic fictional archive for retrieval evaluation, never user data.

Calibration and holdout use disjoint scenario and question families. The
long-running conversations are separate, so no factual source is duplicated.
"""
from datetime import datetime, timedelta, timezone

# Each family is intentionally authored separately, including its question and
# an exact answer span. Values are fictional and the conversation text is the
# only source of truth. Repeated domains vary in wording and distractors.
CAL = [
 ('The {tag} survey boat leaves from the {place} at 6:40 a.m.', 'Which departure point did we pick for the {tag} boat?', '{place}'),
 ('For {tag}, ask {person} to review the access plan before Monday.', 'Who is checking the access plan for {tag}?', '{person}'),
 ('I capped the {tag} equipment allowance at ${amount}.', 'What is the equipment ceiling for {tag}?', '${amount}'),
 ('The fragile {tag} samples belong in the {color} cooler.', 'Where should we put the fragile {tag} samples?', '{color} cooler'),
 ('We pushed {tag} to Friday because the permits arrived late.', 'Why was {tag} moved to Friday?', 'permits arrived late'),
 ('The approved {tag} tracking code is ARC-{code}.', 'What tracking identifier did we approve for {tag}?', 'ARC-{code}'),
 ('The notes for {tag} should go to the {place} desk, not to the director.', 'Where should the {tag} notes be sent?', '{place} desk'),
 ('The {tag} rehearsal starts at 3:15 p.m. after the lunch break.', 'When does the {tag} rehearsal begin?', '3:15 p.m.'),
]
HOLD = [
 ('Please label the {tag} backup drive with the word {color}.', 'What word belongs on the spare drive for {tag}?', '{color}'),
 ('When {tag} closes, the exhibit panels must be collected by {person}.', 'Who is responsible for collecting the {tag} exhibit panels?', '{person}'),
 ('Our agreement for {tag} rules out drone footage entirely.', 'What kind of footage is forbidden for {tag}?', 'drone footage'),
 ('For {tag} the deadline is September 18; the delivery goes to {place}.', 'On what date is the {tag} deadline?', 'September 18'),
 ('The reason I chose paper forms for {tag} was unreliable reception indoors.', 'What made us choose paper forms for {tag}?', 'unreliable reception indoors'),
 ('Only the {color} entrance will be open during the {tag} event.', 'Which entrance is available during {tag}?', '{color} entrance'),
 ('The {tag} team settled on {amount} printed copies for the first run.', 'How many copies were ordered for the first {tag} run?', '{amount}'),
 ('If the {tag} display breaks, call the {place} repair desk first.', 'Where do we call first about a broken {tag} display?', '{place} repair desk'),
]
# Additional family-specific scenarios. No scenario form appears in both splits.
CAL_EXTRA = [
 ('At {tag}, the map is folded inside the {color} folder.', 'Where is the {tag} map?', '{color} folder'),
 ('Our {tag} guide will wear a {color} jacket.', 'What color jacket will the {tag} guide wear?', '{color}'),
 ('The {tag} meeting has been limited to {amount} people.', 'How many people may attend the {tag} meeting?', '{amount}'),
 ('For the {tag} website use the title {place} notes.', 'What title was chosen for the {tag} website?', '{place} notes'),
 ('I left the {tag} microphone with {person}.', 'Who has the {tag} microphone?', '{person}'),
 ('The {tag} workshop begins at 9:20.', 'When will the {tag} workshop start?', '9:20'),
 ('Charge {tag} expenses to account K-{code}.', 'Which account covers {tag} expenses?', 'K-{code}'),
 ('The {tag} team will travel by ferry.', 'How will the {tag} team travel?', 'ferry'),
 ('Move the {tag} supplies to the {place} before sunset.', 'Where must the {tag} supplies be moved?', '{place}'),
 ('{person} is the emergency contact for {tag}.', 'Who is the {tag} emergency contact?', '{person}'),
 ('Please use recycled paper for {tag} invitations.', 'Which material should the {tag} invitations use?', 'recycled paper'),
 ('Our {tag} recording needs eight seconds of silence.', 'How long is the silence in the {tag} recording?', 'eight seconds'),
 ('The {tag} permit was issued on March 7.', 'When was the {tag} permit issued?', 'March 7'),
 ('The {tag} package weighs eleven kilograms.', 'What is the weight of the {tag} package?', 'eleven kilograms'),
 ('Hold the {tag} review at the {place}.', 'Where is the {tag} review scheduled?', '{place}'),
 ('We need a {color} ribbon to mark {tag} equipment.', 'How will {tag} equipment be marked?', '{color} ribbon'),
 ('The deadline for {tag} orders is April 14.', 'What is the {tag} order deadline?', 'April 14'),
 ('The {tag} sample temperature should remain at four degrees.', 'What temperature should the {tag} sample stay at?', 'four degrees'),
 ('The {tag} estimate excludes shipping.', 'What cost does the {tag} estimate exclude?', 'shipping'),
 ('Invite {person} to lead the {tag} session.', 'Who should lead the {tag} session?', '{person}'),
 ('The {tag} announcement goes out on Tuesday.', 'Which day will the {tag} announcement be released?', 'Tuesday'),
 ('The access key for {tag} is kept at the {place}.', 'Where is the {tag} access key stored?', '{place}'),
 ('Make the {tag} backdrop {color}.', 'What color is the {tag} backdrop?', '{color}'),
 ('The {tag} budget reserves {amount} dollars for printing.', 'How much is reserved for {tag} printing?', '{amount}'),
]
HOLD_EXTRA = [
 ('A single bell will mark the end of the {tag} ceremony.', 'What signals that the {tag} ceremony has ended?', 'single bell'),
 ('During {tag}, photographs require verbal consent first.', 'What must happen before taking photographs at {tag}?', 'verbal consent'),
 ('The preferred subtitle for {tag} is Beyond the Footbridge.', 'Which subtitle did we settle on for {tag}?', 'Beyond the Footbridge'),
 ('A leak under the sink delayed {tag} preparations.', 'What caused the preparation delay for {tag}?', 'leak under the sink'),
 ('Instead of hiring a van, the {tag} crew will borrow bicycles.', 'What transport will the {tag} crew borrow?', 'bicycles'),
 ('The interview for {tag} should run no longer than twelve minutes.', 'What is the time limit for the {tag} interview?', 'twelve minutes'),
 ('At {tag}, the accessibility ramp faces the {place}.', 'Where does the {tag} accessibility ramp face?', '{place}'),
 ('We agreed {tag} volunteers receive lunch vouchers.', 'What do volunteers receive at {tag}?', 'lunch vouchers'),
 ('Our {tag} backup plan is to switch to an indoor venue.', 'What is the contingency plan for {tag}?', 'indoor venue'),
 ('The final {tag} proofs go to {person} for sign-off.', 'Who signs off the final {tag} proofs?', '{person}'),
 ('The {tag} roster has an upper bound of {amount} participants.', 'How many participants can join the {tag} roster?', '{amount}'),
 ('Keep the original {tag} negatives in a dry cabinet.', 'Where do the original {tag} negatives belong?', 'dry cabinet'),
 ('The best date for the {tag} public preview is October 9.', 'When is the public preview of {tag}?', 'October 9'),
 ('No nuts should be served at the {tag} reception.', 'Which ingredient must be avoided at the {tag} reception?', 'nuts'),
 ('The {tag} sound check needs exactly two microphones.', 'How many microphones are needed for the {tag} sound check?', 'two'),
 ('The {tag} poster should use the typeface Garamond.', 'Which font was specified for the {tag} poster?', 'Garamond'),
 ('A locked cabinet at the {place} holds the {tag} batteries.', 'Where are the batteries for {tag}?', '{place}'),
 ('We selected the {color} route for the {tag} walk.', 'Which route was selected for the {tag} walk?', '{color}'),
 ('The {tag} newsletter goes out monthly.', 'How often is the {tag} newsletter sent?', 'monthly'),
 ('For {tag}, the projected electricity use is {amount} kilowatt-hours.', 'What is the estimated electricity use for {tag}?', '{amount}'),
 ('A flat tire is why the {tag} shipment arrived late.', 'Why was the {tag} shipment late?', 'flat tire'),
 ('The {tag} contact number ends in {code}.', 'What digits end the {tag} contact number?', '{code}'),
 ('After the {tag} event, return the borrowed tables to {person}.', 'Who gets the borrowed tables back after {tag}?', '{person}'),
 ('The {tag} report must contain a soil map.', 'What map is required in the {tag} report?', 'soil map'),
]
CAL += CAL_EXTRA
HOLD += HOLD_EXTRA

PEOPLE = ['Amara Bell','Diego Tran','Mina Patel','Nora Liu','Elliot James','June Rivera','Ari Moss','Sana Wood','Luca Voss','Zara Green','Inez Park','Nikhil Cole']
PLACES = ['east dock','cedar hall','north gallery','canal office','map room','orchard gate','stone courtyard','station annex','glass studio','ridge shelter','river lab','harbor booth']
COLORS = ['indigo','amber','jade','copper','silver','crimson','violet','teal','ochre','navy','coral','ivory']
FILLERS = [
 ('Can we keep the next update short? The team is juggling a lot this week.', 'Yes, I will keep it concise.'),
 ('There was some rain this morning, but the afternoon looks clearer.', 'That should help with the outdoor work.'),
 ('I have another call later. Remind me to check the list when I get back.', 'I can help review the list when you return.'),
 ('No new decision on timing yet. Let us see what the others say.', 'I will leave the timing open.'),
 ('A small snag: one of the boxes is heavier than expected.', 'We can plan for an extra person to carry it.'),
 ('I like the second draft. The opening is calmer and easier to follow.', 'I will keep that preference in mind.'),
 ('Would a checklist help us avoid overlooking small details?', 'Yes, a short checklist could help.'),
 ('The weather shifted again. Nothing needs to change today though.', 'Understood, we will keep the current plan.'),
 ('Let us leave some room in the schedule for cleanup.', 'I will account for cleanup time.'),
 ('The group had a productive discussion and wants to revisit it next week.', 'That sounds like a useful follow-up.'),
 ('I found an old notebook in the storage room. It is not part of this project.', 'I will keep it separate from the current notes.'),
 ('Please make the headings consistent across those draft documents.', 'I can align the headings.'),
]


def generate():
    threads, questions = [], []
    origin = datetime(2024, 1, 1, 12, tzinfo=timezone.utc)
    for split, families in [('calibration', CAL), ('holdout', HOLD)]:
        for i in range(12):
            tag = ('Cedar' if split == 'calibration' else 'Willow') + f'-{i+1:02d}'
            fmt = dict(tag=tag, person=PEOPLE[i], place=PLACES[i], color=COLORS[i], amount=210+i*17, code=301+i)
            name = f'{split} {tag}'; turns = []
            for j in range(160):
                date = (origin + timedelta(days=j*3, minutes=i*7)).isoformat().replace('+00:00','Z')
                if j < 128 and j % 4 == 0:
                    k = j // 4
                    fact, query, answer = families[k]
                    text = fact.format(**fmt); label = f'{tag}-fact-{k}'
                    assistant = ['Got it. I will keep that with the project notes.', 'Understood. I have noted that detail.', 'Thanks, I will use that in the plan.'][k%3]
                    questions.append(dict(thread=name,query=query.format(**fmt),expected_label=label,expected_answer=answer.format(**fmt),kind='answerable',split=split))
                elif j == 136:
                    label = f'{tag}-correction'
                    if split == 'calibration':
                        text = f'Correction for {tag}: {fmt["person"]} is unavailable. {PEOPLE[(i+1)%12]} will review the access plan instead.'
                        query = f'Who is now checking the access plan for {tag}?'
                        answer = PEOPLE[(i+1)%12]
                    else:
                        text = f'Change of plan for {tag}: {fmt["person"]} cannot collect the exhibit panels. {PEOPLE[(i+1)%12]} will collect them.'
                        query = f'Who is now responsible for collecting the {tag} exhibit panels?'
                        answer = PEOPLE[(i+1)%12]
                    assistant = 'I have recorded the replacement.'
                    questions[:] = [q for q in questions if not (q['thread']==name and q['expected_label']==f'{tag}-fact-1')]
                    questions.append(dict(thread=name,query=query,expected_label=label,expected_answer=answer,kind='correction',split=split))
                else:
                    text, assistant = FILLERS[(j*7+i)%len(FILLERS)]; label = f'{tag}-filler-{j}'
                turns.append(dict(date=date,user=text,assistant=assistant,label=label,replaces=f'{tag}-fact-1' if j == 136 else None))
            for query in [f'What is the {tag} account password?', f'Which airline did we book for {tag}?', f'What was the recipe used at the {tag} dinner?', f'Who won the chess prize for {tag}?', f'What is the {tag} Wi-Fi password?', f'Which hotel hosted {tag}?', f'What was the {tag} wedding date?', f'How many cats attended {tag}?', f'What is the {tag} bank balance?', f'Which rocket launched {tag}?', f'What brand of coffee was served at {tag}?', f'Where is the {tag} submarine?']:
                questions.append(dict(thread=name,query=query,expected_label=None,expected_answer=None,kind='unanswerable',split=split))
            threads.append(dict(name=name,turns=turns))
    return dict(threads=threads, questions=questions)
