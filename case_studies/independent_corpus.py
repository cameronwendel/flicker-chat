"""Independently authored fictional conversations for retrieval checks.

Each scenario occurs once. The two splits use different projects and question
families. Questions are hand-written alongside the facts, so the holdout is
not independent human annotation and cannot support population-level claims.
"""
from datetime import datetime, timedelta, timezone

# name, split, opening, reply, question, exact answer, absent question
SCENARIOS = [
 ('film-location','calibration','The last scene needs a quieter place. Use the old ferry shed for the interview.','The old ferry shed should work.','Where are we recording the interview?','old ferry shed','What time does the interview begin?'),
 ('orchard-meeting','calibration','Move the orchard volunteers meeting to 8:15 on Saturday morning.','Saturday at 8:15, understood.','When should the orchard volunteers meet?','8:15','Who is bringing the orchard ladders?'),
 ('robotics-cost','calibration','We can spend at most $460 on replacement motors for the robot.','I will use $460 as the ceiling.','How much is available for replacement motors?','$460','Which shop is selling the motors?'),
 ('clinic-package','calibration','Please label the training package CT-718 and send it to desk four.','CT-718 goes to desk four.','Where should package CT-718 go?','desk four','Where should package CT-719 go?'),
 ('choir-schedule','calibration','The pianist canceled because her train was delayed by flooding.','That explains why the pianist cannot make it.','Why did the pianist cancel?','train was delayed by flooding','What is the pianist\'s home address?'),
 ('trail-map','calibration','I put the ridge map inside the green folder with the permits.','The green folder has the ridge map.','Where is the ridge map?','green folder','Who drew the ridge map?'),
 ('food-fair','calibration','No peanuts at the food fair. The red labels mark nut-free dishes.','I will use the red labels.','Which food is excluded from the fair?','peanuts','How many guests bought fair tickets?'),
 ('repair','calibration','For the generator, call Nia Soto before ordering a replacement part.','Nia Soto is the first contact.','Who should we call before buying a generator part?','Nia Soto','What is Nia Soto\'s phone number?'),
 ('library-book','holdout','The first edition is fragile. Put it in the climate cabinet, shelf C.','Shelf C in the climate cabinet, noted.','Where is the fragile edition stored?','climate cabinet, shelf C','What did the library pay for the first edition?'),
 ('water-report','holdout','The sample reading was 7.4 pH, taken at the footbridge at dawn.','I have logged the reading and location.','What was the sample pH?','7.4','Who collected the sample at dawn?'),
 ('theatre-audio','holdout','For the finale, fade the music over twelve seconds instead of cutting it.','A twelve-second fade for the finale.','How long should the finale fade take?','twelve seconds','Who composed the finale music?'),
 ('travel','holdout','Our ferry reservation number is AB-492. The departure is from Alder Bay.','I have noted the departure and reservation.','Which harbor does reservation AB-492 leave from?','Alder Bay','Which harbor does reservation AB-493 leave from?'),
 ('museum-security','holdout','Only the west entrance remains open while the atrium is being painted.','Visitors should use the west entrance.','Which entrance can visitors use?','west entrance','What color is the atrium being painted?'),
 ('garden-irrigation','holdout','We chose drip irrigation because the exposed beds dry out quickly.','The dry beds make drip irrigation sensible.','What was the reason for choosing drip irrigation?','beds dry out quickly','What was the installation contractor paid?'),
 ('sailing','holdout','Marta is handling the safety briefing. Rafi is preparing the charts.','Marta has the safety briefing, Rafi the charts.','Who is giving the safety briefing?','Marta','What time will Rafi finish the charts?'),
 ('archive-copy','holdout','The backup copy goes on a drive marked ORION, not the shared server.','Use the drive marked ORION for the backup.','Where does the backup copy belong?','drive marked ORION','What is the password for the ORION drive?'),
]

# Three more separately written probes per scenario. Negative questions ask
# for a distinct fact absent from the conversation.
EXTRA = {
 'film-location': [('What quiet site was selected for the final interview?', 'old ferry shed'), ('What building will the interview crew use?', 'old ferry shed'), ('Who owns the ferry shed?', None)],
 'orchard-meeting': [('At what hour on Saturday should volunteers arrive?', '8:15'), ('What time did we settle on for the orchard gathering?', '8:15'), ('How many volunteers will attend?', None)],
 'robotics-cost': [('What is the spending cap for those robot motors?', '$460'), ('How much can we spend on motors at most?', '$460'), ('When will the robot motors be delivered?', None)],
 'clinic-package': [('To which desk should the CT-718 training kit be sent?', 'desk four'), ('What is the destination for CT-718?', 'desk four'), ('What does training kit CT-718 weigh?', None)],
 'choir-schedule': [('What disrupted the pianist’s train?', 'flooding'), ('Why could the pianist not attend?', 'train was delayed by flooding'), ('What song was the pianist going to perform?', None)],
 'trail-map': [('Which folder holds the ridge map?', 'green folder'), ('Where did we file the ridge map?', 'green folder'), ('On what date was the ridge map printed?', None)],
 'food-fair': [('What ingredient is barred from the food fair?', 'peanuts'), ('What must be left out of the fair?', 'peanuts'), ('Who organized the food fair?', None)],
 'repair': [('Who is the first contact for the generator repair?', 'Nia Soto'), ('Whom should we consult about the generator part?', 'Nia Soto'), ('How much does the generator part cost?', None)],
 'library-book': [('Which cabinet and shelf hold the fragile book?', 'climate cabinet, shelf C'), ('Where should I look for the fragile first edition?', 'climate cabinet, shelf C'), ('How old is the first edition?', None)],
 'water-report': [('What pH was logged at the footbridge?', '7.4'), ('Give me the acidity reading from the dawn sample.', '7.4'), ('Which instrument measured the sample?', None)],
 'theatre-audio': [('How many seconds should the music fade for the finale?', 'twelve seconds'), ('How long is the planned fade at the end?', 'twelve seconds'), ('Who will operate the sound board?', None)],
 'travel': [('Where does ferry booking AB-492 depart?', 'Alder Bay'), ('What departure location goes with AB-492?', 'Alder Bay'), ('At what time does AB-492 leave?', None)],
 'museum-security': [('During painting, which entrance stays open?', 'west entrance'), ('Which door can people enter through?', 'west entrance'), ('When will the atrium painting be finished?', None)],
 'garden-irrigation': [('Why did we decide on drip watering?', 'beds dry out quickly'), ('What problem with the beds motivated drip irrigation?', 'beds dry out quickly'), ('How many irrigation hoses are required?', None)],
 'sailing': [('Who is in charge of the safety talk?', 'Marta'), ('Who has responsibility for briefing everyone on safety?', 'Marta'), ('What vessel will Marta sail on?', None)],
 'archive-copy': [('What drive should hold the backup?', 'drive marked ORION'), ('Where should the duplicate copy be saved?', 'drive marked ORION'), ('What capacity is the ORION drive?', None)],
}

def generate():
    threads=[]; questions=[]; base=datetime(2025,1,1,12,tzinfo=timezone.utc)
    for i,(name,split,user,assistant,query,answer,missing) in enumerate(SCENARIOS):
        texts=[(user,assistant,'fact',None),
               ('I have a separate call this afternoon.','I will keep that separate.','filler-1',None),
               ('Please keep our notes easy to find.','I can keep them organized.','filler-2',None),
               ('The weather may change later this week.','We can revisit the plan if needed.','filler-3',None),
               ('Thanks, let us continue tomorrow.','Sounds good.','filler-4',None)]
        turns=[dict(date=(base+timedelta(days=i*9+j)).isoformat().replace('+00:00','Z'),user=u,assistant=a,label=label,replaces=repl) for j,(u,a,label,repl) in enumerate(texts)]
        threads.append(dict(name=name,turns=turns))
        questions.extend([dict(thread=name,query=query,expected_label='fact',expected_answer=answer,kind='answerable',split=split),dict(thread=name,query=missing,expected_label=None,expected_answer=None,kind='unanswerable',split=split)])
        for prompt, expected in EXTRA[name]:
            questions.append(dict(thread=name, query=prompt, expected_label='fact' if expected else None, expected_answer=expected, kind='answerable' if expected else 'unanswerable', split=split))
    # A separate correction conversation tests the successor, never the outdated value.
    for i,split in enumerate(('calibration','holdout')):
        name=split+'-correction'; date=base+timedelta(days=200+i*20)
        values=[('The workshop will meet in the blue room.','Blue room noted.','old',None),('Change that workshop meeting to the amber hall; the blue room is unavailable.','Amber hall replaces the blue room.','new','old'),('The schedule can be shared tomorrow.','Understood.','fill1',None),('I will ask about refreshments later.','All right.','fill2',None),('Keep the invitation concise.','I will.','fill3',None)]
        if split == 'holdout':
            values=[('Send the school exhibit crates to depot 12.','Depot 12 noted.','old',None),('The exhibit crates must go to depot 19 now, since depot 12 is closed.','Depot 19 replaces depot 12.','new','old'),('The schedule can be shared tomorrow.','Understood.','fill1',None),('I will ask about refreshments later.','All right.','fill2',None),('Keep the invitation concise.','I will.','fill3',None)]
        turns=[dict(date=(date+timedelta(days=j)).isoformat().replace('+00:00','Z'),user=u,assistant=a,label=l,replaces=r) for j,(u,a,l,r) in enumerate(values)]
        threads.append(dict(name=name,turns=turns)); questions.append(dict(thread=name,query=('Where is the workshop meeting now?' if split == 'calibration' else 'Which depot should receive the exhibit crates now?'),expected_label='new',expected_answer=('amber hall' if split == 'calibration' else 'depot 19'),kind='correction',split=split))
    return dict(threads=threads,questions=questions)
