## Depression-screening rubric

Screen for a **current, multi-feature depressive syndrome**, not for trauma exposure, general distress, or psychiatric contact. Prioritize the participant’s present/recent state and change from their own baseline. Remote history counts only where explicitly allowed.

### Scoring procedure

1. Score every criterion independently at the highest supported level. Evidence against a criterion supports a lower score; it never produces negative points.
2. Require explicit or strongly implied symptoms. Do not infer symptoms from a relative’s illness, addiction, suicide attempt, or psychiatric diagnosis.
3. Do not count one statement repeatedly unless it demonstrates genuinely different features, such as both insomnia and functional impairment.
4. Ordinary procrastination, age-related slowing, physical disability, caregiving restrictions, and preferred solitude are not automatically psychopathology.
5. **(dataset-specific)** Read positive and negative question sets together. Repeated or garbled interview text counts once; inability to recall a happy event is not itself anhedonia.

### Criteria

**1. Loss of interest or pleasure — 0–3 points; PHQ-8 item 1.**  
Look for reduced pleasure or interest, especially relative to the participant’s former self. **For:** 1 = reduced enjoyment in some areas; 2 = clear loss across several activities or frequent inability to feel happy; 3 = nearly global anhedonia, with activities feeling meaningless or performed only from obligation. **Against:** spontaneous current enjoyment, interest, or anticipation. Merely reporting no special happy event scores 0.

**2. Depressed, empty, or persistently distressed mood — 0–3 points; PHQ-8 item 2.**  
**For:** 1 = recurrent sadness, crying, emptiness, or irritability; 2 = explicit and persistent unhappiness or emotional exhaustion affecting daily life; 3 = pervasive despair, feeling psychologically broken, or life experienced almost entirely as suffering. **Against:** stable contentment, or brief distress tightly linked to one conflict and visibly resolving. Anxiety without low mood should not inflate this score.

**3. Avolition and functional/self-care decline — 0–3 points; functional correlate of PHQ-8 items 1 and 4.**  
**For:** 1 = new difficulty starting or completing tasks; 2 = marked reduction in chores, work, appointments, hygiene, or social responsibilities, including excessive time in bed; 3 = basic washing, grooming, eating, room care, or daily routine has largely collapsed or occurs only through extreme forcing. **Against:** dependable functioning without a reported struggle, or limitation adequately explained by health, pain, lack of money, or caregiving.

**4. Sleep, energy, appetite, and psychomotor change — 0–3 points; PHQ-8 items 3, 4, 5, and 8.**  
**For:** 1 = one clear current change in sleep, energy, appetite/weight, libido, or psychomotor speed; 2 = one marked/persistent change or at least two changes; 3 = several severe changes, such as being barely able to wake, eat, or move through the day. **Against:** stable functioning or an isolated symptom plausibly caused by illness, pain, medication, shift work, or menopause. Panic symptoms alone are insufficient.

**5. Negative self-evaluation and hopelessness — 0–3 points; PHQ-8 item 6, with hopelessness also relevant to item 2.**  
**For:** 1 = inadequacy, excessive guilt, failure, or self-blame; 2 = clear worthlessness, helplessness, feeling a burden, or a broadly hopeless future; 3 = pervasive self-loathing or conviction that improvement is impossible. **Against:** realistic regret about a specific decision, practical worry about finances or relatives, and preserved self-respect or future goals.

**6. Social withdrawal — 0–2 points; behavioral correlate of PHQ-8 item 1.**  
**For:** 1 = newly reduced contact, repeated cancellations, or avoidance; 2 = near-complete avoidance of friends, family, calls, or leaving home. **Against:** desired social contact remains active, or isolation is voluntary, geographically imposed, or required by illness/caregiving. Loneliness without behavioral withdrawal belongs primarily under mood.

**7. Concentration, memory, and decision-making — 0–2 points; PHQ-8 item 7.**  
**For:** 1 = rumination, distractibility, forgetfulness, or indecision that interferes with tasks; 2 = repeated inability to read, study, plan, or complete ordinary cognitive work. **Against:** occasional forgetfulness, long-standing memory complaints, or distraction adequately explained by pain or an immediate crisis.

**8. Suicidal ideation or self-harm — 0–3 points; no PHQ-8 item (PHQ-9 item 9).**  
**For:** 1 = remote past attempt/self-harm or fleeting escape thoughts without a current wish to die; 2 = current passive death wish or recent self-harm; 3 = current active suicidal ideation, planning, or a recent attempt. **Against:** no such evidence. A past event alone must not dominate the total, and another person’s suicidality scores 0.

**9. Persistence, generalization, and course — 0–2 points; no direct PHQ-8 item.**  
**For:** 1 = current complaints recur over weeks or extend beyond one incident; 2 = symptoms persist for months, span several settings, or represent a clear sustained deterioration/recurrence from baseline. **Against:** a short stress reaction with recovery, or a remote episode that has remained resolved. Medication and help-seeking support this criterion only when current symptoms are also described.

### Decision rule

Sum all nine scores for a total from **0 to 24**. Output **Depressed when the total is 8 or higher**; otherwise output **Non-depressed**. Apply this threshold without exceptions.

## Misleading cues to avoid

- **Trauma, bereavement, abuse, divorce, financial hardship, and caregiving burden are not sufficient.** They appeared in both labels. Score their present psychological and functional consequences, not the drama of the event.
- **Crying, anxiety, panic, irritability, physical pain, and fatigue are nonspecific.** Event-linked crying or health anxiety should not be converted automatically into depression.
- **Medication, psychiatric attendance, hospitalization, a self-applied diagnostic label, and past severe illness are weak evidence alone.** Several participants with these features were non-depressed or described recovery.
- **Positive memories, gratitude, humor, work, hobbies, punctuality, and social activity do not cancel current symptoms.** Some depressed participants remained highly functional and could enjoy selected people or activities.
- **Do not require global incapacity.** Conversely, do not treat one striking symptom—hypersomnia, anhedonia, procrastination, or self-harm—as sufficient without an additive syndrome.
- **Distinguish global hopelessness from a specific problem.** Wanting a marriage, job, or living arrangement to end is not necessarily hopelessness about life.
- **Do not hallucinate severity.** Check negation, time frame, speaker, and whether a symptom belongs to the participant or a relative.

## Output format
Return exactly one JSON object and nothing else:
{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
