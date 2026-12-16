## Depression-screening rubric

Score the participant’s **current/recent state** from their own account. A stressor is not itself a symptom. Use the whole transcript to establish baseline, change, frequency, and impairment.

### 1. Loss of pleasure or interest — PHQ-8 item 1 (0–3)
- **Look for:** reduced pleasure, interest, or emotional response to good events.
- **For:** 1 = pleasure is dampened or some former interests are dropped; 2 = little gives pleasure, several former pleasures no longer help, or happiness is repeatedly absent/fleeting; 3 = near-global inability to feel happiness or interest, including when good things happen.
- **Against:** current enjoyment of people, pets, nature, hobbies, food, work, or small events; contentment without a special event. Disliking chores alone is not anhedonia. Global phrases should be corroborated by the wider account.

### 2. Low mood and negative self/future view — PHQ-8 items 2 and 6 (0–3)
- **Look for:** sadness, emptiness, tearfulness, emotional numbing, hopelessness, worthlessness, guilt, or feeling like a failure/burden.
- **For:** 1 = mild or situation-bound sadness, loneliness, regret, or self-doubt; 2 = persistent low/empty mood, hopelessness, worthlessness, guilt, or broad self-condemnation; 3 = pervasive despair, life feels unbearable/not worth living, or current suicidal thinking within that despair.
- **Against:** anger, anxiety, grief, or relationship distress with preserved self-worth and future orientation. Past suicidality/self-harm alone scores 0; self-harm without pervasive despair does not justify 3. Irritability alone is insufficient.

### 3. Avolition and functional decline — related to PHQ-8 items 1, 4, and 8 (0–3)
- **Look for:** inability to initiate or complete everyday activities, self-care, work, study, or responsibilities.
- **For:** 1 = repeated postponement, reduced standards, or forcing oneself while essentials continue; 2 = clear current decline, with unfinished tasks, much time in bed, or inability to start despite wanting to; 3 = basic hygiene/food/self-care or central roles fail, or near-total inactivity.
- **Against:** tasks still completed, ordinary procrastination, deliberate pacing, or limits mainly from pain, age, caregiving, time, or money.

### 4. Sleep and energy disturbance — PHQ-8 items 3 and 4 (0–2)
- **Look for:** current insomnia, hypersomnia, exhaustion, or sleep used as escape.
- **For:** 1 = persistent fatigue or altered sleep with some daytime effect; 2 = marked baseline change, such as inability to rise, sleeping much of the day, prolonged nightly wakefulness, or escape sleeping with clear impact.
- **Against:** one bad night, ordinary tiredness, or sleep/fatigue adequately explained by illness, medication, shift work, or caregiving.

### 5. Social withdrawal — related to PHQ-8 item 1 (0–2)
- **Look for:** mood- or energy-related avoidance of contact rather than circumstantial isolation.
- **For:** 1 = new avoidance of some calls, invitations, outings, or gatherings; 2 = broad withdrawal from friends/family or abandonment of social life.
- **Against:** preferred solitude, a small but satisfying network, wanting more contact, or isolation imposed by geography, health, caregiving, or a controlling partner.

### 6. Cognitive change — PHQ-8 item 7 (0–2)
- **Look for:** new concentration, memory, decision-making, or organizational difficulty.
- **For:** 1 = forgetfulness, distractibility, blankness, or indecision with some interference; 2 = marked cognitive paralysis that derails work, study, or daily organization.
- **Against:** only failing to recall a happy event, lifelong worry/rumination, perfectionistic indecision, or freezing during the interview.

### 7. Appetite/weight or psychomotor change — PHQ-8 items 5 and 8 (0–1)
- **For:** 1 = clear current appetite/weight increase or decrease, or psychomotor agitation/slowing accompanying the episode.
- **Against:** change explained by dieting, illness, medication, or aging; irritability without motor change.

### 8. Episode persistence and baseline change — no direct PHQ-8 item (0–2)
- **For:** 1 = a current symptom cluster lasting several weeks or recurring, with some baseline change; 2 = a persistent months-long syndrome or marked multi-domain decline from the former self.
- **Against:** an isolated bad day, stable personality traits, a resolved past episode, or sustained current improvement.

## Scoring procedure and decision rule

1. Score each criterion using the strongest well-supported current evidence; choose the lower anchor when evidence is vague.
2. Past symptoms establish baseline but do not earn current-symptom points unless still present.
3. Do not count one fact twice unless it demonstrates separate features. Evidence against selects a lower anchor; never use negative points.
4. Sum all eight scores, maximum 18. Use keys `pleasure`, `mood`, `function`, `sleep_energy`, `withdrawal`, `cognition`, `appetite_psychomotor`, and `course`.
5. **Decision rule:** total **6 or higher = Depressed**; total **0–5 = Non-depressed**.

## Misleading cues to avoid

- Bereavement, illness, caregiving, abuse, divorce, financial hardship, and relatives’ addiction can be severe without producing a depressive syndrome. Score the participant’s symptoms, not the event load.
- Psychiatric attendance, medication, self-diagnosis, hospitalization, past suicide attempts, and help-seeking are not sufficient evidence. Conversely, current symptoms can persist despite treatment or reported improvement.
- Pain, blood-pressure changes, palpitations, gastrointestinal problems, and other somatic complaints are nonspecific. Age, illness, work, or grief explanations are not automatic exclusions either; evaluate change and impairment.
- Any procrastination, reduced housekeeping, or lowered perfectionism is weak evidence. Require broader volitional, self-care, or role decline for higher scores.
- Failure to recall a happy memory, absence of a “big” happy event, modest temperament, and religious gratitude are not anhedonia. Hobbies used for coping can still provide pleasure.
- Introversion, few friends, caregiving confinement, and wanting more social contact are not withdrawal. Daily social contact does not rule out depression.
- Anxiety, panic, anger, rejection sensitivity, rumination, compulsive cleaning, and emotional reactivity are nonspecific. Tearlessness or emotional numbing can nevertheless accompany depression.
- Optimism, family joy, humor, productivity, punctuality, and preserved routines do not veto depression. The model sometimes missed current avolition and energy loss because these positives were present.
- **(dataset-specific)** A “yes” to the postponement/plans prompt is insufficient without current impairment; failure to answer the happy-memory prompt is insufficient without broader pleasure loss.

## Output format
Return exactly one JSON object and nothing else:
{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
