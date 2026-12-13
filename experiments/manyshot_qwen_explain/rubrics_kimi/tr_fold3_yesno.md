# Depression-screening rubric

Assess the participant’s **current or recent state**, using the whole transcript. Remote history counts only when symptoms are described as continuing. Require a cluster of depressive features, not merely severe adversity or distress.

## Criteria

**1. Persistent low mood**
- **Question:** Does the participant describe current sadness, unhappiness, emptiness, emotional numbness, or crying that is persistent, frequent, or generalized?
- **Yes:** Explicit ongoing low mood, or repeated distress extending into ordinary daily life.
- **No:** Past symptoms only, a brief reaction to one event, or anger, anxiety, grief, or irritability without sustained low mood.
- **PHQ-8:** Item 2, feeling down, depressed, or hopeless.

**2. Anhedonia or loss of interest**
- **Question:** Does the participant currently report inability to feel pleasure or happiness, or a clear loss of interest in previously enjoyed activities?
- **Yes:** Positive experiences fail to bring joy, life feels joyless, or formerly valued activities are no longer desired or enjoyed.
- **No:** Merely difficulty recalling a happy event, doing something for relaxation or coping, reduced opportunities, or procrastination without lost pleasure or interest.
- **PHQ-8:** Item 1, little interest or pleasure.

**3. Loss of energy or initiative**
- **Question:** Is there current, persistent fatigue or avolition that makes activities unusually difficult to start or sustain?
- **Yes:** Marked exhaustion, wanting only to sleep, extreme effort required for ordinary actions, or generalized inability to initiate activity.
- **No:** Ordinary tiredness, nonspecific statements of being emotionally worn down, or fatigue limited to work, physical illness, pain, or caregiving demands.
- **PHQ-8:** Item 4, feeling tired or having little energy.

**4. Marked functional decline**
- **Question:** Has current functioning or self-care substantially deteriorated relative to the participant’s usual level?
- **Yes:** Repeatedly neglecting hygiene, grooming, cooking, cleaning, work, or study; difficulty getting out of bed; or daily life described as having stopped.
- **No:** Tasks are still completed, ordinary procrastination, isolated cancelled plans, or limitations caused solely by external restrictions or physical incapacity.
- **PHQ-8:** None directly; functional impairment is not a separate PHQ-8 item.

**5. Social withdrawal**
- **Question:** Does the participant currently avoid social contact or previously valued activities because they cannot face them or no longer want them?
- **Yes:** Repeatedly avoiding calls or visitors, cancelling plans, refusing to leave home, or withdrawing from friends and family.
- **No:** Loneliness, estrangement initiated by others, or isolation imposed by caregiving, health, finances, work, or location.
- **PHQ-8:** Item 1 when withdrawal reflects lost interest or pleasure; otherwise none directly.

**6. Hopelessness or loss of future orientation**
- **Question:** Does the participant express a current global belief that nothing will improve, life is meaningless or at a dead end, or the future holds nothing for them?
- **Yes:** Inability to see a future, absence of dreams because the future feels closed, or pervasive helplessness and entrapment.
- **No:** Anxiety about future events, regret, temporary frustration, or helplessness concerning one specific problem.
- **PHQ-8:** Item 2.

**7. Negative self-evaluation**
- **Question:** Does the participant currently describe themselves globally as worthless, useless, a failure, a burden, or deserving of pervasive blame or guilt?
- **Yes:** Generalized self-condemnation, self-hatred, or persistent feelings of inadequacy extending beyond one role or incident.
- **No:** Feeling unappreciated or unloved, domain-specific low confidence, regret, or guilt about one particular event.
- **PHQ-8:** Item 6, feeling bad about oneself or like a failure.

**8. Sustained current change**
- **Question:** Is the current disturbance sustained, recurrent, or an explicit change from the participant’s former self?
- **Yes:** Symptoms have continued for weeks or months, recur frequently, or contrast clearly with previous mood, interests, energy, or functioning.
- **No:** Only the stressor is longstanding, symptoms are remote history, or there is no evidence of a current change.
- **PHQ-8:** None directly.

**9. Pervasiveness**
- **Question:** Do current symptoms extend beyond one stressor into several areas of everyday life, or persist despite positive experiences?
- **Yes:** Mood, interest, energy, or functioning is affected across home, leisure, relationships, self-care, or work/study.
- **No:** Distress remains confined to one conflict, loss, job, or caregiving problem. With separate positive and negative question sets **(dataset-specific)**, inspect both before deciding.
- **PHQ-8:** None directly.

## Scoring procedure and decision rule

1. Answer the nine questions in order. Choose **Yes** only with transcript support; choose **No** when evidence is absent or ambiguous.
2. Do not infer symptoms from medication, a diagnostic self-label, or the severity of life events. Do not count the same behavior as both anhedonia and withdrawal unless both pleasure loss and avoidance are supported.
3. Count all Yes answers equally, giving a total from 0 to 9.
4. Output **Depressed if `yes_count >= 4`; otherwise output Non-depressed**. Apply this rule without exceptions.

## Misleading cues to avoid

- **Adversity accumulation:** Bereavement, abuse, divorce, illness, caregiving, financial hardship, and family conflict frequently appeared without a Depressed label. Their number or severity is not itself evidence.
- **Anxiety and emotional reactivity:** Panic, dread, irritability, anger, rumination, obsessions, compulsions, crying after conflict, and sensitivity to criticism were inconsistent indicators.
- **Isolated physical symptoms:** Sleep disturbance, appetite change, pain, gastrointestinal complaints, palpitations, and fatigue occurred in both groups. Do not create additional Yes answers for them.
- **Treatment or history:** Medication, psychiatric care, hospitalization, a past suicide attempt, and earlier severe episodes were especially misleading when the participant described current improvement.
- **Weak proxies:** Poor recall of happy events, household procrastination, loneliness, and using activities to cope do not independently establish anhedonia or impairment.
- **Reverse errors:** Optimism, gratitude, hobbies, a busy routine, preserved responsibilities, family enjoyment, and claims of feeling better occasionally occurred despite Depressed labels. They must not veto otherwise supported current symptoms.

## Required output

```text
{"criteria": {"<name>": "Yes" or "No", ...}, "yes_count": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
```
