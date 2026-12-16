# Depression-screening rubric

**Target:** estimate whether the participant’s current/recent symptom burden is consistent with **PHQ-8 ≥ 10**. This is a screening label, not a clinical diagnosis. Apply the criteria to meaning and idioms in any language; do not depend on English keywords or particular interviewer questions.

## Scoring procedure

1. Read the entire participant transcript. Distinguish **current/recent or ongoing** evidence from remote, resolved, or explicitly past evidence. Exact two-week wording is not required.
2. For each criterion, award only the highest applicable level. Evidence against a criterion means scoring it lower or zero; never use negative points.
3. Count concrete symptoms even when minimized or attributed to illness, work, noise, or circumstances. Do not invent symptoms from silence, vagueness, or stressors alone.
4. Avoid counting one fact repeatedly across symptom criteria. General happiness, coping, or functioning does not cancel a specific reported symptom.
5. Add all eight scores. **Total ≥ 5: Depressed. Total 0–4: Non-depressed.** Make no further adjustments.

## Criteria

### 1. Current depressed mood — 0, 1, or 2 points
**PHQ-8:** item 2.  
**Look for:** the participant’s present emotional state.  
**For:** **2** for an explicitly current depressive state or repeated/persistent sadness or misery; **1** for mild, occasional, or minimized low mood, including low mood mixed with irritability.  
**Against:** **0** for stable/positive mood, anxiety or irritability without low mood, merely describing circumstances as depressing, or low mood confined to the past.

### 2. Loss of interest, pleasure, or drive — 0, 1, or 2 points
**PHQ-8:** item 1; reduced drive may also support item 4.  
**Look for:** anhedonia, lost motivation, and activities becoming effortful.  
**For:** **2** for clear current loss of pleasure/interest or abandoning activities through lack of interest; **1** for reduced enjoyment or motivation, persistent boredom, or having to force participation.  
**Against:** **0** for preserved current enjoyment, preferred solitude without distress, or past-only loss of interest.

### 3. Sleep, energy, and appetite disturbance — 0, 1, 2, or 3 points
**PHQ-8:** items 3, 4, and 5.  
**Look for:** insomnia, hypersomnia, nonrestorative sleep, fatigue, lethargy, and appetite/weight change.  
**For:** **1** for one current symptom; **2** for two symptoms, or one persistent/recurrent symptom with treatment need or daytime consequences; **3** for severe pervasive disturbance, such as minimal sleep for days, sleeping most of the day, or major combined sleep/energy/appetite disruption.  
**Against:** **0** for absent/resolved symptoms or a brief schedule disruption without daytime impact. An external or medical explanation alone does not erase a current symptom.

### 4. Negative cognition and concentration — 0, 1, or 2 points
**PHQ-8:** items 6 and 7.  
**Look for:** rumination, guilt, self-criticism, hopelessness, and disorganized or inefficient thinking.  
**For:** **1** for ongoing regret, guilt, self-criticism, depressive rumination, foggy thinking, or concentration difficulty; **2** for pervasive hopelessness, helplessness, worthlessness, shame, or near-daily self-attack.  
**Against:** **0** for situation-specific worry, resolved regret, or anxiety-related mental racing without depressive cognition.

### 5. Functioning, withdrawal, and psychomotor change — 0, 1, or 2 points
**PHQ-8:** item 8, plus functional consequences of items 1, 4, and 7.  
**Look for:** behavioral change rather than adversity itself.  
**For:** **1** for reduced productivity, social effort or withdrawal, avoidance, marked restlessness, or slowing; **2** for clear current impairment in work, education, self-care, or relationships, or severe isolation.  
**Against:** **0** for preferred solitude, manageable stress, preserved functioning, or impairment confined to the past.

### 6. Suicidality or self-harm — 0, 1, or 3 points
**PHQ-8:** no direct item; corresponds to PHQ-9 item 9.  
**For:** **3** for current/recent suicidal ideation, wishing to die or not continue living, self-harm, or an attempt; **1** for remote ideation, self-harm, or an attempt without a current report.  
**Against:** **0** when unreported; never infer it from distress alone.

### 7. Current episode, course, and care — 0, 1, or 2 points
**PHQ-8:** no direct item.  
**For:** **2** for a recent depression diagnosis/hospitalization, or current depression treatment with continuing symptoms; **1** for current self-identification as depressed, active depression treatment without clearer evidence, or symptoms persisting/recurring for weeks or longer.  
**Against:** **0** for remote history alone, treatment solely for another condition, or an explicitly resolved episode without current symptoms.

### 8. Other ongoing clinical distress — 0 or 1 point
**PHQ-8:** no direct item.  
**For:** **1** for current panic, severe anxiety, trauma-related nightmares/flashbacks/hypervigilance, paranoia, or psychosis.  
**Against:** **0** for generic stress, irritability alone, or remote trauma without ongoing symptoms.

## Misleading cues to avoid

- **Overcalled depression:** diagnostic labels, medication, therapy, remote hospitalization, and past self-harm were often misleading when current symptoms were mild or resolved. Bipolar disorder, PTSD, and old depression diagnoses were not sufficient.
- Financial, occupational, health, grief, trauma, and relationship stressors are **context**, not symptoms by themselves.
- Mild self-diagnosis, situational use of depression language, irritability, worry, regret, avoidance, loneliness, boredom, isolated sleep trouble, and dramatic anhedonia statements all produced false positives when given too much weight. Sighs, flatness, vagueness, and laughter were also unreliable.
- **Missed depression:** positive self-descriptions, optimism, achievements, hobbies, relationships, future plans, good coping, improvement, and high functioning frequently coexisted with the Depressed label. Do not subtract for them.
- Denial of a diagnosis, minimization, and external/medical explanations sometimes concealed a still-scorable burden of sleep, energy, concentration, helplessness, or withdrawal symptoms.

Output only one JSON object, using the eight criterion names as keys:

{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
