# Depression-screening rubric

## Scoring procedure

1. Identify symptoms the participant describes as **current or recent**, using the preceding two weeks when timing is supplied. Past-only symptoms do not score in symptom criteria.
2. Score every criterion independently with integer points. For symptom criteria scored **0–3**: 1 = mild, occasional, vague, or ambiguous; 2 = clear and recurrent; 3 = severe, persistent, or pervasive. For **0–2** symptom criteria: 1 = mild or limited; 2 = clear and recurrent. Absent or denied evidence scores 0.
3. Do not count one statement twice unless it describes genuinely different features. For example, low drive should not automatically score as both anhedonia and fatigue.
4. A physical or situational explanation does not automatically erase a recurring symptom. However, a clearly isolated, short-lived disturbance should receive at most 1 point.
5. Add all points. Positive activities, resilience, or improvement never subtract points and never cancel explicit symptoms.

## Criteria

- **Interest/pleasure loss — 0–3 points; PHQ-8 item 1.**  
  **For:** Current loss of interest or pleasure, abandonment of enjoyed activities, broad inability to experience enjoyment, or social participation becoming effortful together with withdrawal.  
  **Against:** Past-only loss, temporary boredom, or reduced opportunity without reduced desire scores 0. Enjoying some activities does not negate a clearly described broader loss.

- **Low mood/hopelessness — 0–3 points; PHQ-8 item 2.**  
  **For:** Current sadness, feeling down, hopelessness, frequent crying, emotional pain, or a clear negative change from usual mood.  
  **Against:** Anxiety, stress, or irritability without low mood scores 0; resolved past episodes score 0. A depression self-label or description of circumstances as depressing, without supporting mood detail, scores at most 1.

- **Sleep disturbance — 0–3 points; PHQ-8 item 3.**  
  **For:** Current insomnia, frequent waking, sleeping excessively, unrefreshing sleep, recurrent sleep-disrupting nightmares, or needing medication to sleep. Severe chronic or near-total sleep disruption supports 3.  
  **Against:** Restful sleep, a resolved problem, or a single disruption scores 0; occasional mild difficulty usually scores 1.

- **Low energy — 0–2 points; PHQ-8 item 4.**  
  **For:** Recurrent tiredness, exhaustion, lethargy, sluggishness, or substantially reduced energy.  
  **Against:** Normal energy or one brief episode following exertion or a late night scores 0. Do not infer fatigue merely from a demanding lifestyle.

- **Appetite/weight change — 0–1 point; PHQ-8 item 5.**  
  **For:** A clear current increase or decrease in eating, or associated unintended weight change.  
  **Against:** Stable appetite, intentional dieting, or merely mentioning a health problem scores 0.

- **Guilt/self-worth — 0–2 points; PHQ-8 item 6.**  
  **For:** Persistent guilt or shame, feeling worthless, useless, a failure, or a burden, or pervasive current self-condemnation.  
  **Against:** Ordinary regret about a decision, envy, situational frustration, or an isolated mild self-critical remark scores 0.

- **Concentration/psychomotor change — 0–2 points; PHQ-8 items 7–8.**  
  **For:** Score 1 for a clear current concentration or thought-organization problem, or marked restlessness, fidgeting, or slowing. Score 2 when persistent/impairing or when both types occur.  
  **Against:** Irritability alone, one-off distraction, or the interviewer’s impression alone scores 0.

- **Functional impairment/withdrawal — 0–3 points; no separate PHQ-8 item.**  
  **For:** 1 = reduced productivity, avoidance, or social withdrawal; 2 = clear work, relationship, self-care, or role impairment; 3 = inability to work/study, manage basic care, or maintain nearly all social contact.  
  **Against:** Unemployment, financial hardship, introversion, or stress without a reported functional decline scores 0.

- **Current course — 0–2 points; supports PHQ-8 timing.**  
  **For:** 2 = symptoms persisting for weeks/months or recurrent and still present; 1 = current/recent symptoms of shorter or unclear duration, or a clear change from baseline.  
  **Against:** A brief resolved reaction or an entirely past episode scores 0.

- **Clinical history/care — 0–1 point; no PHQ-8 item.**  
  **For:** A professional depression diagnosis, depression-specific medication or treatment, or a clear prior severe depressive episode.  
  **Against:** Self-suspicion alone, counselling solely for another problem, or a remote explicitly resolved history without current compatible symptoms scores 0.

- **Associated current distress — 0–1 point; no PHQ-8 item.**  
  **For:** Recurrent panic, trauma intrusions, racing thoughts, pervasive anxiety or anger, substance use specifically to escape feelings, or current self-harm/suicidal thinking.  
  **Against:** A stressor alone, mild annoyance, or past-only events scores 0. This evidence is never sufficient by itself.

## Misleading cues to avoid

- **Diagnosis, medication, therapy, and self-identification were unreliable alone.** They occurred in both labels; absence of diagnosis or treatment also did not rule out depression.
- **Remote severe depression, trauma, hospitalization, self-harm, or suicidality** did not establish a current Depressed label.
- **Unemployment, finances, bereavement, relationship conflict, illness, caregiving, and other stressors** were nonspecific. Anxiety, PTSD, irritability, loneliness, regret, and avoidance similarly required current depressive symptoms to become useful.
- **Mild low mood plus tiredness or imperfect sleep** often remained below threshold. Conversely, severe chronic sleep problems should not be dismissed merely because the participant attributes them to trauma or physical circumstances.
- **Happiness claims, laughter, sociability, hobbies, spirituality, achievements, supportive relationships, optimism, and coping** sometimes coexisted with true depression. They must not erase affirmative symptoms—but are not hidden evidence of depression either.
- **(DAIC-specific)** Transcript annotations such as sighs, sniffles, or laughter, interviewer question framing, and terse answers are weak standalone cues and should not transfer across languages.

## Decision rule and output

Sum all eleven scores. **Total ≥ 7: Depressed. Total ≤ 6: Non-depressed.** Apply no exceptions. The explanation should identify the strongest scored evidence and important absent or past-only evidence.

Output only one JSON object in this form, using the criterion names above as keys:

{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
