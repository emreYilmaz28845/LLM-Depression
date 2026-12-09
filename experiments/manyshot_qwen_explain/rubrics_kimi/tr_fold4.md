## Depression-screening rubric

Score the participant’s own current experience, not the severity of their life circumstances. “Current” includes a recent episode described as still active. Prefer explicit statements and concrete behavioral changes over inference.

### Criteria

- **Loss of interest or pleasure — 0, 2, or 4 points; PHQ-8 item 1.** Look for current loss of enjoyment or desire, especially a change from former interests, including social or sexual interest. **For:** award 4 for broad or near-total loss across several domains, and 2 for a clear but limited loss. **Against:** past-only loss, boredom alone, or stopping an activity solely because of illness, time, or caregiving. Several preserved pleasures argue against 4 points, but do not erase an explicitly reported limited loss.

- **Depressed or empty mood — 0 or 3 points; PHQ-8 item 2.** Look for repeated or generalized current sadness, unhappiness, emptiness, feeling psychologically unwell, or frequent crying accompanied by pervasive low mood. **For:** the mood extends beyond one brief reaction, even if initially triggered by a stressor. **Against:** short-lived sadness confined to a particular conflict or bereavement, an isolated emotional episode, or anxiety, anger, and irritability without low mood.

- **Motivation and everyday functioning — 0, 2, or 4 points; related to PHQ-8 items 1 and 4.** **For:** award 4 for marked current impairment in basic self-care, household, work, or study functioning, such as being unable to bathe, cook, get out of bed, or perform routine tasks. Award 2 for a clear current loss of drive or initiation, with tasks neglected or substantially harder than before. **Against:** ordinary procrastination, stable functioning, past impairment that has resolved, or physical incapacity without a reported motivational or psychological component.

- **Active social withdrawal — 0 or 2 points; no direct PHQ-8 item, often associated with item 1.** **For:** currently avoiding calls or visits, cancelling plans from lack of desire, refusing to leave home, or deliberately withdrawing from previously desired contact. **Against:** loneliness by itself, living far from others, or reduced contact imposed by caregiving, work, illness, or other circumstances.

- **Negative self-view or hopeless future — 0, 2, or 3 points; PHQ-8 item 6, and item 2 for hopelessness.** **For:** award 2 for current worthlessness, failure, excessive guilt, generalized hopelessness, or loss of future orientation; award 3 when both self-condemnation and despair are present or either is especially pervasive. **Against:** regret about one decision, interpersonal hurt, worry about relatives, or helplessness limited to finances, illness, caregiving, or another external problem.

- **Sleep or appetite disturbance — 0 or 2 points; PHQ-8 items 3 and 5.** **For:** repeated current insomnia, early waking, excessive sleep, or a clear appetite or weight change. **Against:** one poor night, or changes adequately explained by schedule, pain, physical illness, caregiving, or medication alone.

- **Energy, motor, or concentration problems — 0 or 2 points; PHQ-8 items 4, 7, and 8.** **For:** persistent current fatigue, heaviness, marked slowing or restlessness, or concentration and memory difficulties that interfere with reading, work, or tasks. **Against:** ordinary occupational or caregiving tiredness, physical weakness alone, or anxiety symptoms without these features.

- **Death ideation or self-harm — 0 or 3 points; no PHQ-8 item.** **For:** current or recent thoughts of death, suicide, wanting life to end, or current self-harming behavior. **Against:** a remote attempt or remote self-harm history alone, a metaphorical wish to escape or rest, and fear of death.

- **Duration, decline, and pervasiveness — 0 or 2 points; supports all PHQ-8 items.** **For:** the scored symptoms have persisted for weeks or months, recur across situations, or represent a clear decline from the participant’s former self. **Against:** a single recent conflict, explicitly resolved or improving symptoms, stable personality traits, or merely a long-lasting stressor without persistent symptoms.

### Scoring procedure and decision rule

1. Read the entire transcript and separate current symptoms from past, resolved, or purely situational experiences.
2. Assign one allowed value to each criterion. Score 0 when evidence is absent, ambiguous, or only matches the “against” description. Repetition within one criterion does not add extra points.
3. Add all nine scores; the maximum is 25.
4. **Depressed if the total is 7 or higher; Non-depressed if the total is 6 or lower.** Make no further adjustments.
5. In the explanation, cite the strongest scored evidence and any important qualifying evidence without claiming a clinical diagnosis.

### Misleading cues to avoid

- Trauma, bereavement, abuse, divorce, family conflict, financial hardship, illness, and caregiving burden were frequently severe in Non-depressed cases. They count only through supported current symptoms.
- Anxiety, panic, irritability, somatic complaints, frequent crying, regret, and feeling overwhelmed were not specific. Likewise, medication, hospitalization, help-seeking, psychiatric care, or calling oneself depressed were inconsistent indicators.
- Remote suicidality and past severe episodes were misleading when the participant described improvement. Physical weakness or illness-related inactivity also led to false inferences of anhedonia or avolition.
- Conversely, gratitude, family enjoyment, hobbies, social activity, optimism, coping efforts, and a maintained routine did not reliably exclude depression. Do not subtract for these; use them only to judge whether a particular symptom is genuinely absent or less broad.

Return only one JSON object in this form:

{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
