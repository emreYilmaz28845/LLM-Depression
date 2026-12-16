# Depression-screening rubric

Screen for a **current/recent depressive syndrome**, not for how unfortunate the participant’s life sounds. “Current/recent” means ongoing at the interview or recently present without clear recovery; do not require a precise duration. Resolve the timeline before scoring: remote, treated, or explicitly improved symptoms do not receive current-symptom points.

## Criteria

1. **Loss of interest or pleasure — 0–3 points; PHQ-8 item 1.**  
   Look for loss of enjoyment, interest, desire, or emotional reward, especially a change from previous functioning. **Score 1:** one clear loss or mild generalized reduction. **2:** several former pleasures have been lost, or most activities are performed only from obligation. **3:** near-global current joylessness or inability to experience interest. **Against:** boredom or monotony alone, one activity made inaccessible by circumstances, poor recall of a happy occasion, or resolved past anhedonia. Genuine current pleasure argues against scores of 2–3 but does not erase other criteria. Joyless answers even when invited to discuss positive experiences strengthen this evidence **(dataset-specific)**.

2. **Depressed mood, emptiness, or hopelessness — 0–3 points; PHQ-8 item 2.**  
   **Score 1:** recurrent current sadness, unhappiness, emptiness, or frequent crying. **2:** persistent or generalized low mood, or explicit current helplessness/hopelessness. **3:** global despair, meaninglessness, inability to imagine a future, or feeling that happiness is impossible. **Against:** improving event-bound sadness, grief, anger, anxiety, regret, or loneliness without a broader mood change; remote pessimism receives no points.

3. **Functional and self-care decline — 0–3 points; no separate PHQ-8 item, but supports items 1, 4, and 8.**  
   **Score 1:** clear current difficulty initiating or completing activities beyond ordinary procrastination. **2:** marked decline in work, study, household responsibilities, or personal care. **3:** basic hygiene/self-care collapse, spending most days in bed, or daily life effectively stopping. **Against:** tasks still completed, mere disorganization, external control, caregiving demands, or physical incapacity fully explaining the limitation. Count psychological inability or loss of drive, not simply reduced opportunity.

4. **Energy or psychomotor change — 0–2 points; PHQ-8 items 4 and 8.**  
   **Score 1:** persistent fatigue, heaviness, weakness, or marked loss of drive. **2:** severe energy loss accompanied by pronounced slowing, prolonged immobility, or clear psychomotor agitation. **Against:** normal tiredness, metaphorically feeling emotionally “worn out,” or fatigue adequately explained by exertion, illness, or caregiving without accompanying psychological change.

5. **Sleep or appetite disturbance — 0–2 points; PHQ-8 items 3 and 5.**  
   **Score 1:** persistent insomnia, fragmented sleep, hypersomnia, or a clear appetite change. **2:** severe/nightly or months-long sleep disruption, sleeping much of the day, or major appetite/weight change. **Against:** one bad night, difficulty waking alone, medication mention without a current symptom, or a disturbance explained solely by schedule or pain.

6. **Worthlessness, failure, or excessive guilt — 0–2 points; PHQ-8 item 6.**  
   **Score 1:** current feelings of being useless, a burden, inadequate, or a failure, or disproportionate guilt/self-blame. **2:** pervasive worthlessness or intense global self-condemnation. **Against:** ordinary regret, frustration about lost abilities, perfectionism, sensitivity to criticism, or feeling hurt by another person’s behavior.

7. **Active social withdrawal — 0–1 point; no separate PHQ-8 item, commonly associated with item 1.**  
   **Score 1:** currently avoiding calls or visits, repeatedly cancelling plans, not wanting to see anyone, or losing the desire to communicate. **Against:** isolation imposed by geography, illness, caregiving, or lack of available people; distrust or conflict without broader withdrawal.

8. **Concentration or decision impairment — 0–1 point; PHQ-8 item 7.**  
   **Score 1:** a current concentration, memory, or decision-making problem that interferes with reading, work, study, or plans. **Against:** vague confusion, ordinary distractibility, or forgetfulness without functional consequences.

9. **Current self-harm or suicidality — 0–2 points; no PHQ-8 item, corresponding to PHQ-9 item 9.**  
   **Score 1:** current/recent self-harm or a passive wish to die. **2:** active or recurrent suicidal ideation, planning, or a recent attempt. **Against:** a remote attempt or self-harm history without evidence that it remains current; history may support other criteria only through current symptoms.

## Scoring procedure and decision rule

1. Read the entire transcript and separate current symptoms from past episodes, external adversity, and physical limitations.
2. Assign each criterion its highest supported integer score. Evidence against a criterion lowers only that criterion; never use negative points.
3. Do not infer symptoms merely from clinical-sounding language. Avoid duplicate counting unless the transcript supports distinct features—for example, not cleaning can support both anhedonia and functional decline only when both loss of pleasure and meaningful impairment are evident.
4. Sum all nine scores; maximum 19. **Depressed if total ≥ 5; otherwise Non-depressed.** This sensitive cut-off suits the depression-enriched training set, but never adjust scores to force a prevalence.
5. Output only the required JSON. Its explanation should identify the main current evidence and the total.

## Misleading cues to avoid

- **Adversity is not itself depression:** bereavement, abuse, trauma, divorce, illness, financial hardship, caregiving, and relationship conflict frequently appeared without the Depressed label. They can coexist with depression, but add no points independently.
- **Treatment and history are ambiguous:** medication, psychiatric care, seeking help, a past severe episode, or calling oneself depressed did not reliably indicate current caseness, especially after improvement.
- **High-arousal distress is nonspecific:** anxiety, panic, irritability, anger, crying, emotional reactivity, somatic complaints, regret, and feeling overwhelmed were weak without current mood, interest, or functional changes.
- **Low-specificity behaviors need corroboration:** procrastination, monotony, reduced libido, staying home, or difficulty recalling happiness should not be treated as severe symptoms automatically.
- **The reverse also misleads:** gratitude, family enjoyment, hobbies, routines, social activity, insight, and a reflective or optimistic tone do not rule out depression. Apathetic or anxiety-dominant presentations can qualify without dramatic sadness, hopelessness, or suicidality.
