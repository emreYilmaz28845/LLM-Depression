# Depression-screening rubric

Assess **current or recent depressive symptoms**, prioritizing the previous few weeks, rather than lifetime history. Distinguish ongoing symptoms from resolved episodes, but do not require an exact timeframe when the transcript is unclear. Judge the participant’s meaning and cultural expressions, not particular English keywords.

## Criteria

1. **Current depressed mood — `mood`: 0, 2, or 4 points**  
   **PHQ-8 item 2.** Look for current sadness, emptiness, hopelessness, helplessness, frequent crying, feeling emotionally low, or an explicitly endorsed current depressive episode. Award **2** for mild, qualified, variable, or situation-bound low mood, including a mild current self-label. Award **4** for marked, pervasive, or clearly ongoing depressed mood or hopelessness.  
   **Against:** remote or resolved depression; merely calling circumstances depressing; anxiety, stress, anger, or irritability without low mood; a brief reaction during the interview.

2. **Loss of interest or pleasure — `anhedonia`: 0, 1, or 3 points**  
   **PHQ-8 item 1.** Award **1** for reduced enjoyment, interest, excitement, or motivation, or withdrawal associated with declining interest. Award **3** for a clear change from baseline involving pervasive inability to enjoy things, absence of positive anticipation, or abandonment of activities because interest or pleasure has disappeared.  
   **Against:** ordinary boredom, longstanding shyness, loneliness alone, avoidance of responsibilities, disrupted routine, or inactivity with preserved enjoyment. Historical symptoms alone score zero.

3. **Sleep disturbance — `sleep`: 0, 1, or 3 points**  
   **PHQ-8 item 3.** Award **1** for mild, occasional, or poorly specified sleep difficulty. Award **3** for recurrent or marked insomnia, frequent awakening, unrefreshing or broken sleep, sleeping substantially too much, or persistent disturbing dreams that disrupt sleep.  
   **Against:** a single bad night, resolved difficulties, or preferred short sleep without complaint. Do **not** discard a current sleep problem merely because the participant attributes it to stress, trauma, pain, work, medication, or another external cause.

4. **Low energy — `energy`: 0 or 1 point**  
   **PHQ-8 item 4.** Award **1** for current tiredness, exhaustion, sluggishness, lethargy, or unusually low energy, even when externally explained.  
   **Against:** an isolated episode, resolved fatigue, or low motivation already scored under anhedonia without a separate energy complaint. This symptom is common and intentionally has low weight.

5. **Negative self-evaluation — `self_worth`: 0 or 2 points**  
   **PHQ-8 item 6.** Award **2** for a recurrent current pattern of worthlessness, uselessness, feeling like a failure, excessive guilt or shame, or severe habitual self-criticism.  
   **Against:** ordinary regret, embarrassment after one event, general frustration, or a remote history of low self-esteem without a current pattern.

6. **Other PHQ-8 domains — `other_phq8`: 0, 1, or 2 points**  
   **PHQ-8 items 5, 7, and 8.** Award **1 point per current domain**, maximum **2**: appetite or weight change; concentration or decision-making difficulty; psychomotor slowing, agitation, or restlessness.  
   **Against:** physical complaints alone, worry or racing thoughts without demonstrated concentration impairment, and historical symptoms.

7. **Persistence or functional impact — `impact_persistence`: 0, 1, or 3 points**  
   **No separate PHQ-8 item.** Award **1** when current low mood or anhedonia explicitly persists for weeks or recurs, or when symptoms mildly interfere with daily life. Award **3** for clear current impairment, such as inability to work or study, neglect of basic self-care, severe withdrawal, or inability to manage ordinary tasks because of emotional symptoms.  
   **Against:** duration of sleep or fatigue alone; unemployment, financial hardship, conflict, or physical limitation without demonstrated emotional impact; impairment confined to a past episode.

8. **Recent clinical corroboration — `clinical_corroboration`: 0, 1, or 2 points**  
   **No separate PHQ-8 item.** Award **1** for a recent professional depression diagnosis, current depression-focused treatment or antidepressant use, or a recent depressive episode. Award **2** for a recent depression-related hospitalization or suicide crisis or attempt.  
   **Against:** remote or resolved history, self-suspected diagnosis, an unattended referral, treatment solely for anxiety, PTSD, or bipolar disorder, and sleep medication alone. Suicidality is severity evidence, not itself a PHQ-8 item.

## Scoring procedure

1. Score every criterion at its highest supported level; use zero when evidence is absent or solely historical.
2. Do not count the same symptom twice across symptom criteria. Functional impact and clinical corroboration may add points when they supply distinct severity information.
3. Cheerfulness, laughter, hobbies, relationships, coping, faith, denial of diagnosis, minimization, and external explanations do not erase points for independently reported symptoms.
4. Sum the eight scores. **Depressed if `total >= 5`; otherwise Non-depressed.** Diagnosis and treatment are not required, and there are no exceptions to this rule.

## Misleading cues

- **Often over-weighted:** remote diagnoses, past self-harm or hospitalization, trauma, PTSD or bipolar diagnoses, and former medication or therapy without current symptoms.
- Current self-labels, medication, or treatment **alone** were also unreliable, particularly when mild, improving, or managed.
- Financial or occupational stress, bereavement, family conflict, physical illness, anxiety, worry, irritability, anger, mood variability, and racing thoughts frequently occurred without the Depressed label.
- Sleep problems or fatigue alone were nonspecific. Loneliness, shyness, procrastination, avoidance, regret, vague answers, sighs, and apparently flat delivery were weak substitutes for reported symptoms.
- **Often under-weighted:** minimized current sadness, several modest symptoms across different domains, persistent trauma-related sleep disruption, and fatigue or concentration problems attributed to physical causes or schedules. Positive affect and resilient functioning sometimes coexisted with the Depressed label.

## Required output

Output only one JSON object:

{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
