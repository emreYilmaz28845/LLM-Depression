## Depression-screening rubric

Screen for a **current, persistent, multi-domain depressive pattern**, not for distress alone. Base scores on the participant’s explicit reports and clearly described behavior, rather than inferences from their life circumstances.

### Criteria

**1. Current anhedonia — 0–3 points; PHQ-8 item 1**  
Look for reduced interest or pleasure relative to the person’s usual self. Award **1** for reduced enjoyment in one or a few activities, **2** for clear loss across several activities or doing activities mainly from obligation, and **3** for generalized inability to experience joy, including during normally positive events.  
**Against:** boredom or monotony alone, inability to perform an activity because of health or caregiving, remote/resolved loss of interest, or merely struggling to recall a happy occasion. Some preserved enjoyment argues against a score of 3, but does not erase an explicitly described partial loss.

**2. Persistent low mood or hopelessness — 0–2 points; PHQ-8 item 2**  
Award **1** for current intermittent or mainly event-linked sadness, unhappiness, emptiness, or frequent crying. Award **2** for persistent/generalized low mood, pronounced emptiness, or a hopeless view of the future.  
**Against:** grief, worry, anger, irritability, anxiety, regret, or relationship dissatisfaction without a broader current mood disturbance; past pessimism or distress alone.

**3. Motivational and functional decline — 0–3 points; related to PHQ-8 items 1 and 4**  
Award **1** for procrastination or reduced motivation while tasks are generally still completed, **2** for a clear current decline in household, work, study, or self-care functioning, and **3** for marked difficulty with basic hygiene, getting out of bed, preparing food, or maintaining a minimal routine.  
**Against:** stable functioning, tiredness with responsibilities preserved, an isolated unfinished task, or limitations adequately explained by physical illness, pain, hospitalization, or external constraints.

**4. Negative self-evaluation or current self-injury — 0–2 points; PHQ-8 item 6 for self-evaluation**  
Award **1** for current guilt, inadequacy, worthlessness, feeling like a burden, or broad self-blame. Award **2** when these beliefs are severe/pervasive, or for current suicidal thinking, passive death wishes, or self-harm. Self-harm has no separate PHQ-8 item.  
**Against:** regret about a specific decision, body dissatisfaction, perfectionism, feeling unappreciated, interpersonal hurt, or remote suicide/self-harm history without current evidence.

**5. Sleep or appetite change — 0–1 point; PHQ-8 items 3 and 5**  
Award **1** for persistent current insomnia, hypersomnia, or a clear appetite/weight change.  
**Against:** one poor night, fatigue without a sleep change, or an isolated somatic complaint. Sleep disruption attributable to medication, pain, caregiving, or physical illness is weak evidence unless part of a broader pattern.

**6. Energy, concentration, or psychomotor change — 0–1 point; PHQ-8 items 4, 7, and 8**  
Award **1** for persistent current low energy, marked concentration difficulty, or clear psychomotor slowing/restlessness.  
**Against:** ordinary exhaustion after work or caregiving, anxiety, panic, compulsive behavior, pain, blood-pressure symptoms, or other physical complaints alone.

**7. Volitional social withdrawal — 0–2 points; related to PHQ-8 item 1**  
Award **1** for repeatedly cancelling plans, avoiding contact, or staying home because of reduced desire or energy. Award **2** for broad withdrawal from relationships and previously valued activities as part of the current symptom pattern.  
**Against:** loneliness without avoidance, estrangement after conflict, lack of available friends, caregiving confinement, geography, illness, or a simple preference for solitude.

**8. Persistence and pervasiveness — 0–2 points; no separate PHQ-8 item**  
Award **1** for a current pattern whose duration is unclear or that remains confined to one situation. Award **2** for symptoms lasting weeks or months, recurring across contexts, marking a clear change from the usual self, or persisting despite positive events and usual coping.  
**Against:** a brief reaction, resolved history, sustained current improvement, or remote trauma without current symptoms.

### Scoring procedure

1. Separate current/recent evidence from past, resolved, or clearly improving episodes.
2. Score every criterion at the highest supported level. Evidence against a criterion lowers only that criterion; never subtract points.
3. Avoid counting the same statement twice unless it independently demonstrates two different features.
4. Add all eight scores; maximum **16**. Stressors, treatment, and history receive no independent points.
5. **Total 6 or higher: Depressed. Total 0–5: Non-depressed.** Apply this rule without overrides.

### Misleading cues to avoid

- Do not infer depression from the number or severity of bereavements, illnesses, financial problems, caregiving burdens, abuse, relationship conflicts, or other stressors.
- Anxiety, rumination, panic, irritability, emotional reactivity, compulsivity, loneliness, and event-specific crying were frequent false-positive cues.
- Medication, psychiatric care, hospitalization, help-seeking, and past depression or suicidality were unreliable when used alone, especially with current improvement.
- A single sleep complaint, mild procrastination, reduced housekeeping, or loss of interest in one activity is insufficient by itself.
- **(Dataset-specific)** Dominance of negative-set material or poor recall during happiness questions is not itself anhedonia.
- Conversely, gratitude, family enjoyment, hobbies, a busy routine, resilience, or a cheerful tone do not veto depression. Activities may be obligatory, coping-oriented, or only briefly rewarding. Do not dismiss explicit persistent symptoms merely because the participant attributes them to an external stressor—but do not infer hidden depression from positivity alone.

Output only:

{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
