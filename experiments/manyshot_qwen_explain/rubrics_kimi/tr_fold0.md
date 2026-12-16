# Depression-screening rubric

Score the participant’s **current or recent state**, ordinarily the past several weeks. Distinguish active symptoms from remote history, understandable reactions to stressors, and limitations imposed solely by health or circumstances.

## Criteria

**1. `anhedonia` — 0–3 points; PHQ-8 item 1.**  
Look for reduced interest, pleasure, anticipation, or emotional reward. **For:** 1 = partial or uncertain reduction; 2 = clear current loss across several activities, or most activities performed only from obligation; 3 = near-global inability to enjoy anything, supported by behavior or repeated statements. **Against:** boredom or monotony alone, difficulty remembering a happy occasion, loss of one activity solely through illness or practical constraints, or several retained sources of genuine enjoyment. One remaining source of pleasure does not erase an otherwise clear decline.

**2. `mood_hopelessness` — 0–2 points; PHQ-8 item 2.**  
Look for current sadness, emptiness, frequent crying, emotional blunting, helplessness, or hopelessness. **For:** 1 = repeated and more than a fleeting reaction; 2 = pervasive, persistent, difficult to relieve, or accompanied by a globally bleak outlook. **Against:** past-only distress, anxiety or irritability without low mood, or sadness limited to one dispute and clearly lifting. Grief can count when it becomes sustained and generalized; it need not be causeless.

**3. `functional_decline` — 0–3 points; no separate PHQ-8 item, but supports items 1, 4, 7, and 8.**  
Look for a change from the participant’s baseline caused by low motivation, energy, or concentration. **For:** 1 = clear new task-initiation problems or reduced performance; 2 = repeated failure to manage household, work, study, or daily responsibilities; 3 = severe impairment in hygiene, self-care, getting out of bed, or other essential tasks. **Against:** ordinary procrastination, completing tasks despite distress, routine tiredness after work, or limitations fully explained by physical incapacity, caregiving, or lack of time.

**4. `social_withdrawal` — 0–1 point; PHQ-8 item 1.**  
**For:** 1 = current active avoidance, cancelled plans, or withdrawal because contact is no longer desired or feels too effortful. **Against:** objective isolation without avoidance, rejection by others, or withdrawal explained solely by relocation, caregiving, health, or controlling circumstances.

**5. `negative_self_evaluation` — 0–2 points; PHQ-8 item 6.**  
**For:** 1 = explicit current worthlessness, uselessness, failure, excessive guilt, self-blame, or feeling like a burden; 2 = repeated, global, or severe self-condemnation. **Against:** regret over a decision, hurt after criticism, feeling unappreciated, perfectionism alone, or frustration about lost physical abilities.

**6. `sleep_appetite` — 0–1 point; PHQ-8 items 3 and 5.**  
**For:** 1 = a clear, persistent current change in sleep or appetite, including marked insomnia, hypersomnia, or substantially altered eating. **Against:** one poor night, a vague historical complaint, or an unchanged long-standing pattern.

**7. `energy_cognition_psychomotor` — 0–2 points; PHQ-8 items 4, 7, and 8.**  
**For:** 1 = one clear persistent symptom: unusual fatigue, impaired concentration or decision-making, or marked slowing/agitation; 2 = several such symptoms or severe functional impact. **Against:** nonspecific tiredness, work or caregiving exhaustion alone, physical weakness alone, or forgetfulness without a demonstrated current impact.

**8. `persistence_breadth` — 0–2 points; no separate PHQ-8 item.**  
**For:** 1 = symptoms persist for several weeks, recur, or represent clear recent worsening; 2 = persistence plus concrete symptoms in at least two domains, such as mood, pleasure, functioning, social behavior, sleep, or cognition. **Against:** one brief reactive episode, resolved history, stable personality traits, or merely numerous stressors. Repetition across both positive and negative interview sections supports this criterion **(dataset-specific)**.

**9. `self_harm` — 0 or 3 points; no PHQ-8 item, but related to PHQ-9 item 9.**  
**For:** 3 = clear current suicidal thinking, self-injury, or a wish that death would provide escape or relief. **Against:** fear of death, abstract comments about mortality, or resolved past ideation without a current report.

**10. `clinical_episode` — 0–1 point; no PHQ-8 item.**  
**For:** 1 = the participant explicitly identifies a current depressive episode/recurrence, or current psychiatric treatment coincides with active symptoms. **Against:** medication, past hospitalization, or treatment history alone, particularly when the participant reports improvement or stability.

## Scoring procedure

1. Score every criterion in order; use 0 when evidence is absent or too ambiguous. Do not award points for stressors themselves.
2. A fact may support its relevant symptom and `persistence_breadth`, but not several different symptom criteria.
3. Positive events, hobbies, family joy, optimism, and apparent resilience never subtract points. They only limit a criterion they directly contradict and must not erase other well-supported current symptoms.
4. Sum all ten scores. **Depressed if the total is 5 or higher; Non-depressed if it is 4 or lower.** Apply no exceptions or overrides.

## Misleading cues to avoid

- Severe bereavement, trauma, abuse, caregiving, illness, financial hardship, divorce, and family conflict frequently produced false positives when event severity replaced symptom assessment.
- Panic, palpitations, trembling, nausea, pain, compulsive cleaning, need for control, anger, irritability, and sensitivity to criticism were inconsistent markers unless accompanied by a depressive symptom cluster.
- Medication use, psychiatric care, reduced crying after treatment, and remote severe episodes did not establish current depression.
- Explicit unhappiness, pessimism, regret, feeling depleted, having no plans, or describing life as monotonous was not sufficient by itself. Even broad claims of anhedonia or avolition occasionally occurred below the Depressed threshold, so seek concrete convergence.
- A busy routine, good functioning, current enjoyment, optimism, reported improvement, denial of distress, and absence of suicidal ideation did not reliably exclude depression.

The response must contain exactly one JSON object and no surrounding text:

{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
