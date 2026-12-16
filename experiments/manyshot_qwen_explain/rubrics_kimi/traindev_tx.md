# Depression-screening rubric

Use the participant’s meaning, not exact keywords, so the rubric can be applied after translation. Prioritize current or recent symptoms; remote history alone is weak evidence. For each criterion, assign the highest supported score. Use each piece of evidence only once, in its best-fitting criterion. Do not subtract points for happiness, coping, or social activity.

## Criteria

### 1. Current mood distress — PHQ-8 item 2
- **Look for:** Sadness, depression, emotional pain, emptiness, frequent crying, or persistent emotional flatness. Anxiety, irritability, and feeling overwhelmed are weaker, nonspecific forms of distress.
- **Points:** **0** = no current complaint or only past symptoms. **1** = mild/occasional low mood, flatness, anxiety, irritability, or overwhelm. **2** = explicit current sadness/depression, substantial emotional pain, or frequent crying. **3** = intense, persistent despair or anguish.
- **Against:** Stable positive or neutral mood without current complaints. Ordinary situational frustration should remain at 1, not 2.

### 2. Loss of interest, pleasure, or drive — PHQ-8 item 1
- **Look for:** Reduced enjoyment or motivation, social withdrawal, stopping customary activities, needing to force participation, or diminished ability to feel happy.
- **Points:** **0** = enjoyment and engagement remain intact. **1** = reduced drive, flatter pleasure, increased solitude, or activities require unusual effort. **2** = clear loss of interest/enjoyment or abandonment of usual activities. **3** = near-complete anhedonia or withdrawal.
- **Against:** Concrete current pleasure, hobbies, relationships, and goal-directed activity. One happy event does not erase a broader loss; likewise, an exaggerated global claim of never enjoying anything should be checked against described behavior.

### 3. Sleep disturbance — PHQ-8 item 3
- **Look for:** Difficulty falling or staying asleep, early waking, sleeping much more than usual, unrefreshing sleep, or recurrent nightmares.
- **Points:** **0** = normal sleep or a brief, clearly external disruption. **1** = mild, variable, longstanding, or incompletely explained sleep difficulty or bad dreams. **2** = persistent insomnia, hypersomnia, unrefreshing sleep, or recurrent nightmares. **3** = severe sleep loss, medication-dependent sleep, or a major change with daytime impairment.
- **Against:** Restful sleep; an isolated bad night; voluntary late nights, shift work, noise, or childcare producing a limited, explained problem.

### 4. Energy, appetite, and psychomotor change — PHQ-8 items 4, 5, and 8
- **Look for:** Fatigue, lethargy, exhaustion, marked appetite or weight change, or unusual restlessness/slowness.
- **Points:** **0** = normal energy and no relevant change. **1** = mild tiredness, reduced energy, appetite change, or restlessness. **2** = persistent fatigue/exhaustion, clear eating or weight change, or marked psychomotor change. **3** = severe depletion or physical slowing/agitation that interferes with routine activity.
- **Against:** Brief tiredness after exertion or a late night; dieting, body-image dissatisfaction, or weight goals without an actual appetite/weight change.

### 5. Negative self-evaluation and hopelessness — PHQ-8 item 6; hopelessness also relates to item 2
- **Look for:** Worthlessness, being a failure or burden, pervasive guilt/self-blame, helplessness, or believing nothing can improve.
- **Points:** **0** = no pathological self-evaluation. **1** = mild self-criticism, guilt, underachievement concerns, or situational helplessness. **2** = clear worthlessness, failure, pervasive self-blame, or global hopelessness. **3** = extreme self-condemnation or no perceived future.
- **Against:** Ordinary regret, specific mistakes, realistic self-criticism, or external problems without self-devaluation.

### 6. Concentration and everyday functioning — PHQ-8 item 7; role impairment has no separate PHQ-8 item
- **Look for:** Rumination, distractibility, forgetfulness, indecision, declining productivity, difficulty with ordinary tasks, or collapse of work, school, self-care, or social roles.
- **Points:** **0** = no relevant impairment. **1** = rumination, mild cognitive difficulty, or reduced productivity. **2** = clear concentration problems, inability to manage ordinary tasks, or marked role decline. **3** = basic self-care, work, or school functioning has largely broken down.
- **Against:** Ordinary procrastination, distraction, or stress without a meaningful change in functioning.

### 7. Current clinical course and treatment — No direct PHQ-8 item
- **Look for:** Recent depression diagnosis, depression-focused therapy, antidepressant treatment, recurrent episodes, or recent hospitalization with residual symptoms.
- **Points:** **0** = none, only a remote/resolved history, treatment for another condition, or a bare self-label. **1** = current/recent depression diagnosis, medication, therapy, or a recent episode with residual signs. **2** = recent hospitalization or a repeated/severe episode with continuing symptoms.
- **Against:** Old diagnoses or medication without current evidence; therapy solely for anxiety, trauma, relationship issues, or another condition.

### 8. Suicidality and self-harm — Outside PHQ-8
- **Look for:** Current wishes not to live, thoughts of self-harm, planning, recent self-harm, attempts, or suicide-related hospitalization.
- **Points:** **0** = none or only remote history without current ideation. **1** = current passive wish not to live or recent self-harm thoughts. **2** = active/recurrent ideation, planning, or recent self-harm. **3** = recent attempt or hospitalization for suicide risk.
- **Against:** No current ideation; do not treat a remote attempt as proof of a current episode.

## Scoring procedure and decision rule

1. Read the entire transcript and separate current/recent evidence from remote history.
2. Assign every criterion its highest supported score; unsupported criteria receive 0.
3. Sum all eight scores.
4. **Total ≥ 4: Depressed. Total 0–3: Non-depressed.** Use no other decision rule.

## Misleading cues to avoid

- **Remote illness is not current illness:** Past depression, dysthymia, bipolar disorder, PTSD, hospitalization, therapy, or suicide attempts often occurred in Non-depressed participants.
- **Self-labels are inconsistent:** Saying one is depressed, might be depressed, or was once diagnosed is insufficient alone. Denial of a formal diagnosis also does not rule out depression.
- **Happiness is not protective evidence to subtract:** Laughter, vacations, pride, affection, optimism, and recent happy events coexist with depression in several labelled cases.
- **Isolated sleep or fatigue complaints are common:** Work schedules, noise, parenting, pain, illness, and lifestyle can explain them. Conversely, persistent unrefreshing sleep combined with fatigue, cognitive difficulty, or reduced positivity was missed by the model in several Depressed cases.
- **Nonspecific stress is not enough:** Financial problems, unemployment, grief, caregiving, family conflict, trauma, physical illness, anger, and anxiety require depressive symptoms or functional change before receiving substantial weight.
- **Personality and interview style are weak cues:** Introversion, having no best friend, short answers, sighing, sniffing, or a flat conversational style is not sufficient.
- **Regret and underachievement are common:** Reserve higher self-worth scores for global failure, burden, or hopelessness rather than ordinary missed opportunities.
- **(DAIC-specific)** References to the virtual interviewer, questionnaire answers, or abbreviated responses to fixed prompts should not themselves be treated as symptoms. Answers about the last happy occasion are especially unreliable when used alone.

## Output format
Return exactly one JSON object and nothing else:
{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
