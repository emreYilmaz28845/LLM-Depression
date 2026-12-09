# Depression-screening rubric

**Target:** Estimate whether current symptoms are consistent with **PHQ-8 ≥ 10**, not whether depression has ever occurred. Prioritize the participant’s current or recent state, roughly the last few weeks. Ongoing patterns count unless clearly resolved; do not require an exact time window to be stated. Specific symptom reports take precedence over general demeanor, but no single cue determines the label.

## Criteria

| Criterion | What to look for; evidence for and against | PHQ-8 item | Points |
|---|---|---|---|
| **current_low_mood** | **1:** Mild, qualified, or intermittent current sadness, feeling down, or self-labelling as depressed. **2:** Repeated, persistent, or marked depressed mood, sadness, emptiness, emotional pain, or despair. **Against:** Anxiety or irritability alone, ordinary situational upset, and remote/resolved episodes. | 2 | 0–2 |
| **anhedonia_drive** | **1:** Reduced interest, pleasure, motivation, or drive. **2:** Broad loss of enjoyment/interest, or abandonment of usual activities because interest has disappeared. **Against:** A single neglected hobby, lack of time, or preserved enjoyment. Occasional enjoyment does not erase an explicit broader loss. | 1 | 0–2 |
| **sleep** | **1:** Recurrent insomnia, hypersomnia, or non-restorative sleep. **2:** Severe or pervasive disruption: very little sleep, sleeping most of the day, long-standing nightly disruption, or medication needed for basic sleep. **Against:** Good sleep; isolated or resolved problems; disruption adequately explained by noise, work schedule, caregiving, pain, or another temporary external cause. | 3 | 0–2 |
| **energy_appetite** | Award **1** for persistent fatigue, lethargy, or low energy, and **1** for a clear appetite, eating, or weight change. **Against:** Minor tiredness, or fatigue/appetite change adequately explained by sleep deprivation, physical illness, medication, or an demanding schedule. | 4, 5 | 0–2 |
| **self_worth_hopelessness** | **1:** Recurrent guilt, self-criticism, feelings of failure, or depressive rumination extending beyond one event. **2:** Worthlessness, helplessness, feeling burdensome or useless, or generalized hopelessness. **Against:** Event-specific regret, ordinary frustration, and intact self-worth. | 6; hopelessness also supports 2 | 0–2 |
| **cognition_psychomotor** | **1:** Clear current concentration difficulty, foggy or disordered thinking, or marked agitation/slowing. **Against:** Minor distractibility; racing or intrusive thoughts better explained by anxiety, PTSD, ADHD, bipolar symptoms, or a medical condition. | 7, 8 | 0–1 |
| **function_withdrawal** | **1:** Symptom-linked reduction in work, self-care, social activity, or daily participation, including depressive withdrawal. **2:** Inability to perform basic tasks, work, or maintain major daily roles because of symptoms. **Against:** Stressors, unemployment, loneliness, shyness, or avoidance without demonstrated symptom-related impairment. | No direct item | 0–2 |
| **clinical_course** | **1:** Current/recent depression diagnosis or treatment, a recent episode with residual symptoms, or ongoing mental-health care accompanying otherwise scored depressive symptoms. **Against:** Remote or resolved history, self-diagnosis alone, or treatment solely for anxiety, trauma, anger, or another condition. | No direct item | 0–1 |
| **crisis** | **2:** Current suicidal ideation or self-harm, a recent attempt, or recent hospitalization for depression or a mental-health crisis. **Against:** Remote history alone, trauma without current crisis, or psychosis without depressive evidence. | None; PHQ-8 omits item 9 | 0 or 2 |

## Scoring procedure

1. Score every criterion at the highest level directly supported by the transcript; otherwise score **0**.
2. Use each symptom in its most direct criterion. Functioning, clinical course, and crisis may add points because they represent separate evidence.
3. Do not infer symptoms from stressors, diagnoses, vague answers, or interviewer behavior. Do not remove points for laughter, coping, social activity, or global claims of happiness.
4. Sum all nine scores. **Total ≥ 3: Depressed. Total 0–2: Non-depressed.** Since every criterion scores at most 2, a positive classification requires more than one isolated finding.

## Misleading cues to avoid

- **Over-weighted:** Mild or tentative self-labelling; remote diagnoses, therapy, medication, hospitalization, self-harm, or suicidal history; and current treatment without current symptoms.
- **Over-weighted:** Trauma, grief, financial or employment problems, incarceration, illness, and other major stressors without a current symptom pattern.
- **Over-weighted:** Anxiety, worry, irritability, anger, loneliness, regret, racing thoughts, substance use, or avoidance by themselves.
- **Over-weighted:** Minor sleep problems and fatigue, especially when externally or medically explained.
- **Under-weighted:** Specific current symptoms accompanied by minimization, normalization, external attribution, or denial of a formal diagnosis.
- **Under-weighted:** Severe sleep disruption, helplessness, loss of interest, exhaustion, or withdrawal in someone who nevertheless appears positive, functional, humorous, spiritually engaged, or socially active.
- A sparse transcript is missing evidence, not affirmative evidence of either label.

## Required output

Use the nine criterion names above as keys. Return only one JSON object:

{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
