## Depression-screening rubric

Score **current/recent depressive symptom burden**, prioritizing the last few weeks. These are additive screening points, not PHQ-8 item scores. Use 0 when evidence is absent, purely historical, or contradicted as described below.

### Criteria

1. **Current depressed mood — `current_mood` (0–2; PHQ-8 item 2)**  
   Look for the participant’s own sadness, misery, emotional pain, or depressive relapse. **1:** mild, occasional, or poorly elaborated low mood, including a current depression self-label with little corroboration. **2:** persistent/recurrent current low mood or clear recent worsening. **Against:** only anxiety, irritability, stress, or a situation described as depressing; remote episodes; stable current mood without contradictory evidence.

2. **Loss of pleasure, interest, or engagement — `anhedonia_withdrawal` (0–2; PHQ-8 item 1)**  
   Look for reduced enjoyment, drive, hobbies, or social engagement. **1:** diminished pleasure, activities becoming effortful, emotional flatness, seclusion, or reduced participation. **2:** near-complete inability to enjoy anything or marked abandonment of valued activities with withdrawal. **Against:** broadly intact enjoyment and engagement; shyness, loneliness, or preferred solitude without lost interest; past-only withdrawal. One pleasant event does not negate explicit generalized anhedonia.

3. **Sleep and energy disturbance — `sleep_energy` (0–2; PHQ-8 items 3–4)**  
   **1:** recurrent insomnia, hypersomnia, unrefreshing sleep, tiredness, or lethargy. **2:** severe/persistent sleep disruption, sleeping most of the day, or marked sleep and daytime-energy impairment together. **Against:** good current sleep/energy or a clearly brief, fully explained disruption. Busy schedules, pain, illness, caregiving, and excitement are alternative explanations, not automatic proof either way.

4. **Functional or cognitive impact — `function_concentration` (0–2; PHQ-8 item 7 plus general impairment)**  
   **1:** current concentration problems, disorganized thinking, reduced productivity, disrupted routines, or everyday tasks becoming substantially harder. **2:** symptoms currently prevent ordinary work, study, self-care, or functioning, or recently caused work/school cessation. **Against:** preserved functioning; unemployment or adversity alone; impairment solely from physical/external causes; past-only impairment.

5. **Hopelessness, worthlessness, or self-harm — `negative_cognition_self_harm` (0–2; PHQ-8 item 6; self-harm is not a PHQ-8 item)**  
   **1:** persistent guilt, shame, harsh self-criticism, inadequacy, or feeling useless or burdensome. **2:** current hopelessness/worthlessness, wishing not to live, or recent suicidal ideation/attempt. **Against:** ordinary regret, guilt about one specific incident, or remote resolved suicidal history without current negative cognition.

6. **Appetite or psychomotor change — `appetite_psychomotor` (0–1; PHQ-8 items 5 and 8)**  
   **1:** current overeating/undereating, substantial weight change, or marked psychological agitation/slowing. **Against:** stable appetite/weight, a convincing physical explanation, or nonspecific restlessness/irritability alone.

7. **Episode timing and coherence — `episode_course` (0–2; no direct PHQ-8 item)**  
   **1:** current/recent symptoms are intermittent, improving, or unclear in timing or duration. **2:** several symptoms form a sustained current/recent episode, a clear change or relapse, or chronic symptoms with recent worsening. **0:** only remote/resolved history, stable personality traits, or isolated non-depressive distress.

8. **Current clinical corroboration — `current_clinical_care` (0–1; no PHQ-8 item)**  
   **1:** a recent depression-specific diagnosis, medication, therapy, or hospitalization presented as relevant to the current/recent episode. **Against:** remote resolved diagnoses, unspecified counseling, or treatment solely for anxiety, PTSD, bipolar disorder, pain, or another condition. Never infer symptoms from treatment alone.

### Scoring procedure

1. Read the entire participant transcript and separate **current/recent**, **past/resolved**, and **unclear-timing** statements.
2. Assign each criterion its highest supported score. Require participant evidence; do not diagnose from stressor severity, sighs, laughter, vocabulary, or interviewer suggestions.
3. Sum all eight scores. **Depressed if `total >= 5`; otherwise Non-depressed.** Five points generally requires a severe current feature plus episode evidence, or several milder current features. No single stressor, sleep complaint, self-label, or old diagnosis is sufficient.
4. In the explanation, identify the strongest current evidence, timing, and any important historical or nonspecific evidence that received no points.

**(DAIC-specific)** Direct interview prompts about sleep, guilt, diagnosis, therapy, and recent happiness are not a PHQ-8 administration. An opening statement of well-being or one happy recollection is evidence, not a verdict.

### Misleading cues to avoid

- **Over-weighted:** lifetime diagnoses, self-diagnosis, distant hospitalization or suicidality, current treatment without current symptoms, trauma, grief, financial/legal/medical adversity, unemployment, regret, anger, anxiety, and isolated sleep or fatigue complaints.
- **Under-weighted:** minimized but repeated low mood, helpless or trapped feelings, progressive seclusion, emotional flatness, reduced enjoyment, and sleep-maintenance problems.
- **Not reliable exclusions:** cheerful openings, humor, faith, hobbies, social support, productivity, recent happy events, lack of treatment, denial of suicide, or claims that symptoms are manageable. Conversely, do not manufacture depression from these positive features alone.

Return only:

```json
{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
```
