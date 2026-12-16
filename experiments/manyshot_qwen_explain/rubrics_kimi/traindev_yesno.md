# Depression-screening rubric

## Evidence rules

Judge the participant’s statements, not the interviewer’s wording. For criteria 1–8 and 10, “current/recent” means ongoing at the interview or clearly recurring recently; a finished episode is not current evidence. Require explicit support: vague, fleeting, hypothetical, or purely situational remarks are normally **No**. Do not require a clinical diagnosis or exact PHQ wording.

A clear symptom still counts when the participant attributes it to work, noise, pain, physical illness, or another external cause. However, the stressor or explanation alone is not evidence of a symptom. Count each criterion at most once, and do not count the same evidence twice merely by renaming it.

## Criteria

### 1. Current low mood
**Question:** Does the participant describe a current or recently recurrent sad, depressed, empty, hopeless, or emotionally flattened state?

- **Yes:** Explicit ongoing low mood, emotional emptiness or flattening, or a clearly described current relapse.
- **No:** Remote history alone, brief ordinary sadness, irritability or anxiety without low mood, or merely wondering whether one might be depressed.
- **PHQ-8:** Item 2, depressed mood.

### 2. Anhedonia
**Question:** Does the participant describe a clear current reduction in interest or pleasure?

- **Yes:** Previously rewarding activities have lost their appeal, enjoyment is broadly absent, or ordinary activities feel like burdens because of lost interest.
- **No:** Temporary boredom, simply being less happy, inactivity due to lack of time, or social isolation without reported loss of interest or pleasure.
- **PHQ-8:** Item 1, little interest or pleasure.

### 3. Sleep disturbance
**Question:** Is there a clear current or recurrent problem with sleeping too little or too much?

- **Yes:** Repeated difficulty initiating or maintaining sleep, early waking, hypersomnia, or a marked recent sleep change.
- **No:** One bad night, nonproblematic short sleep, ordinary late-night habits, or vague sleep comments without a recurring problem.
- **PHQ-8:** Item 3, sleep.

### 4. Low energy
**Question:** Does the participant report recurrent current fatigue, exhaustion, lethargy, or low energy?

- **Yes:** Persistent or repeated tiredness, exhaustion, sluggishness, or lack of energy.
- **No:** Isolated tiredness after an unusual day, sleepiness without a broader problem, or irritability alone.
- **PHQ-8:** Item 4, energy.

### 5. Appetite or weight change
**Question:** Is there a clear current change in appetite, eating, or unintentional weight?

- **Yes:** Markedly increased or reduced appetite, recurrent overeating or undereating, or substantial unintentional weight change.
- **No:** Intentional dieting, stable eating and weight, or an isolated minor comment.
- **PHQ-8:** Item 5, appetite.

### 6. Worthlessness or despair
**Question:** Does the participant express current worthlessness, excessive guilt or shame, feeling like a failure, or explicit helplessness or hopelessness?

- **Yes:** Clear negative self-worth, pervasive guilt, feeling useless, or despair about coping or the future.
- **No:** Ordinary regret, frustration, self-pity, financial dissatisfaction, or situational worry without these cognitions.
- **PHQ-8:** Primarily item 6; hopelessness also supports item 2.

### 7. Cognitive or psychomotor change
**Question:** Is there a clear current concentration problem, disorganized or foggy thinking, indecision, or marked psychomotor slowing or agitation?

- **Yes:** Difficulty attending, reading, working, organizing thoughts, or making decisions; or conspicuous slowing or agitation.
- **No:** Worry, racing or intrusive thoughts alone, an ADHD diagnosis alone, fidgetiness attributed to anxiety, or merely restating fatigue.
- **PHQ-8:** Items 7 and 8.

### 8. Functional decline
**Question:** Have current symptoms produced a marked decline in daily functioning or withdrawal from usual activities or relationships?

- **Yes:** Stopping work or study, inability to manage basic tasks or self-care, substantial role impairment, or marked symptom-related withdrawal.
- **No:** Unemployment, financial stress, introversion, loneliness, or mild reduced productivity without demonstrated impairment.
- **PHQ-8:** No direct item; supports clinical significance.

### 9. Self-harm or crisis history
**Question:** Has the participant ever clearly disclosed suicidal ideation or attempts, self-harm, or psychiatric hospitalization for a mood crisis?

- **Yes:** Any such history, including passive wishes not to continue living; this criterion explicitly permits remote history.
- **No:** Trauma, anger, substance use, or institutionalization without these features.
- **PHQ-8:** No direct item; the self-harm item is omitted from PHQ-8.

### 10. Active clinical episode
**Question:** Is there recent clinical corroboration of depression together with symptoms that remain present?

- **Yes:** A recent depression diagnosis, current depression-specific medication or therapy, or recent mood-related hospital care, accompanied by ongoing symptoms.
- **No:** Remote or resolved treatment alone, self-diagnosis alone, clear recovery without current symptoms, or treatment solely for another disorder.
- **PHQ-8:** No direct item; corroborates an active episode.

## Scoring procedure

1. Read the entire participant transcript and distinguish current experiences from past episodes.
2. Answer every criterion **Yes** or **No**. Insufficient or ambiguous evidence is **No**.
3. Sum the Yes answers, from 0 to 10.
4. **Decision rule: output `Depressed` if `yes_count >= 3`; otherwise output `Non-depressed`.**

One or two nonspecific symptoms were common among non-depressed participants; three independent symptom or severity markers provided the better separation.

## Misleading cues to avoid

- **History mistaken for current illness:** Remote diagnoses, past treatment, family history, trauma, PTSD, bipolar disorder, and resolved episodes frequently produced false positives.
- **Stress mistaken for symptoms:** Unemployment, debt, grief, breakups, illness, incarceration, moving, and academic or career pressure are not sufficient. Anxiety, panic, worry, anger, irritability, regret, and loneliness are also nonspecific.
- **Isolated somatic complaints:** Sleep difficulty or fatigue alone was common in both groups. External attribution neither proves nor excludes depression.
- **Positive presentation used as a veto:** Claims of feeling fine, laughter, hobbies, social activity, achievements, future plans, coping skills, and good functioning sometimes coexisted with the Depressed label. Do not subtract these or let them erase explicit symptoms.
- **Minimization and self-labels:** Mild or hesitant depression language occurred in both groups. Conversely, denial of a diagnosis and absence of suicidal ideation did not rule out depression.
- **Impressionistic inference:** Sighs, laughter, vagueness, flat delivery, or apparent engagement are insufficient without participant-reported evidence.

## Required output

Return only this JSON structure, using the ten criterion names above:

{"criteria": {"<name>": "Yes" or "No", ...}, "yes_count": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
