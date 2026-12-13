# Depression-screening rubric

Score the participant’s **current or recent state**, not the severity of their life circumstances. Past symptoms count only when clearly still present or part of an unresolved recent episode. A stressor may trigger depression; do not exclude symptoms merely because they have an external explanation. Require explicit evidence or a clear paraphrase rather than inferring symptoms from adversity.

## Criteria

### 1. Low mood
- **Question:** Does the participant describe current or recently recurrent sadness, unhappiness, emptiness, or frequent crying that is difficult to shake?
- **Yes:** Persistent or repeated low mood, including when linked to grief, conflict, illness, or another stressor. **No:** Only anxiety, anger, stress, a single brief reaction, or resolved past sadness.
- **PHQ-8:** Item 2, feeling down, depressed, or hopeless.

### 2. Anhedonia
- **Question:** Has the participant currently lost or markedly reduced interest in, or pleasure from, activities, relationships, or events that normally matter to them?
- **Yes:** Activities feel like obligations, previously enjoyed pursuits are abandoned through lack of interest, or even welcome events bring no joy. **No:** Merely having fewer opportunities, boredom, or low motivation without reduced interest or pleasure. Enjoying one thing does not negate a broader loss.
- **PHQ-8:** Item 1, little interest or pleasure.

### 3. Functional decline
- **Question:** Is there a current, marked reduction from the participant’s usual ability to initiate or perform everyday activities?
- **Yes:** New difficulty getting out of bed, maintaining hygiene, cooking, cleaning, working, studying, or starting basic tasks because of depleted will, energy, or interest. **No:** Ordinary procrastination, tasks still being completed, resolved past impairment, or inactivity solely imposed by caregiving, physical restrictions, or another person.
- **PHQ-8:** No direct item; often accompanies Items 1 and 4.

### 4. Neurovegetative change
- **Question:** Does the participant currently report a clear change in sleep, appetite or weight, energy, or psychomotor speed?
- **Yes:** New insomnia or hypersomnia, substantial appetite or weight change, persistent fatigue or low energy, or marked slowing or agitation. One feature suffices. **No:** Ordinary tiredness, an isolated ache or panic symptom, or a stable physical limitation without such a change.
- **PHQ-8:** Items 3, 4, 5, and 8.

### 5. Negative self-appraisal
- **Question:** Does the participant currently describe themselves globally as worthless, a failure, a burden, or excessively guilty or blameworthy?
- **Yes:** Self-hatred, pervasive inadequacy, disproportionate guilt, or feeling they have failed themselves or their family. **No:** Regret about a decision, feeling unloved or unappreciated, situational embarrassment, or frustration with limitations alone.
- **PHQ-8:** Item 6, feeling bad about oneself or like a failure.

### 6. Hopelessness or helplessness
- **Question:** Does the participant currently convey pervasive despair that their life or future cannot improve, is meaningless, or offers no way out?
- **Yes:** Global pessimism, loss of future orientation through despair, or feeling completely trapped and unable to influence life. **No:** Realistic concern about a specific problem, wanting to leave a conflict, or frustration without despair.
- **PHQ-8:** Item 2 for hopelessness; helplessness has no separate item.

### 7. Cognitive change
- **Question:** Does the participant currently report new concentration, memory, or decision-making difficulty that interferes with activities?
- **Yes:** Clear recent inability to focus on reading, work, or tasks, consequential forgetfulness, confusion, or persistent indecision. **No:** Rumination or worry alone, vague forgetfulness, or difficulty recalling a particular memory without broader cognitive change.
- **PHQ-8:** Item 7, trouble concentrating.

### 8. Social withdrawal
- **Question:** Is the participant currently avoiding or cancelling contact or activities because they do not want to engage, lack energy, or feel emotionally shut down?
- **Yes:** Active avoidance of people, repeated cancellation, or a clear self-imposed reduction in social participation. **No:** Objective loneliness, estrangement, lack of available friends, or staying home solely because of caregiving, physical limitations, or external control.
- **PHQ-8:** No direct item; may reflect Item 1.

### 9. Self-harm or death ideation
- **Question:** Has the participant recently had thoughts of death as relief, suicidal ideation, or self-harming behaviour?
- **Yes:** Current or recent ideation or behaviour, even without a plan. **No:** A resolved historical attempt or self-harm episode, fear of death, or nonspecific distress.
- **PHQ-8:** None; PHQ-8 excludes the self-harm item.

### 10. Persistence and change
- **Question:** Has at least one current depressive feature persisted or recurred for several weeks, or is there a clear sustained decline from the participant’s usual self?
- **Yes:** A stated duration of weeks or months, repeated episodes, or a convincing current contrast with former functioning. **No:** Only stable personality traits or circumstances, isolated incidents, or resolved history.
- **PHQ-8:** No separate item.

## Scoring procedure

1. Read the entire transcript and distinguish current evidence from past history.
2. Answer every criterion **Yes** or **No**. Use **No** when evidence is absent or insufficient; do not reuse one vague complaint across several criteria without distinct supporting features.
3. Count all Yes answers equally.
4. Output **Depressed if `yes_count >= 4`**; otherwise output **Non-depressed**. Apply no additional exceptions.

## Misleading cues to avoid

- Bereavement, abuse, divorce, caregiving, financial hardship, and marital conflict are not sufficient by themselves; severe adversity occurred in both labels.
- Panic, generalized anxiety, obsessive behaviour, irritability, palpitations, nausea, pain, and other somatic complaints are not stand-alone depression evidence.
- Past hospitalization, suicide attempts, medication, therapy, help-seeking, or calling oneself “depressed” does not establish a current syndrome, particularly after reported recovery.
- Crying, pessimism, regret, loneliness, emotional sensitivity, fatigue, or procrastination alone can be situational. Conversely, an external trigger does not make a genuine symptom cluster non-depressive.
- Preserved routines, hobbies, gratitude, optimism, family enjoyment, or recent improvement must not veto symptoms that are still present. Denial of depression is likewise not decisive.
- **(dataset-specific)** Failure to recall a happy event in the positive interview section is not anhedonia unless the participant also describes an actual current loss of interest or pleasure.

## Required output

Output only one JSON object, using the criterion names above:

{"criteria": {"<name>": "Yes" or "No", ...}, "yes_count": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
