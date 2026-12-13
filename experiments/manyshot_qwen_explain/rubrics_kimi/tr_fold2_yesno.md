## Depression-screening rubric

Assess the participant’s **current or recent state**, using explicit statements or clearly described behavior. A past symptom counts only when the participant indicates that it continues. Answer **No** when evidence is absent, ambiguous, or merely inferred from a difficult life event.

### Criteria

1. **persistent_low_mood**
   - **Question:** Does the participant describe a current, sustained low or empty mood rather than only distress about an event?
   - **Yes:** Recurrent or persistent sadness, unhappiness, emptiness, emotional numbness, or frequent crying characterizes the recent baseline. Occasional happy moments may coexist.
   - **No:** Only a past episode, a brief reaction to one conflict, or anxiety, anger, or stress without sustained low mood.
   - **PHQ-8:** Item 2.

2. **loss_of_pleasure**
   - **Question:** Has the participant currently lost interest in or pleasure from previously valued activities or positive experiences?
   - **Yes:** Explicit loss of enjoyment or desire, activities performed mainly from obligation, or a broad inability to feel joy.
   - **No:** Merely doing less because of time, health, caregiving, cost, or opportunity; difficulty recalling a happy event; or a changed preference without lost pleasure.
   - **PHQ-8:** Item 1.

3. **low_energy_or_motivation**
   - **Question:** Does the participant report persistent current fatigue, heaviness, or loss of drive that makes activity unusually difficult?
   - **Yes:** Explicit exhaustion, low energy, wanting only to sleep, or needing exceptional effort to start or complete ordinary activities.
   - **No:** Ordinary tiredness, the presence of a stressor alone, or procrastination without an accompanying change in energy or drive.
   - **PHQ-8:** Item 4; motivation also overlaps Item 1.

4. **functional_or_social_decline**
   - **Question:** Is there a current decline in self-care, responsibilities, work or study, or social participation driven by withdrawal, low desire, or low energy?
   - **Yes:** A clear change such as neglected hygiene or household care, staying in bed, inability to perform usual tasks, repeated cancellations, or avoiding people.
   - **No:** Function remains broadly intact, or reduced activity is solely imposed by illness, caregiving, geography, finances, or another person’s restrictions.
   - **PHQ-8:** No direct item.

5. **hopelessness_or_helplessness**
   - **Question:** Does the participant express an enduring current sense that life or the future cannot improve, is meaningless, or is beyond their ability to cope?
   - **Yes:** Pervasive pessimism, absence of future goals, feeling trapped with no way out, or a global inability to manage ordinary life.
   - **No:** A specific worry, fear, regret, grief reaction, or external problem without that broader outlook.
   - **PHQ-8:** Item 2 for hopelessness; helplessness has no separate item.

6. **worthlessness_or_guilt**
   - **Question:** Does the participant currently view themself as worthless, a failure, a burden, or excessively guilty or self-blaming?
   - **Yes:** Persistent global negative self-evaluation, or guilt disproportionate to a specific responsibility.
   - **No:** Feeling unappreciated, rejected, or low in confidence, or regretting a particular life choice, without this broader self-evaluation.
   - **PHQ-8:** Item 6.

7. **sleep_or_appetite_change**
   - **Question:** Is there a clear, recurring current change in sleep or appetite/weight?
   - **Yes:** Persistent insomnia, hypersomnia, severely fragmented sleep, or marked appetite or weight change.
   - **No:** One isolated bad night, medication use alone, or pain, nausea, palpitations, and similar complaints without a sleep or appetite change.
   - **PHQ-8:** Items 3 and 5.

8. **cognitive_or_psychomotor_change**
   - **Question:** Does the participant report a marked current change in concentration, decision-making, or mental or physical speed?
   - **Yes:** Persistent concentration failure, severe indecision, pronounced slowing, or agitation that affects activity.
   - **No:** Rumination, worry, panic, forgetfulness alone, or ordinary disorganization.
   - **PHQ-8:** Items 7 and 8.

9. **current_self_harm_or_death_thoughts**
   - **Question:** Are there current or recent thoughts of death, wishes for life to end, suicidal thinking, or self-harm?
   - **Yes:** Clearly current or recent ideation or behavior.
   - **No:** A remote attempt or self-harm history, or risk merely inferred from trauma or distress.
   - **PHQ-8:** None; closest is PHQ-9 item 9, which PHQ-8 omits.

### Scoring procedure and decision rule

1. Read the entire transcript and answer all nine questions independently. Require participant-based evidence; do not stretch a criterion to reach the threshold.
2. Give each **Yes** a count of one and each **No** a count of zero. Positive experiences, coping, insight, or treatment do not cancel an otherwise supported Yes.
3. Sum the Yes answers.
4. Output **Depressed if `yes_count >= 3`; otherwise output Non-depressed**. Use no additional rules or adjustments.

### Misleading cues to avoid

- **Severity of life events:** Abuse, bereavement, divorce, illness, caregiving, financial hardship, and relationship conflict frequently appeared without the Depressed label. They are not symptoms by themselves.
- **History, treatment, or labels:** Past severe episodes, remote self-harm, medication, psychiatric care, help-seeking, and calling oneself depressed were unreliable when current improvement or stability was described.
- **Nonspecific distress:** Anxiety, panic, irritability, anger, pain, breathing discomfort, obsessions, compulsions, regret, and intense crying after one conflict did not reliably separate the labels.
- **Apparent withdrawal or impairment:** Isolation caused by caregiving, health, relocation, lack of opportunity, or another person’s control should not be confused with internally driven withdrawal. Monotony and ordinary procrastination were also weak cues.
- **Reassuring presentation:** A positive baseline, gratitude, enjoyable moments, routines, future plans, reflection, or active coping did not rule out depression. Current loss of energy and activity still counts.
- **Interview-format contrast (dataset-specific):** Negative answers within the positive question set support a criterion only when they explicitly describe a current symptom. Poor recall of a happy occasion alone is not anhedonia.

## Required output

{"criteria": {"<name>": "Yes" or "No", ...}, "yes_count": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
