# Depression-screening rubric

Assess the participant’s **current or recent state**: symptoms present at the interview or recurring during recent weeks or months. Remote experiences count only when the participant clearly describes them as continuing. Use the participant’s statements rather than inferring symptoms from the severity of life events.

## Criteria

### Current anhedonia
- **Question:** Does the participant describe a current loss or marked absence of interest or pleasure, either broadly or in activities previously enjoyed?
- **Yes:** Nothing or almost nothing brings enjoyment; activities are performed mainly from obligation; or previously enjoyed hobbies, socializing, or other activities no longer provide pleasure.
- **No:** Only one activity was dropped for practical or physical reasons; life is merely described as boring or monotonous; or happy memories are difficult to recall without an explicit loss of pleasure.
- **Related PHQ-8:** Item 1, little interest or pleasure.

### Depressed or empty mood
- **Question:** Does the participant describe current, persistent, or recurrent sadness, unhappiness, emptiness, misery, emotional numbness, or feeling depressed?
- **Yes:** This is presented as a general mood state rather than only a brief reaction to one dispute or event. Frequent crying counts when accompanied by this mood description.
- **No:** Only anxiety, irritability, anger, or emotional reactivity is reported; the distress is clearly bounded to one incident; or the sadness is entirely in the past.
- **Related PHQ-8:** Item 2, feeling down, depressed, or hopeless.

### Symptom-driven functional impairment
- **Question:** Are motivation, mood, energy, or concentration problems currently making routine responsibilities markedly difficult to start or complete?
- **Yes:** Basic self-care, household tasks, work, study, or other routine responsibilities are being abandoned, substantially neglected, or completed only with exceptional difficulty.
- **No:** Ordinary procrastination, tasks that feel unpleasant but are still completed, or limitations explained solely by caregiving, lack of time, external restrictions, or physical incapacity.
- **Related PHQ-8:** No separate item; this concerns functional impact.

### Active social withdrawal
- **Question:** Is the participant currently avoiding or reducing social contact because of low mood, lost interest, exhaustion, or a desire to be left alone?
- **Yes:** The participant avoids calls or visits, repeatedly cancels plans, stops previously valued social activities, or spends most of the time alone for these reasons.
- **No:** Isolation results only from geography, estrangement, caregiving, illness, other people withdrawing, or lack of available companions.
- **Related PHQ-8:** Can support item 1 when it reflects lost interest; otherwise no separate item.

### Vegetative or psychomotor change
- **Question:** Is there a current, persistent, or recurrent change in sleep, appetite, energy, or psychomotor speed?
- **Yes:** Marked insomnia or hypersomnia, substantial appetite change, pervasive fatigue or low energy, or clear slowing or agitation.
- **No:** A single poor night, ordinary tiredness, nonspecific physical complaints, or a change attributed solely to physical illness or medication effects.
- **Related PHQ-8:** Items 3, 4, 5, and 8. These together constitute only this one criterion.

### Negative self-worth
- **Question:** Does the participant currently describe themselves as worthless, a failure, a burden, excessively guilty, or persistently self-blaming?
- **Yes:** There is an explicit negative evaluation of the self or guilt exceeding reasonable responsibility for events.
- **No:** Only regret about decisions, feeling unappreciated or rejected, sensitivity to criticism, or situational self-doubt is reported.
- **Related PHQ-8:** Item 6, feeling bad about oneself or like a failure.

### Hopelessness or self-harm
- **Question:** Does the participant express current hopelessness or meaninglessness about life or the future, an absence of positive future expectations, a wish to die, suicidal thinking, or self-harm?
- **Yes:** The future seems broadly pointless or unchangeable, life feels meaningless, or death or self-harm is mentioned.
- **No:** There is only worry about a particular problem, grief-related fear, frustration, entrapment, or a circumstantial lack of plans.
- **Related PHQ-8:** Item 9 for death or self-harm; hopelessness is closest to item 2.

### Cognitive impairment
- **Question:** Do current concentration or decision-making problems interfere with reading, work, study, conversation, or completing tasks?
- **Yes:** The participant describes a clear inability to focus or decide that causes activities to be abandoned or performance to decline.
- **No:** Only worry, rumination, intrusive thoughts, vague confusion, or forgetfulness without demonstrated interference is reported.
- **Related PHQ-8:** Item 7, trouble concentrating.

## Scoring procedure and decision rule

1. Answer all eight questions independently. Use **Yes** only when its definition is supported; otherwise use **No**.
2. A stressor does not disqualify an otherwise supported symptom, but the stressor itself is not a symptom.
3. One statement may support two criteria only when it demonstrates two distinct features, such as both losing pleasure in socializing and actively avoiding people.
4. Count the Yes answers. Every Yes has equal value.
5. Output **Depressed if `yes_count` is at least 2**; otherwise output **Non-depressed**.

## Misleading cues to avoid

- Bereavement, illness, caregiving, financial hardship, abuse, trauma, divorce, and family conflict occurred in both labels. Do not count stressors or their severity as depression evidence.
- Anxiety, panic, irritability, anger, crying after a dispute, compulsive behavior, dread, and somatic complaints were frequently misleading when they appeared without the criteria above.
- Psychiatric medication, treatment, or a remote depressive episode did not reliably establish the current label. Improvement during treatment also did not reliably establish Non-depressed.
- Do not infer anhedonia from monotony, reduced crying, a physically impossible hobby, or difficulty recalling a happy event. A sparse answer to a happiness prompt is especially insufficient **(dataset-specific)**.
- Do not infer worthlessness from regret, relationship conflict, or feeling unappreciated, or functional impairment from ordinary procrastination.
- Family enjoyment, hobbies, optimism, social activity, and a structured routine do not cancel explicit current symptoms; several truly Depressed participants retained these positives.
- Vivid descriptions of being exhausted, trapped, or emotionally damaged require accompanying symptom evidence rather than automatic classification.

## Required output

Return only one JSON object, using the eight criterion names above as keys:

{"criteria": {"<name>": "Yes" or "No", ...}, "yes_count": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
