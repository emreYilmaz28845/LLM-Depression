# Depression-screening rubric

Assess the participant’s **current or still-active experience**. A clear recent decline counts; a resolved episode does not. The participant need not call their experience depression, but symptoms must not be inferred merely from difficult circumstances.

## Criteria

1. **low_mood**  
   **Question:** Does the participant describe current, repeated, or persistent sadness, unhappiness, emptiness, tearfulness, or emotional numbness?  
   **Yes:** The state is ongoing, recurrent, or general, even if triggered by an identifiable event. **No:** Anxiety, anger, or stress alone; one brief reaction; or sadness confined to the past.  
   **PHQ-8:** Item 2.

2. **anhedonia**  
   **Question:** Is there a current reduction in interest or pleasure that is general or affects several previously enjoyed activities?  
   **Yes:** Former pleasures feel unrewarding, activities are done mainly from obligation, or almost nothing currently brings enjoyment. **No:** Lack of time or opportunity, stopping one activity for practical or physical reasons, or past-only anhedonia.  
   **PHQ-8:** Item 1.

3. **avolition_functional_decline**  
   **Question:** Does low motivation or the participant’s mental state currently cause substantial difficulty with everyday tasks, self-care, work, study, or getting out of bed?  
   **Yes:** Neglected hygiene or chores, pervasive inability to start or finish tasks, or a clear decline from previous capability. **No:** Ordinary procrastination, external restrictions, or limitations attributable solely to physical illness or pain.  
   **PHQ-8:** None directly; related to items 1, 4, and 8.

4. **social_withdrawal**  
   **Question:** Is the participant currently avoiding social contact or losing the desire to communicate because of their emotional state, energy, or interest?  
   **Yes:** Repeatedly cancelling plans, avoiding calls or visits, staying home, or not wanting to see anyone. **No:** Loneliness alone, others ceasing contact, geographical or caregiving constraints, or conflict with one person while other relationships remain active.  
   **PHQ-8:** None directly; often associated with item 1.

5. **energy_psychomotor**  
   **Question:** Does the participant report persistent low energy, heaviness, mental or physical slowing, or marked restlessness?  
   **Yes:** Recurrent exhaustion or psychomotor change beyond normal exertion. **No:** Ordinary tiredness after work, temporary exhaustion, or symptoms clearly limited to a physical condition.  
   **PHQ-8:** Item 4 for energy; item 8 for psychomotor change.

6. **sleep_appetite**  
   **Question:** Is there a current, recurrent disturbance of sleep or a clear change in appetite or weight?  
   **Yes:** Ongoing insomnia, early waking, excessive sleep, or substantially increased or decreased eating. **No:** One isolated night, vague physical complaints, or a change clearly limited to illness or medication.  
   **PHQ-8:** Items 3 and 5.

7. **negative_self_evaluation**  
   **Question:** Does the participant currently describe themselves as worthless, useless, inadequate, a failure, or excessively guilty or self-blaming?  
   **Yes:** Explicit self-condemnation or persistent negative self-evaluation. **No:** Regret about a decision, feeling unappreciated or unloved, interpersonal hurt, or frustration with limitations without self-condemnation.  
   **PHQ-8:** Item 6.

8. **hopelessness_helplessness**  
   **Question:** Does the participant express current broad pessimism, despair about the future, meaninglessness, or an inability to cope or escape their situation?  
   **Yes:** A future that feels empty or impossible, pervasive helplessness, or loss of future orientation accompanied by despair. **No:** Specific worries about health, money, or relatives; fear alone; or a practical problem viewed as manageable.  
   **PHQ-8:** Item 2.

9. **cognitive_difficulties**  
   **Question:** Are current concentration, memory, or decision-making problems persistent enough to interfere with activities?  
   **Yes:** Repeated difficulty reading, working, studying, following tasks, or making decisions. **No:** Forgetfulness mentioned in passing or an interviewer’s suggestion without participant confirmation.  
   **PHQ-8:** Item 7.

10. **self_harm_death_ideation**  
    **Question:** Does the participant describe current or recently recurrent self-harm, suicidal thoughts, a passive wish to die, or life as not worth continuing?  
    **Yes:** The thoughts or behaviour remain active or have recently recurred. **No:** A remote attempt or episode with no indication of current recurrence.  
    **PHQ-8:** None; PHQ-8 omits the self-harm item.

11. **sustained_change**  
    **Question:** Do low mood or anhedonia occur together with reduced daily functioning over a sustained period, typically weeks or longer, or as a clear recent decline from the participant’s usual self?  
    **Yes:** Both elements are present and persistent or represent a definite change. **No:** A stressor merely lasted a long time, one brief episode occurred, the description concerns stable traits, or the episode is remote.  
    **PHQ-8:** None; this supplies duration and functional context.

## Scoring procedure

1. Read all participant answers. Use interviewer statements only as context, not as evidence of symptoms.
2. Answer every criterion **Yes** or **No**. Insufficient evidence means **No**. Do not turn one vague complaint of stress into several Yes answers.
3. **(dataset-specific)** If positive and negative topics are interviewed separately, examine both. Current loss of pleasure or motivation revealed while discussing positive topics still counts; isolated happy memories do not cancel it.
4. Count each Yes once. All criteria count equally, with no deductions for treatment, improvement, optimism, relationships, hobbies, or preserved routines.
5. **Decision rule: Depressed if `yes_count >= 3`; otherwise Non-depressed.** Apply this rule without exceptions.

## Misleading cues to avoid

- **Over-weighted:** Bereavement, trauma, abuse, divorce, illness, caregiving, financial hardship, and family conflict were common in both labels. They establish stress exposure, not depression by themselves.
- Anxiety, panic, irritability, anger, palpitations, pain, nausea, dizziness, and breathing sensations were frequently treated as depressive symptoms but did not separate the labels.
- Medication, psychiatric care, help-seeking, hospitalization, past self-harm, and previous severe episodes were unreliable when used without current symptoms.
- Stressor-specific crying, loneliness, feeling unsupported, regret about life choices, and physical or work-related exhaustion also produced false positives.
- **Under-weighted:** Improvement, optimism, gratitude, enjoyable family moments, hobbies, social activity, and an organized routine did not reliably exclude depression. Do not use them to erase current symptoms.
- Apathy, reduced drive, and a recent decline can be important even without dramatic sadness, explicit hopelessness, or the participant accepting a depression label.

## Required output

Return only this object, using every criterion name above and giving a 3–6 sentence explanation:

```json
{"criteria": {"<name>": "Yes" or "No", ...}, "yes_count": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
```
