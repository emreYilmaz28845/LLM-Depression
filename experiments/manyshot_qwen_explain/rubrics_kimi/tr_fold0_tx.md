# Depression-screening rubric

Score the participant’s **current or recent experience**, not the amount of adversity in their life. The most useful distinction is a change from their usual self involving pleasure, motivation, functioning, and future thinking. Earlier trauma or illness counts only when its present effects are described.

## Criteria

### 1. Current low mood or emptiness
- **Look for / evidence for:** Persistent sadness, unhappiness, emotional pain, frequent crying, emptiness, or emotional numbness. Include global statements about life being joyless or dominated by suffering.
- **Evidence against:** Sadness limited to one identifiable event and clearly improving; ordinary grief; irritability without accompanying low mood.
- **PHQ-8:** Item 2.
- **Points:** 0 = absent; 1 = repeated current low mood or crying; 2 = persistent or broad unhappiness/emptiness; 3 = near-constant severe distress, frequent crying, or marked numbness.

### 2. Loss of interest or pleasure
- **Look for / evidence for:** Former pleasures no longer enjoyable; hobbies, achievements, relationships, or good news produce little response; activities are performed mainly from obligation. Compare with the participant’s previous self.
- **Evidence against:** Merely having no special happy event to report, poor recall, lack of time, or losing one activity while retaining genuine pleasure in others.
- **PHQ-8:** Item 1.
- **Points:** 0 = pleasure preserved; 1 = reduced pleasure or activity; 2 = several former pleasures lost or most activity feels obligatory; 3 = essentially global inability to enjoy anything.

### 3. Avolition and functional decline
- **Look for / evidence for:** New difficulty starting or finishing ordinary tasks; forcing oneself through chores, work, study, hygiene, or appointments; leaving activities unfinished; staying in bed or abandoning usual responsibilities.
- **Evidence against:** Long-standing procrastination, ordinary laziness, or limitations adequately explained by pain, physical disability, caregiving, or lack of time. High output does not negate severe effort if that effort is explicitly described.
- **PHQ-8:** Primarily item 1, with possible item 4 overlap.
- **Points:** 0 = no relevant change; 1 = increased effort, postponement, or cancelled optional activities; 2 = persistent marked difficulty with daily functioning; 3 = basic self-care, work/study, or household functioning has largely collapsed.

### 4. Social withdrawal
- **Look for / evidence for:** Avoiding invitations, cancelling plans, ignoring calls, withdrawing from previously enjoyed company, or becoming nearly isolated because of low mood or lack of motivation.
- **Evidence against:** Solitude by preference, a naturally small social circle, moving house, caregiving, health restrictions, or estrangement limited to a particular interpersonal conflict.
- **PHQ-8:** Item 1, indirectly.
- **Points:** 0 = no depressive withdrawal; 1 = clearly reduced contact; 2 = repeated avoidance or restriction to very few contacts; 3 = almost complete withdrawal.

### 5. Sleep, appetite, energy, or psychomotor change
- **Look for / evidence for:** New insomnia or hypersomnia, persistent exhaustion, major appetite change, or pronounced slowing/agitation. Note duration and functional consequences.
- **Evidence against:** Fatigue from work schedules, pain, physical illness, ageing, medication effects, or a brief illness. Do not treat every complaint of tiredness as depressive.
- **PHQ-8:** Items 3, 4, 5, and 8.
- **Points:** 0 = absent or adequately explained; 1 = one relevant current change; 2 = two changes or one marked persistent change; 3 = severe disruption in several areas.

### 6. Negative self-evaluation and guilt
- **Look for / evidence for:** Feeling worthless, inadequate, a failure, a burden, or broadly blaming oneself for one’s life or other people’s suffering.
- **Evidence against:** Regret about a particular decision, appropriate responsibility for a specific act, or situational self-doubt alongside intact general self-worth.
- **PHQ-8:** Item 6.
- **Points:** 0 = absent; 1 = domain-specific self-doubt or guilt; 2 = persistent broad failure, worthlessness, or burden beliefs; 3 = global self-condemnation.

### 7. Hopelessness and collapse of future orientation
- **Look for / evidence for:** Believing nothing will improve, having no dreams or plans, feeling permanently trapped, or being unable to imagine a worthwhile future.
- **Evidence against:** Pessimism about one solvable problem while retaining goals, plans, curiosity, or hope of recovery.
- **PHQ-8:** Item 2.
- **Points:** 0 = future orientation preserved; 1 = feeling stuck or pessimistic; 2 = persistent belief that improvement is impossible or that there is nothing to look forward to; 3 = the future feels meaningless or nonexistence seems preferable.

### 8. Rumination, indecision, and concentration failure
- **Look for / evidence for:** Uncontrollable repetitive thinking that disrupts sleep or activity, inability to read/study/work, severe indecision, or mentally going blank during ordinary tasks.
- **Evidence against:** Normal worry, anxiety without depressive impairment, distraction from devices, or memory complaints attributed to a medical condition.
- **PHQ-8:** Item 7.
- **Points:** 0 = no significant problem; 1 = recurrent hard-to-stop rumination or indecision; 2 = clear interference with sleep, work, or concentration; 3 = severe cognitive paralysis or disabling forgetfulness.

### 9. Death wishes and self-harm
- **Look for / evidence for:** Wanting to disappear, regarding death as relief, suicidal thoughts, urges to harm oneself, or self-harming behavior.
- **Evidence against:** Philosophical acceptance of mortality, fear of death, or grief-related longing for a deceased person without a wish to die.
- **PHQ-8:** No corresponding item; this is PHQ-9 item 9 territory.
- **Points:** 0 = absent; 1 = passive death wish; 2 = recurrent suicidal thoughts or self-harm urges; 3 = active suicidal ideation/planning or actual self-harm.

## Scoring procedure

1. Read the entire transcript and identify the participant’s baseline and current state.
2. Assign each criterion the highest level directly supported by statements or described behavior. Do not infer symptoms merely from diagnosis, medication, or life events.
3. Do not reuse one statement across criteria unless it demonstrates genuinely separate features.
4. Apply the “evidence against” guidance to avoid scoring circumstantial limitations as depression. Conversely, preserved work, hobbies, faith, humor, or family joy does not erase explicitly reported symptoms.
5. Sum all nine scores. **Depressed if total ≥ 6; Non-depressed if total ≤ 5.**

## Misleading cues to avoid

- **Adversity is not a score by itself.** Bereavement, abuse, divorce, financial hardship, caregiving, and serious illness occurred frequently in both labels.
- **Anxiety is not synonymous with depression.** Panic, irritability, anger, dread, trauma-related vigilance, and physical tension were common false-positive triggers.
- **Treatment history is weak evidence.** Medication, psychiatric appointments, past hospitalization, and earlier severe episodes occurred in currently Non-depressed participants; treatment also does not rule out current depression.
- **Functioning can be deceptive in both directions.** Punctuality, employment, social activity, hobbies, and completed chores sometimes concealed substantial distress. Conversely, reduced activity was often caused by pain, age, work, or caregiving.
- **Vague negativity is insufficient.** Having no memorable happy event, nostalgia, regret, loneliness, or dissatisfaction with marriage does not alone establish anhedonia.
- **Distinguish “cannot” from “cannot make myself.”** Physical weakness differs from wanting to act but lacking motivation; both may coexist.
- **Improvement and positive affect do not settle the label.** Saying things are better, laughing, or enjoying children or pets can coexist with a Depressed label.

The model must output exactly one JSON object in this form:

{"criteria_scores": {"mood": <0-3>, "anhedonia": <0-3>, "function": <0-3>, "withdrawal": <0-3>, "vegetative": <0-3>, "self_evaluation": <0-3>, "hopelessness": <0-3>, "cognition": <0-3>, "death_self_harm": <0-3>}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
