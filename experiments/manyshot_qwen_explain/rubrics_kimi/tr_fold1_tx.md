## Additive depression-screening rubric

Score the participant’s **current or recent state**, prioritizing the last weeks and months. Use earlier life events mainly to establish baseline, onset, recovery, or recurrence. The central pattern is **generalized low mood or reduced pleasure plus behavioral change and persistence**, not the amount of adversity reported.

### Criteria

**1. Present low mood or anhedonia — 0–3 points; PHQ-8 items 1–2**  
Look for generalized unhappiness, emotional flattening, or diminished pleasure. **For:** 3 = nothing or almost nothing is enjoyable, life feels like mere obligation, or happiness has been absent for months; 2 = frequent sadness/crying or clearly reduced pleasure with some exceptions; 1 = situational unhappiness or sparse positive affect without a global claim. **Against:** 0 = sadness is past-only or enjoyment remains broadly intact. One pleasant event does not negate an explicit global statement.

**2. Avolition and daily-function loss — 0–3 points; PHQ-8 items 1, 4, 8**  
Look for reduced initiation, persistence, self-care, household activity, work, or study. **For:** 3 = major collapse, staying in bed most of the day, neglecting hygiene, or doing only forced essentials; 2 = marked activity reduction, severe procrastination, or functioning only with great effort; 1 = occasional delays or wanting to withdraw while obligations are still met. **Against:** 0 = preserved functioning or limitations explained entirely by health, pain, caregiving, money, or logistics. Compulsive overactivity is not avolition.

**3. Current episode and change from baseline — 0–3 points; no direct PHQ-8 item**  
Compare present mood and activity with the person’s former self. **For:** 3 = broad, sustained decline over months without recovery; 2 = clear decline over several weeks or recurrent episodes with incomplete recovery; 1 = current complaints with unclear onset or stable long-term discontent. **Against:** 0 = resolved past episodes or clear current recovery with little residual impairment. The duration of a stressor alone does not establish an episode.

**4. Social withdrawal or reduced engagement — 0–2 points; PHQ-8 item 1**  
**For:** 2 = new avoidance of people or outings because of low desire, fear, exhaustion, or feeling unable to cope; 1 = reduced contact or loneliness while maintaining some relationships. **Against:** 0 = active social engagement, preferred solitude, or isolation caused only by caregiving, health, distance, or work. Having few friends is insufficient by itself.

**5. Negative self-evaluation or hopelessness — 0–3 points; PHQ-8 item 6**  
**For:** 3 = global worthlessness, being a burden, pervasive failure/self-blame, or conviction that nothing can improve; 2 = clear guilt, inadequacy, or hopelessness in one major domain; 1 = regret, self-doubt, feeling unloved, or excessive responsibility. **Against:** 0 = practical worries or anger at others without self-devaluation. Hopelessness itself has no separate PHQ-8 item.

**6. Sleep, appetite, and energy change — 0–3 points; PHQ-8 items 3–5**  
**For:** 3 = several current changes or one severe change, such as sleeping most of the day or markedly reduced eating; 2 = clear insomnia, hypersomnia, appetite/weight change, or fatigue affecting activity; 1 = one mild symptom or prominent anxiety-related bodily symptoms. **Against:** 0 = symptoms adequately explained by aging, physical illness, pain, shift work, or workload without accompanying psychological change.

**7. Concentration or psychomotor change — 0–2 points; PHQ-8 items 7–8**  
**For:** 2 = repeated forgetfulness, indecision, blanking, slowed thinking, or agitation/retardation that interferes with tasks; 1 = mental fog or distractibility with limited impact. **Against:** 0 = no evidence, or complaints attributable solely to pain or physical illness.

**8. Rumination, anxiety, or irritability — 0–2 points; no PHQ-8 item**  
**For:** 2 = persistent intrusive rumination, panic, trauma re-experiencing, broad trigger sensitivity, or anger with loss of control; 1 = recurrent stressor-linked worry, tension, or irritability. **Against:** 0 = transient justified annoyance, ordinary empathy, or worry that remains circumscribed. Keep this low-weight because it is nonspecific.

**9. Current death wish or self-harm — 0–2 points; no PHQ-8 item**  
**For:** 2 = current suicidal ideation, wishing death would bring relief, or recent self-harm; 1 = an ambiguous passive wish to escape or disappear. **Against:** 0 = past attempts or self-harm without current ideation. Do not infer suicidality merely from help-seeking or severe adversity.

### Scoring procedure and decision rule

1. For each criterion, assign the highest level directly supported by the transcript; otherwise assign 0. Never subtract points.
2. Use the “against” evidence to avoid scoring inferred symptoms. Do not reuse one statement across criteria unless it demonstrates genuinely separate features, such as both staying in bed and sleeping excessively.
3. Sum all nine scores; maximum = 23.
4. **Total ≥ 6: Depressed. Total ≤ 5: Non-depressed.** This threshold was calibrated to the supplied set, approximately 69% of which was Depressed, and requires a cluster rather than one dramatic cue. Do not adjust it case by case.

## Misleading cues to avoid

- **Adversity is not a score by itself.** Bereavement, abuse, divorce, infertility, caregiving, financial hardship, and relatives’ addiction or illness occurred in both groups.
- **History and treatment are not current symptoms.** Past hospitalization, suicide attempts, medication, or psychiatric help-seeking can occur with either label; current improvement and residual symptoms matter more.
- **High functioning is not proof of Non-depressed.** Some Depressed participants maintained work, childcare, punctuality, faith, gratitude, and momentary enjoyment.
- **Positive memories and activities are not universal safeguards.** Conversely, difficulty recalling a happy event may reflect memory, interviewing style, or temperament rather than anhedonia.
- **Fatigue, procrastination, hypersomnia, and reduced grooming can be physical or situational.** Require accompanying psychological change or a broader cluster.
- **Solitude is not necessarily withdrawal, and sociability is not necessarily well-being.** Distinguish preferred solitude and practical restrictions from emotionally driven avoidance.
- **Anxiety, panic, irritability, obsessive cleaning, crying, and sensitivity to criticism are nonspecific.** Do not let them outweigh preserved mood and functioning.
- **(dataset-specific)** Do not score the balance of the positive and negative question sets: sparse positive answers occurred in Non-depressed participants, while some Depressed participants gave rich, socially engaged positive answers.

## Output format
Return exactly one JSON object and nothing else:
{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
