# Depression-screening rubric

Screen for **current depressive symptoms**, not merely for a difficult life. Use the participant’s own statements and clearly described behavior, not speculation. Distinguish current/recent evidence from remote or resolved history. A stressor can both explain distress and coexist with depression; neither its presence nor a plausible explanation automatically cancels a symptom.

## Criteria

1. **Anhedonia or loss of interest — 0–2 points; PHQ-8 item 1.**  
   Look for current loss of pleasure or interest, including social or sexual interest. **For:** 1 = partial or domain-specific loss, activities performed mainly from obligation, or marked loss of desire; 2 = global joylessness or clear loss across several previously enjoyed domains. **Against:** reduced activity caused by time, health, caregiving, or opportunity; monotony or poor recall of happy events without stated loss of pleasure.

2. **Low mood, emptiness, or hopelessness — 0–2 points; PHQ-8 item 2.**  
   **For:** 1 = recurrent sadness, crying, emptiness, pessimism, or unhappiness extending beyond a passing reaction; 2 = pervasive low mood, explicit hopelessness, or a persistent inability to feel better. **Against:** worry, anger, or irritability alone; sadness limited to one event; unhappiness solely about circumstances without a broader mood change; remote sadness now resolved. Frequent crying alone usually earns at most 1.

3. **Functional decline, avolition, or withdrawal — 0–2 points; no direct PHQ-8 item.**  
   This concerns functional impact and may accompany items 1, 4, or 8. **For:** 1 = procrastination, cancellations, reduced output, social withdrawal, or tasks requiring unusual effort; 2 = marked decline involving basic self-care, essential household tasks, work/study, spending most of the day in bed, or inability to initiate necessary activities. **Against:** essentials are completed despite distress; solitude is preferred; external restrictions, caregiving, or physical limitations fully explain the behavior.

4. **Sleep, energy, appetite, or psychomotor change — 0–2 points; PHQ-8 items 3, 4, 5, and 8.**  
   **For:** 1 = current low energy or a milder/unclear sleep or appetite change; 2 = marked insomnia or hypersomnia, substantial appetite/weight change, pronounced slowing or agitation, or several clear neurovegetative changes. **Against:** ordinary post-work tiredness, age- or illness-related fatigue, pain, and palpitations/nausea/dizziness associated only with anxiety. Require a symptom change rather than a somatic complaint alone.

5. **Worthlessness, excessive guilt, or failure — 0–2 points; PHQ-8 item 6.**  
   **For:** 1 = situation-specific inadequacy or self-criticism; 2 = global worthlessness, persistent guilt or self-blame, or viewing oneself as a failure or burden. **Against:** regret about marriage, career, or other choices; feeling unappreciated or criticized; perfectionism alone; sadness about having disappointed someone without broader self-condemnation.

6. **Concentration or cognitive change — 0–1 point; PHQ-8 item 7.**  
   **For:** a current, relatively new difficulty concentrating, remembering, or deciding that interferes with reading, work, study, or daily tasks. **Against:** an isolated forgetful interview answer, general procrastination, or intrusive worry without demonstrated cognitive impairment.

7. **Current self-harm or suicidal thinking — 0 or 2 points; no PHQ-8 item.**  
   PHQ-8 omits the suicidality item. **For:** current death wishes, passive or active suicidal ideation, self-harm urges or behavior, or a recent attempt. **Against:** a remote attempt, past self-harm, or trauma history without current ideation; do not score such history elsewhere merely because it was severe.

8. **Persistence and change from baseline — 0–2 points; no separate PHQ-8 item.**  
   This applies the PHQ-8 time frame across the symptoms. **For:** 1 = symptoms are current or recurrent but their course is unclear; 2 = symptoms persist for weeks or months, occur most of the time, or represent an explicit decline from the participant’s former self. **Against:** an isolated brief reaction, stable lifelong traits, a resolved episode, or complaints expressed only while discussing one event.

**(Dataset-specific)** In positive/negative question-set interviews, a blank answer to a positive prompt is not anhedonia by itself. It can support criterion 1 or 8 only when it conveys current joylessness; symptoms appearing across both prompt sets are stronger than complaints elicited solely by negative prompts.

## Scoring procedure

1. Assign each criterion its highest supported integer anchor. Absent, purely historical, or speculative evidence scores 0. Evidence against a criterion affects only that criterion; never assign negative points.
2. Avoid double counting one fact. For example, staying in bed supports both function and sleep only when functional inability and excessive sleep are separately described.
3. Sum all eight scores, for a maximum of 15. **Total 4–15: Depressed. Total 0–3: Non-depressed.** Apply no other override.
4. The explanation should identify the strongest current evidence, relevant timing or alternative-explanation caveats, and the scoring rationale.

## Misleading cues to avoid

- **Overweighted:** abuse, bereavement, illness, caregiving, financial hardship, marital conflict, regret, and loneliness often looked depressive without the Depressed label. Score their demonstrated symptoms, not their severity as life events.
- **Overweighted:** medication, psychiatric treatment, help-seeking, hospitalization, and remote suicide or self-harm history were inconsistent indicators. Current improvement or stability matters, and treatment itself earns no points.
- **Overweighted:** panic, generalized worry, irritability, anger, compulsive behavior, emotional sensitivity, and physical anxiety symptoms were frequently misleading without an accompanying scored depressive feature.
- **Overweighted:** procrastination, workday exhaustion, monotony, crying, social isolation, or inability to recall something positive should not automatically be upgraded to anhedonia or severe impairment.
- **Underweighted:** a busy routine, punctuality, hobbies, social contact, family joy, gratitude, optimism, explicit denial, or a reflective tone did not reliably exclude depression. These must not veto otherwise clear current symptoms.
- **Underweighted:** grief, divorce, caregiving, or conflict can be situational triggers **and** coexist with persistent anhedonia, avolition, worthlessness, or neurovegetative change. Likewise, recent improvement or one source of happiness does not erase remaining symptoms.

Output only:

```json
{"criteria_scores": {"anhedonia": <int>, "mood_hopelessness": <int>, "function": <int>, "neurovegetative": <int>, "self_worth": <int>, "concentration": <int>, "self_harm_suicide": <int>, "persistence_change": <int>}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
```
