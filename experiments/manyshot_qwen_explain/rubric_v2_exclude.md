# Depression Screening Rubric (Interview Transcript → PHQ-8 ≥ 10)

## How to use

Read the whole transcript first. Score only what the participant reports about the **present**, meaning roughly the last few weeks to months. Problems the participant describes as past and resolved earn 0. One symptom alone rarely means depression. In the reference data the Depressed label went with **several current symptoms converging**, usually low mood plus sleep trouble plus impairment or active treatment.

## Criteria

**C1. Current low mood / hopelessness (PHQ-8 item 2): 0–3**
- **Look for:** the participant says they feel depressed, down, sad, useless, trapped, hopeless, or like a failure now. They cannot recall the last time they felt really happy, or place it many months ago. They cry or become tearful while speaking.
- **For:** "lately I've been depressed"; "I feel I failed and can't get back up"; happiness placed a year or more ago; crying while describing their situation.
- **Against:** low mood described as past and over; "a little tired today" with an otherwise positive outlook; ordinary frustration about money or traffic.
- **Points:** 0 none. 1 mild or occasional ("a bit down sometimes"). 2 clear current low mood. 3 pervasive low mood or hopelessness, a recent suicidal crisis, or crying.

**C2. Loss of interest / motivation (item 1): 0–2**
- **Look for:** nothing feels enjoyable anymore, has stopped doing activities, has to force themselves to go out, no drive.
- **Against:** busy with hobbies they describe with enthusiasm; mild procrastination framed as a personality quirk.
- **Points:** 0 none. 1 mild or partial. 2 clear and current.

**C3. Current sleep disturbance (item 3): 0–2**
- **Look for:** trouble falling or staying asleep, waking repeatedly, nightmares, needing pills to sleep, or sleeping far too much and still feeling tired.
- **Against:** short sleep from a work schedule, noise, a newborn or a cold, if the person feels fine otherwise; lifelong light sleeping described as untroubling.
- **Points:** 0 sleeps well. 1 intermittent or situational. 2 persistent problems lasting weeks or longer.

**C4. Fatigue / low energy (item 4): 0–1**
- **Look for:** constantly tired, no energy, everyday tasks feel effortful.

**C5. Negative self-view / guilt (item 6): 0–2**
- **Look for:** feels like a burden, worthless, a disappointment to others. Pervasive guilt. Says they have accomplished nothing to be proud of.
- **Against:** specific, bounded regrets told with perspective, such as "I should have stayed in school, but I'm fixing that now."

**C6. Concentration / memory problems (item 7): 0–1**
- **Look for:** can't focus, makes mistakes, forgets things, can't read more than a little at a time.

**C7. Appetite / weight change (item 5): 0–1**
- **Look for:** lost appetite, or emotional binge eating linked to distress.
- **Against:** ordinary dieting talk.

**C8. Active treatment or recent crisis (no PHQ item): 0–2**
- **For:** currently on antidepressants; currently in therapy for depression or PTSD while still symptomatic; psychiatric hospitalization or suicide attempt within about the last year; depression diagnosed within about the last year.
- **Against:** a diagnosis or therapy years ago that the person says worked; past depression they now describe as managed.
- **Points:** 0 none current. 1 one of these. 2 several, or a recent crisis.
- **(DAIC-specific)** Interviewers ask directly about diagnoses. Answering "yes" is not enough. Score only current or recent status.

**C9. Active trauma symptoms (no PHQ item): 0–1**
- **Look for:** current flashbacks, nightmares, hypervigilance, or panic linked to a past event that is still disrupting daily life.
- **Against:** a past trauma told calmly, framed as something the person learned from.

**C10. Protective presentation: 0 to −2**
- **Look for:**
  - recent concrete moments of happiness (days or weeks ago);
  - energetic plans for the future;
  - satisfying relationships;
  - an explicit statement that they feel good lately, supported by details.
- **Points:** −1 for some of these. −2 for strong, consistent signs. Do **not** subtract for a bare "I'm fine" at the start. Do not subtract if the person later contradicts it with concrete problems.

## Scoring procedure

1. Read the full transcript once without scoring.
2. For C1–C9, find the strongest **current** evidence and assign points. If unsure between two levels, choose the lower one.
3. Assign C10.
4. Sum all criteria. The possible range is −2 to 15.
5. Apply the decision rule:
   - **Total ≥ 6 → Depressed.**
   - **Total ≤ 5 → Non-depressed.**
6. Tie-break check: if the total is exactly 5 or 6, ask whether C1 ≥ 2 **and** C3 ≥ 1. If yes, label Depressed. If C1 is 0, label Non-depressed.

This threshold is set so that only about one in five participants is labelled Depressed. Most people who mention one or two difficulties should stay below it.

## Misleading cues to avoid

**Looked like depression, but usually went with Non-depressed:**
- **Past diagnosis or past therapy.** Many non-depressed participants described depression, dysthymia, PTSD or bipolar disorder from years ago and said they were doing well now.
- **Anger, temper, arguments.** These were common in both groups and did not separate them.
- **Life adversity.** Unemployment, money problems, prison history, divorce or a parent's death, described matter-of-factly, did not indicate depression.
- **Terse or flat answers.** Short replies, "I don't know", skipped questions and nervous laughter appeared often in non-depressed participants.
- **Social style.** Being shy, introverted, a loner, or having "no best friend" did not indicate depression.
- **One isolated symptom.** A single complaint, such as oversleeping, insomnia, or saying "nothing excites me much", with no low mood, impairment or treatment.
- **Calmly told trauma.** Severe past trauma (assault, violence, disaster) described as processed.
- **Explained sleep loss.** Short sleep caused by shift work or caregiving.

**Looked healthy, but went with Depressed:**
- **Positive self-description.** Depressed participants were often articulate, humorous and outgoing. They listed good qualities, told lively travel stories, or said "I'm okay" at the start.
- **Late disclosure.** Symptoms often appeared only later in the interview, through answers about sleep, the last time they were happy, or therapy. Weigh concrete later details over early reassurance.
- **"I'm better now" while still medicated.** Some said they were improving while still on medication and still reporting poor sleep and low mood. Score the current symptoms.

## Output format

Return exactly one JSON object in this form:

```json
{"criteria_scores": {"C1_low_mood": 0, "C2_anhedonia": 0, "C3_sleep": 0, "C4_fatigue": 0, "C5_self_view": 0, "C6_concentration": 0, "C7_appetite": 0, "C8_treatment_crisis": 0, "C9_trauma_symptoms": 0, "C10_protective": 0}, "total": 0, "label": "Non-depressed", "explanation": "<3-6 sentences citing the paraphrased evidence behind the main scores and the threshold decision>"}
```

---
