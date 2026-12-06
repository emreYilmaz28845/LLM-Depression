# Depression Screening Rubric for Interview Transcripts

## Purpose
You will read one interview transcript that contains only the participant's side. Score the participant on the criteria below, add up the points, and output a label. The scores must reflect the participant's **current state** (roughly the last two weeks to the last few months). Count past episodes only when the transcript shows they are still going on.

## Core principle
In the examples, the label depended on whether symptoms were **current, multiple, and described in the first person**. It did not depend on a history of trouble. Many non-depressed people reported past diagnoses, therapy, trauma, prison, addiction, or grief. They described these as resolved or managed, and in the same interview they described recent enjoyment and plans. Depressed people described ongoing low mood together with other symptoms, such as poor sleep, low energy, self-blame, or feeling stuck. They often could not name a recent happy moment.

## Criteria

**A. Current low mood (PHQ-8 item 2) — 0 to 3**
- For: the participant says they are depressed, down, sad, or empty *now or lately*. They report crying or feeling "not like myself".
- Against: they say they feel good or okay and back it up with concrete recent events. Low mood they mention is clearly in the past.
- Score 3 = explicit and ongoing; 2 = "a bit down lately" or "not great"; 1 = vague worry or stress only; 0 = none.

**B. Loss of interest or pleasure (item 1) — 0 to 2**
- For: they cannot remember the last time they felt happy, or say it was a long time ago. They say nothing excites them or that they stopped doing things they used to enjoy. (DAIC-specific: the "last time you felt really happy" question is informative.)
- Against: they name a specific, recent, enjoyable activity with some warmth.

**C. Sleep disturbance (item 3) — 0 to 2**
- For: current insomnia, early waking, nightmares, sleep medication, or sleeping far too much.
- Against: sleep is easy, or the problem is temporary and explained by something like a work shift or a noisy neighbour (score 0–1).
- Sleep problems on their own were common in non-depressed people. Never let this criterion decide the label alone.

**D. Fatigue or low motivation (item 4) — 0 to 2**
- For: persistent tiredness, struggling to get through the day, lacking drive, having to force themselves to go out, or staying in bed.

**E. Negative self-view or guilt (item 6) — 0 to 2**
- For: feeling useless, a failure, or a burden. Being unable to name anything they are proud of. Pervasive guilt or self-criticism.
- Against: they name accomplishments with real pride.

**F. Hopelessness or feeling stuck — 0 to 2**
- For: feeling trapped or that nothing will change, saying life is not where it should be, doubting they will ever feel good again, passive death wishes, or "proud just to be alive".
- Against: concrete plans that are in progress, such as school, a new job, or a project.

**G. Other somatic or cognitive symptoms (items 5, 7, 8) — 0 to 2**
- For: changes in appetite or weight such as overeating or not eating, poor concentration, forgetfulness, or restlessness. Count these only when the participant links them to their mood or stress.

**H. Ongoing burden without support — 0 to 2**
- For any of the following:
  - currently in treatment or on medication for depression, PTSD, or anxiety *while still having symptoms*;
  - a recent loss or trauma that still intrudes, for example in dreams, through triggers, or as constant thoughts;
  - isolation, such as no friends, estrangement, or withdrawing from people.

**I. Protective evidence — 0 to −3 (subtract)**
- −1 for each of the following, up to −3:
  - (a) a clear present-tense statement of well-being, with examples;
  - (b) a specific recent enjoyable event shared with others;
  - (c) active future plans or goals;
  - (d) past depression described as resolved, with coping that works now.

## Scoring procedure
1. Read the whole transcript once. Mark which statements are about the present and which are about the past.
2. Score A–H using only current evidence. If the evidence for a criterion is unclear, give the lower score.
3. Score I.
4. Total = A + B + C + D + E + F + G + H + I. The range is −3 to 17.
5. Decide the label:
   - **Total ≥ 7 → Depressed**
   - **Total ≤ 6 → Non-depressed**
6. Safety override: if the participant describes current suicidal thoughts or recent self-harm, output Depressed whatever the total is.
7. Decide confidence:
   - **"not confident"** if the total is 5–9, **or** if the evidence is mixed. Mixed means at least one of these:
     - strong symptoms in only one or two criteria;
     - the participant says they were worse recently but are improving now;
     - the participant avoids topics, for example "I'd rather not talk about it".
   - **"confident"** if the total is ≤ 4 or ≥ 10 and the evidence points one way.

## What borderline cases look like
**Borderline Depressed:**
- The overall tone is upbeat or articulate, but two to four mild current symptoms appear together. Typical combinations are chronic insomnia with "a little more down than usual" and tiredness.
- The participant says they are "better than before" but still struggles with sleep, anxiety, or motivation.
- The participant has trauma with lingering anxiety or nightmares.
- The participant avoids certain topics.

**Borderline Non-depressed:**
- Real stressors are present, such as money, grief, health, or unemployment, along with one or two symptoms, often sleep.
- At the same time, the participant can name recent good moments, describes coping that works, and talks about the future.

**Clear cases:**
- Clear Depressed: low mood, anhedonia, sleep, and self-worth problems stack together, with little that is protective.
- Clear Non-depressed: well-being in the present tense, with any problems placed in the past.

## Misleading cues (do not over-weight)
- **Past diagnosis, therapy, hospitalization, or medication.** Very common among non-depressed people who say they have recovered. Only current symptoms count.
- **Sleep complaints alone.** Frequent in non-depressed people because of shift work, a noisy home, or long-standing habits.
- **Short, terse, or "I don't know" answers.** Seen in both groups. Brevity is not evidence by itself.
- **Anger, temper, prison, a DUI, drug history, or a hard childhood.** Present in both groups.
- **Financial stress or unemployment.** Present in both groups. Score it only when it comes with hopelessness or worthlessness.
- **A grief or trauma history.** Score it only when it still intrudes, or when it comes with eating or sleep changes.
- **An isolated strong phrase**, such as "nothing makes me happy", in an otherwise functioning, plan-oriented interview. Do not let one phrase decide the case.
- **Laughter, humour, or politeness.** These are not protective. Several depressed people laughed often.
- **Reverse case:** fluent, positive speakers can still be borderline depressed. Read for quiet symptom statements tucked into the middle of the interview.

## Output format
Output only this JSON object:

```json
{"criteria_scores": {"A_low_mood": 0, "B_anhedonia": 0, "C_sleep": 0, "D_fatigue": 0, "E_self_view": 0, "F_hopelessness": 0, "G_other_symptoms": 0, "H_burden": 0, "I_protective": 0}, "total": 0, "confidence": "confident", "label": "Non-depressed", "explanation": "<3-6 sentences citing paraphrased current evidence for and against>"}
```
