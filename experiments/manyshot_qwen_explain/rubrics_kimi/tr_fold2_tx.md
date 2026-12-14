# Depression-screening rubric

Score the participant’s **current depressive syndrome**, not the severity of their life circumstances. “Current” usually means recent weeks, unless a longer continuing episode is described. Use the highest supported level for each criterion; evidence against a level means scoring lower, never negatively.

## Criteria

1. **Loss of interest or pleasure — 0–3 points; PHQ-8 item 1**  
   **For:** 1 = reduced interest or enjoyment in some activities; 2 = broad loss of interest, or abandonment of previously enjoyed activities; 3 = near-global inability to feel pleasure, even from good news, achievements, or loved ones.  
   **Against:** Current enjoyment of hobbies, people, food, nature, or outings supports 0–1. Merely being unable to recall a special happy event is not anhedonia.

2. **Avolition and functional decline — 0–3 points; related to PHQ-8 items 4 and 8, but no direct functioning item**  
   **For:** 1 = tasks require noticeably more effort or are frequently delayed, but essentials are maintained; 2 = marked decline in housework, work, study, appointments, or daily activity, including long periods in bed; 3 = basic self-care is neglected or daily life has largely stopped.  
   **Against:** Ordinary procrastination, chosen inactivity, or limitations adequately explained by physical illness, injury, workload, or caregiving score 0. Maintained essentials generally cap the score at 1.

3. **Persistent depressed mood or emptiness — 0–3 points; PHQ-8 item 2**  
   **For:** 1 = current sadness, tearfulness, or emptiness that is reactive or fluctuating; 2 = persistent unhappiness, emptiness, or crying over weeks, extending beyond one event; 3 = near-constant despair or crying that is difficult to soothe.  
   **Against:** Bounded sadness after conflict or loss, past crying, and irritability or anxiety without low mood score 0.

4. **Hopelessness and helplessness — 0–2 points; PHQ-8 item 2**  
   **For:** 1 = pronounced helplessness or pessimism about a particular situation; 2 = generalized belief that nothing will improve, life is meaningless, or there is no worthwhile future.  
   **Against:** Specific worries accompanied by plans, goals, help-seeking, self-encouragement, or expected improvement score 0. Situation-specific helplessness should not exceed 1.

5. **Motivational social withdrawal — 0–2 points; related to PHQ-8 item 1**  
   **For:** 1 = reduced socializing or repeated cancellations because of low desire or energy; 2 = broad withdrawal from friends, calls, visitors, and going out, approaching isolation.  
   **Against:** Preferring solitude, having few friends, relocation, caregiving demands, or restriction by a partner scores 0 when the desire for contact remains.

6. **Sleep, energy, and appetite disturbance — 0–2 points; PHQ-8 items 3–5**  
   **For:** 1 = persistent insomnia, hypersomnia, marked fatigue, or appetite/weight change; 2 = marked or multiple disturbances, especially sleeping much of the day, severe insomnia, or exhaustion accompanying anhedonia or avolition.  
   **Against:** Transient tiredness, ordinary work fatigue, or an isolated complaint adequately explained by physical illness scores 0. Do not infer appetite or weight changes.

7. **Negative self-evaluation — 0–2 points; PHQ-8 item 6**  
   **For:** 1 = inadequacy, excessive self-blame, self-doubt, or feeling like a failure; 2 = pervasive worthlessness, self-hatred, feeling broken, or being a burden.  
   **Against:** Appropriate guilt about a specific act, ordinary regret, or explicitly rejecting self-blame scores 0.

8. **Cognitive or psychomotor disruption — 0–2 points; PHQ-8 items 7–8**  
   **For:** 1 = persistent concentration problems, indecision, rumination, or subjective slowing with distress; 2 = clear inability to concentrate or decide, or marked slowing/agitation that disrupts activity.  
   **Against:** Everyday distractibility, stress-related forgetfulness, or lifelong indecision without a current change scores 0.

9. **Current death wish or self-harm — 0–3 points; no PHQ-8 item, corresponding to PHQ-9 item 9**  
   **For:** 1 = current passive wish to die, disappear, or not wake up; 2 = recurrent current suicidal thoughts or recent self-harm; 3 = current plan/intent or a recent attempt.  
   **Against:** Remote attempts or self-harm without current ideation score 0. Missing a deceased person is not itself a death wish.

10. **Current episode coherence and change from baseline — 0–3 points; no direct PHQ-8 item**  
    **For:** 1 = current symptoms, but duration or change is unclear, or only one domain is affected; 2 = at least two current domains persist for weeks or show clear change from the usual self; 3 = at least three domains show sustained change across situations.  
    **Against:** Remote history, stable personality traits, or one bounded situational reaction scores 0.

## Scoring procedure

1. Read the entire transcript and separate current experiences from remote history and external circumstances.
2. Score all ten criteria using explicit statements or clear behavioral examples. Do not infer depression from medication, treatment attendance, or a self-diagnosis.
3. Add the points. **A total of 6 or more is Depressed; 0–5 is Non-depressed.** This threshold was calibrated to the labelled transcripts, approximately 69% of which were Depressed, while reducing overcalls of situational distress.
4. In the explanation, identify the strongest scored evidence and any important counterevidence.

## Misleading cues to avoid

- **Trauma, abuse, bereavement, and previous suicide attempts:** important clinically, but insufficient without a current syndrome.
- **Medication, psychiatric visits, or saying one has depression:** these occurred in both groups; current improvement or deterioration matters more.
- **Conflict, financial strain, caregiving, physical illness, crying, trembling, panic, and irritability:** common in both groups and not depressive symptoms by themselves.
- **No happy memory, procrastination, fatigue, forgetfulness, or sleeping poorly:** weak in isolation; require persistence, baseline change, and accompanying symptoms.
- **Isolation or few friends:** distinguish motivational withdrawal from caregiving, relocation, preference, or external restriction.
- **Positive framing, gratitude, humor, hobbies, religious coping, and love for children:** these do not rule out depression. Conversely, dramatic statements about obligation or unhappiness do not establish it without breadth and current change.

## Output format
Return exactly one JSON object and nothing else:
{"criteria_scores": {...}, "total": <int>, "label": "Depressed" or "Non-depressed", "explanation": "<3-6 sentences>"}
