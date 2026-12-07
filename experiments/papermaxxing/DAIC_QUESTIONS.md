# DAIC-WOZ interviewer questions (OZY-173)

Source: 189 raw transcripts, Ellie turns only; labels from the many-shot DAIC manifest (189 subjects, 56 depressed). Script: `experiments/papermaxxing/daic_questions.py`; full list: `DAIC_QUESTIONS.csv`.

## Summary

| | Depressed | Non-depressed |
|---|---|---|
| Questions per interview (mean) | 45.3 | 41.5 |
| Clinical questions per interview (mean) | 15.6 | 14.3 |

- **Confound: two transcript versions.** Older sessions write Ellie turns as plain text, newer ones as 'code (text)'. Old: 65 subjects, 27 depressed (42%); new: 124 subjects, 29 depressed (23%). Question wording also changed between versions (e.g. 'advice ... to yourself' vs 'advice ... yourself'), so a raw depressed vs non-depressed gap can come from the version, not from the answers. The gap table below therefore also shows the gap inside the newer version only.
- Distinct question texts: 127; asked to ≥10 subjects: 101; the other 26 are follow-ups asked to few people.

## Questions asked to at least 10 of 189 subjects

Order = how often asked. 'Dep %' / 'Non-dep %' = share of depressed / non-depressed subjects who got the question. Position = where in the interview it is first asked (0 start, 1 end, median).

| # | Question | Asked to | Dep % | Non-dep % | Position | Clinical topic |
|---|---|---|---|---|---|---|
| 1 | where are you from originally | 183 | 96 | 97 | 0.05 |  |
| 2 | when was the last time you argued with someone and what was it about | 182 | 98 | 95 | 0.40 | anger / control |
| 3 | how are you at controlling your temper | 176 | 96 | 92 | 0.37 | anger / control |
| 4 | how easy is it for you to get a good night's sleep | 172 | 89 | 92 | 0.63 | sleep |
| 5 | what are you most proud of in your life | 171 | 93 | 89 | 1.00 | self-worth / guilt |
| 6 | have you been diagnosed with depression | 167 | 75 | 94 | 0.73 | diagnosis / therapy, mood / feelings |
| 7 | so how are you doing today | 167 | 86 | 89 | 0.02 |  |
| 8 | have you ever been diagnosed with p_t_s_d | 165 | 84 | 89 | 0.69 | diagnosis / therapy |
| 9 | how would your best friend describe you | 163 | 82 | 88 | 0.86 |  |
| 10 | how have you been feeling lately | 160 | 88 | 83 | 0.67 | mood / feelings |
| 11 | what are some things you really like about l_a | 158 | 82 | 84 | 0.09 |  |
| 12 | is there anything you regret | 151 | 84 | 78 | 0.90 | self-worth / guilt |
| 13 | what are some things you don't really like about l_a | 145 | 75 | 77 | 0.12 |  |
| 14 | what's your dream job | 144 | 68 | 80 | 0.29 |  |
| 15 | who's someone that's been a positive influence in your life | 144 | 75 | 77 | 0.60 |  |
| 16 | what's one of your most memorable experiences | 126 | 62 | 68 | 0.35 |  |
| 17 | what are you like when you don't sleep well | 124 | 66 | 65 | 0.66 | sleep |
| 18 | have you noticed any changes in your behavior or thoughts lately | 124 | 59 | 68 | 0.69 | mood / feelings |
| 19 | hi i'm ellie thanks for coming in today i was created to talk to people in a safe and secure environment i'm not a therapist but i'm here to learn about people and would love to learn about you i'll ask a few questions to get us started and please feel free to tell me anything your answers are totally confidential are you ok with this | 124 | 52 | 71 | 0.00 | diagnosis / therapy |
| 20 | tell me about the last time you felt really happy | 121 | 50 | 70 | 0.83 | mood / feelings |
| 21 | can you tell me about that | 120 | 64 | 63 | 0.42 |  |
| 22 | sometimes when i'm feeling tense i turn on the fish tank screensaver hey i know it's not hawaii but it's the best i've got what do you do to relax | 119 | 52 | 68 | 0.36 | mood / feelings |
| 23 | what advice would you give to yourself ten or twenty years ago | 119 | 48 | 69 | 0.94 |  |
| 24 | what do you enjoy about traveling | 118 | 45 | 70 | 0.22 |  |
| 25 | do you consider yourself more shy or outgoing | 117 | 48 | 68 | 0.33 |  |
| 26 | i'd love to hear about one of your trips | 111 | 39 | 67 | 0.24 |  |
| 27 | what did you study at school | 111 | 48 | 63 | 0.24 |  |
| 28 | i'm sure you can tell by my shoes i'm not much of a world explorer do you travel a lot | 111 | 43 | 65 | 0.18 |  |
| 29 | tell me about a situation that you wish you had handled differently | 111 | 46 | 64 | 0.47 |  |
| 30 | tell me about the hardest decision you've ever had to make | 109 | 45 | 63 | 0.51 |  |
| 31 | how did you decide to do that | 105 | 61 | 53 | 0.26 |  |
| 32 | what are some things you wish you could change about yourself | 103 | 38 | 62 | 0.88 | self-worth / guilt |
| 33 | what would you say are some of your best qualities | 101 | 71 | 46 | 0.90 |  |
| 34 | how did you feel in that moment | 99 | 55 | 51 | 0.47 |  |
| 35 | tell me about an event or something that you wish you could erase from your memory | 97 | 34 | 59 | 0.55 | self-worth / guilt |
| 36 | tell me about your relationship with your family | 96 | 29 | 60 | 0.53 |  |
| 37 | how hard is that | 95 | 46 | 52 | 0.38 |  |
| 38 | tell me about something you did recently that you really enjoyed | 95 | 57 | 47 | 0.92 |  |
| 39 | are you still working in that | 84 | 54 | 41 | 0.25 |  |
| 40 | what made you decide to do that | 77 | 38 | 42 | 0.42 |  |
| 41 | what's something you feel guilty about | 72 | 23 | 44 | 0.48 | self-worth / guilt |
| 42 | how easy was it for you to get used to living in l_a | 70 | 38 | 37 | 0.15 |  |
| 43 | what got you to seek help | 66 | 71 | 20 | 0.69 | diagnosis / therapy |
| 44 | how often do you go back to your hometown | 64 | 30 | 35 | 0.10 |  |
| 45 | how close are you to your family | 61 | 38 | 30 | 0.44 |  |
| 46 | how do you cope with them | 61 | 45 | 27 | 0.65 |  |
| 47 | how long ago were you diagnosed | 61 | 64 | 19 | 0.66 | diagnosis / therapy |
| 48 | do you still go to therapy now | 61 | 66 | 18 | 0.73 | diagnosis / therapy |
| 49 | can you give me an example of that | 60 | 34 | 31 | 0.52 |  |
| 50 | what are some things that make you really mad | 60 | 43 | 27 | 0.33 |  |
| 51 | when was the last time you felt really happy | 58 | 46 | 24 | 0.84 | mood / feelings |
| 52 | what advice would you give yourself ten or twenty years ago | 58 | 48 | 23 | 0.91 |  |
| 53 | when did you move to l_a | 58 | 29 | 32 | 0.07 |  |
| 54 | are you happy you did that | 57 | 30 | 30 | 0.31 |  |
| 55 | how does it compare to l_a | 57 | 27 | 32 | 0.12 |  |
| 56 | have you ever served in the military | 54 | 39 | 24 | 0.52 |  |
| 57 | when was the last time that happened | 54 | 39 | 24 | 0.58 |  |
| 58 | tell me about a time when someone made you feel really badly about yourself | 54 | 11 | 36 | 0.89 |  |
| 59 | do you travel a lot | 53 | 41 | 23 | 0.21 |  |
| 60 | are you okay with this | 52 | 46 | 20 | 0.00 |  |
| 61 | what'd you study at school | 51 | 43 | 20 | 0.17 |  |
| 62 | do you consider yourself an introvert | 51 | 41 | 21 | 0.26 |  |
| 63 | tell me how you spend your ideal weekend | 49 | 29 | 25 | 0.92 |  |
| 64 | tell me more about that | 48 | 34 | 22 | 0.49 |  |
| 65 | what are some things that usually put you in a good mood | 48 | 29 | 24 | 0.95 | mood / feelings |
| 66 | why did you move to l_a | 47 | 23 | 26 | 0.13 |  |
| 67 | are they triggered by something | 46 | 55 | 11 | 0.65 |  |
| 68 | what do you do when you're annoyed | 45 | 39 | 17 | 0.33 | anger / control |
| 69 | has that gotten you in trouble | 44 | 27 | 22 | 0.46 |  |
| 70 | what do you do to relax | 42 | 34 | 17 | 0.31 |  |
| 71 | do you find it easy to be a parent | 42 | 32 | 18 | 0.43 |  |
| 72 | what's the hardest thing about being a parent | 39 | 30 | 17 | 0.45 |  |
| 73 | could you have done anything to avoid it | 38 | 16 | 22 | 0.62 |  |
| 74 | what do you do now | 37 | 32 | 14 | 0.22 |  |
| 75 | what's the best thing about being a parent | 37 | 30 | 15 | 0.45 |  |
| 76 | what sort of changes have you noticed since you've been going to therapy | 36 | 38 | 11 | 0.80 | diagnosis / therapy |
| 77 | do you feel like therapy is useful | 32 | 23 | 14 | 0.79 | diagnosis / therapy |
| 78 | what are some things you like to do for fun | 30 | 20 | 14 | 0.45 |  |
| 79 | why'd you move to l_a | 29 | 16 | 15 | 0.06 |  |
| 80 | why did you stop | 29 | 32 | 8 | 0.73 |  |
| 81 | how do you know them | 28 | 12 | 16 | 0.45 |  |
| 82 | tell me about your kids | 27 | 20 | 12 | 0.43 |  |
| 83 | what were your symptoms | 27 | 25 | 10 | 0.71 |  |
| 84 | what do you think of today's kids | 26 | 20 | 11 | 0.46 |  |
| 85 | do you feel down | 25 | 12 | 14 | 0.71 | mood / feelings |
| 86 | what are some ways that you're different as a parent than your parents | 23 | 16 | 11 | 0.52 |  |
| 87 | did you think you had a problem before you found out | 22 | 25 | 6 | 0.65 |  |
| 88 | how close are you to them | 21 | 12 | 11 | 0.44 |  |
| 89 | are you still doing that | 19 | 9 | 11 | 0.19 |  |
| 90 | how do you like your living situation | 19 | 7 | 11 | 0.26 |  |
| 91 | how has seeing a therapist affected you | 16 | 14 | 6 | 0.81 | diagnosis / therapy |
| 92 | do you feel that way often | 15 | 7 | 8 | 0.55 |  |
| 93 | when'd you move to l_a | 15 | 7 | 8 | 0.09 |  |
| 94 | do you feel like therapy's useful | 14 | 14 | 5 | 0.65 | diagnosis / therapy |
| 95 | tell me about that | 13 | 9 | 6 | 0.59 |  |
| 96 | is it uncomfortable for you to talk about this | 13 | 9 | 6 | 0.56 |  |
| 97 | is going to a therapist helping you | 12 | 14 | 3 | 0.71 | diagnosis / therapy |
| 98 | do you have roommates | 11 | 2 | 8 | 0.27 |  |
| 99 | why don't we talk about that later | 11 | 5 | 6 | 0.49 |  |
| 100 | i'd love to hear all about it | 10 | 7 | 5 | 0.90 |  |
| 101 | do you have disturbing thoughts | 10 | 9 | 4 | 0.67 |  |

## Questions asked much more often to one group (≥10 subjects, |gap| ≥ 15 points)

Ellie's follow-ups depend on earlier answers, so some questions are themselves a hint of the label.

| Question | Dep % | Non-dep % | Gap | Gap, newer version only |
|---|---|---|---|---|
| what got you to seek help | 71 | 20 | +52 | +53 |
| do you still go to therapy now | 66 | 18 | +48 | +52 |
| how long ago were you diagnosed | 64 | 19 | +45 | +46 |
| are they triggered by something | 55 | 11 | +44 | +41 |
| are you okay with this | 46 | 20 | +27 | +0 |
| what sort of changes have you noticed since you've been going to therapy | 38 | 11 | +26 | +23 |
| what would you say are some of your best qualities | 71 | 46 | +26 | +19 |
| what advice would you give yourself ten or twenty years ago | 48 | 23 | +25 | +0 |
| why did you stop | 32 | 8 | +24 | +26 |
| what'd you study at school | 43 | 20 | +23 | +0 |
| when was the last time you felt really happy | 46 | 24 | +22 | +0 |
| what do you do when you're annoyed | 39 | 17 | +22 | +0 |
| do you consider yourself an introvert | 41 | 21 | +20 | +0 |
| did you think you had a problem before you found out | 25 | 6 | +19 | +5 |
| do you travel a lot | 41 | 23 | +19 | +0 |
| what do you do now | 32 | 14 | +18 | +0 |
| how do you cope with them | 45 | 27 | +18 | +7 |
| what do you do to relax | 34 | 17 | +17 | +0 |
| what are some things that make you really mad | 43 | 27 | +16 | -4 |
| what's the best thing about being a parent | 30 | 15 | +15 | +18 |
| have you ever served in the military | 39 | 24 | +15 | +2 |
| when was the last time that happened | 39 | 24 | +15 | +26 |
| what were your symptoms | 25 | 10 | +15 | +1 |
| sometimes when i'm feeling tense i turn on the fish tank screensaver hey i know it's not hawaii but it's the best i've got what do you do to relax | 52 | 68 | -16 | +5 |
| tell me about a situation that you wish you had handled differently | 46 | 64 | -17 | +0 |
| tell me about the hardest decision you've ever had to make | 45 | 63 | -19 | -2 |
| have you been diagnosed with depression | 75 | 94 | -19 | -13 |
| do you consider yourself more shy or outgoing | 48 | 68 | -19 | -2 |
| hi i'm ellie thanks for coming in today i was created to talk to people in a safe and secure environment i'm not a therapist but i'm here to learn about people and would love to learn about you i'll ask a few questions to get us started and please feel free to tell me anything your answers are totally confidential are you ok with this | 52 | 71 | -20 | +0 |
| tell me about the last time you felt really happy | 50 | 70 | -20 | -1 |
| what advice would you give to yourself ten or twenty years ago | 48 | 69 | -21 | -4 |
| what's something you feel guilty about | 23 | 44 | -21 | -17 |
| i'm sure you can tell by my shoes i'm not much of a world explorer do you travel a lot | 43 | 65 | -23 | -9 |
| what are some things you wish you could change about yourself | 38 | 62 | -24 | -14 |
| tell me about an event or something that you wish you could erase from your memory | 34 | 59 | -25 | -17 |
| what do you enjoy about traveling | 45 | 70 | -25 | -22 |
| tell me about a time when someone made you feel really badly about yourself | 11 | 36 | -25 | -30 |
| i'd love to hear about one of your trips | 39 | 67 | -28 | -19 |
| tell me about your relationship with your family | 29 | 60 | -32 | -29 |
