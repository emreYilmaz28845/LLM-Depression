# Papermaxxing item 0: literature check (first pass, 2026-11-29)

Question (Cenk Hoca, 2026-11-27): has many-shot in-context learning been used for depression / emotion /
mental health, and is explaining LLM depression decisions an open problem? First pass from web search
(search-engine summaries); **full texts not yet read — verify every row before citing in the paper.**

| Paper | Task / data | Shots | Explanation | Note |
|---|---|---|---|---|
| Agarwal et al., NeurIPS 2024, "Many-Shot In-Context Learning" | General benchmarks, Gemini 1.5 | hundreds-thousands | – | Defines many-shot ICL; no mental-health task |
| Zou, Khalifa, Wang, ACL 2025 (arXiv 2411.07130), ManyICLBench | General long-context ICL | many | – | Classification gains with more shots; many models drop at ~16k tokens |
| NAACL 2024 long 452, "Depression Detection in Clinical Interviews with LLM-…" | DAIC-WOZ, PHQ-8 ≥ 10 | few | ? | GPT-4 few-shot F1 82.1 vs zero-shot 79.4 (table read from summary; check) |
| arXiv 2509.25795, algorithmic bias DNN vs LLM | DAIC-WOZ | 1/3/5 | – | More shots do not reduce gender/race disparity |
| SIGDIAL 2024 paper 23, affect recognition in conversations | DAIC-WOZ + others | in-context samples | – | Long context limited by effective attention span — **closest prior; read first** |
| ACL Findings 2025 (2025.findings-acl.1181 / 2502.12204) | DAIC-WOZ | theme-ICL | – | ICL to extract themes, then detect |
| Digital phenotyping, depressive state change (PMC13631235) | Patient data | 0,1,3,5,10,15,25 | – | ICL ≈ fine-tuned; stops at 25 shots |
| Yang et al., EMNLP 2023 (2304.03347), interpretable mental health analysis | 11 datasets, social media | few | yes (LLM rationale) | ICL calibrates decision boundary |
| Explainable multimodal depression recognition (2501.16106), DAIC-Explain, PhqCoT | DAIC-WOZ | few | PHQ-8 item reasoning | Few shots beat zero-shot |
| PLOS Digit Health 2026 (pdig.0000943), Lee et al. | DAIC-WOZ, PHQ-8 items | zero | item scores | MAE 2.91; same design as our Opus v4 |
| PLOS Digit Health (pdig.0001205), interpretable assessment | DAIC-WOZ n=186 | zero | factor-based | Structured factors instead of one judgment |
| RED, ACL Findings 2025 (2503.01315) | Clinical interviews | RAG | retrieved evidence | Argues post-hoc LLM explanations hallucinate |
| arXiv 2410.07129, LLMs for detecting mental disorders | – | – | clinician-rated | Psychologists rated explanations 2.84/5; 40% incomplete |
| arXiv 2507.19899, gold-standard explanation dataset | Social media | zero/few | faithfulness + symptom coverage | Explanation quality varies |
| LLAMADRS (2501.03624) | Real MADRS interviews | – | item-wise | Item-level error below clinical threshold |
| Dep-LLM (2606.10796) | DAIC-WOZ, E-DAIC | training-free | evidence-guided | Long-context reasoning; check date/venue |

## First-pass verdict

- **Gap looks real:** no study found that puts the whole labelled training set (~100+ full interviews,
  ~250k tokens) in the prompt for depression detection. Mental-health ICL work stops at ≤ 25 shots;
  DAIC-WOZ work at ≤ 5. Many-shot ICL papers do not cover mental health.
- **Explanations:** an open problem in the literature (clinician scores low, hallucinated rationales);
  current fixes are PHQ-item decomposition and retrieval. Our angle: explanations that cite labelled
  examples (many-shot) and PHQ-8 item scores checked against true item scores.
- **Risk:** SIGDIAL 2024 reports limited benefit from long context on DAIC-WOZ; Opus shows no many-shot
  gain in our runs. The paper's claim must follow the shot-curve result, not assume a gain.

## To do
- Read full texts of SIGDIAL 2024, NAACL 2024, 2501.16106, 2509.25795, PMC13631235; fill shot counts/metrics.
- Extended search: E-DAIC / CLPsych / Reddit depression with long-context ICL; 2026 venues.

Sources: https://proceedings.neurips.cc/paper_files/paper/2024/file/8cb564df771e9eacbfe9d72bd46a24a9-Paper-Conference.pdf ·
https://arxiv.org/pdf/2411.07130 · https://aclanthology.org/2024.naacl-long.452.pdf · https://arxiv.org/abs/2509.25795 ·
https://aclanthology.org/2024.sigdial-1.23.pdf · https://aclanthology.org/2025.findings-acl.1181.pdf ·
https://pmc.ncbi.nlm.nih.gov/articles/PMC13631235 · https://arxiv.org/pdf/2304.03347 · https://arxiv.org/html/2501.16106v1 ·
https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0000943 ·
https://journals.plos.org/digitalhealth/article?id=10.1371%2Fjournal.pdig.0001205 · https://arxiv.org/html/2503.01315v1 ·
https://arxiv.org/pdf/2410.07129 · https://arxiv.org/pdf/2507.19899 · https://arxiv.org/pdf/2501.03624 · https://arxiv.org/pdf/2606.10796
