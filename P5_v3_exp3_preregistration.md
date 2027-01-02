# P5 v3 Experiment 3 Preregistration: Does the alignment effect hold for other taught sets?

- Date: 2027-01-02. Committed before any experiment-3 run starts. The queue waits for the main experiment to finish and for a flag created after this commit.
- Companion to `P5_v3_preregistration.md` (main experiment). Plan: `00_研究計画/10_研究計画_v3_20270102.md` §3.2 (PI's project folder). The PI decided on 2027-01-02 to include this experiment in the same paper.
- Code: `p5/design/exp3_sets.py` (set and assignment choice, output `p5/design/exp3_sets.json`), `p5/train_data/config_e3_*.json`, `p5/train/run_e3_queue.sh`, `p5/analysis/e3_analyze.py`, and the training and measurement code of the main experiment (all at this commit).

## 1. Hypotheses

- H2' (from the main experiment): for a taught set, a valence-aligned assignment gives a larger emotion excess than a non-aligned assignment of the same strength.
- H2'' (alternative): the taught set, not the assignment, decides the spread. The pilot-7 set spread along valence whatever the assignment (pilot 9a, exploratory).

## 2. Design

- Sets, fixed by the rule in `design/exp3_sets.py` using only pre-training measurements:
  - Candidates are emotions with split-half cosine of at least 0.45 in every model. Sets must cover the 4 valence x arousal quadrants.
  - For each set, we score all 720 slot permutations, where the slots are V+, V-, C+, C-, G+ and G- with magnitude 1.5. The Frobenius norm is 3.674 for every permutation.
  - The aligned permutation (al) is the one with the largest valence contrast norm. The non-aligned permutation (na) is the one with the smallest.
  - Sets are kept if their na/al contrast ratio is at most 0.15 and they share at most 2 emotions with the pilot-8 set and with the pilot-7 set. The kept sets are ranked by the al contrast norm.
  - s1: admiration, amusement, curiosity, disgust, optimism, sadness (4 positive). Contrast (V, C, G): al 1.38, 0.27, 1.35; na 0.03, 0.27, 0.00; ratio 0.14.
  - s2: amusement, anger, confusion, disappointment, disgust, gratitude (2 positive). al 1.32, -0.13, -1.16; na 0.07, -0.13, 0.09; ratio 0.10.
  - p7: the pilot-7 set (fear, joy, anger, sadness, surprise, gratitude). al -1.22, 1.39, -1.06; na 0.03, 0.14, -1.06; ratio 0.50. With 3 positive and 3 negative emotions, its na contrast cannot reach 0.
- Control N: one per set, model and seed (built from config_e3_<set>_al), shared by the al and na runs of that unit.
- Models and hyper-parameters are as in the main experiment. Seeds are 21 and 22. This gives 3 models x 3 sets x 2 seeds x (al + na + N) = 54 runs.
- Measurement: eF, sF and iso directions, no grad, as in the main experiment.

## 3. Measures and exclusion

- Per run: X = atanh(r_emo) - atanh(r_sF), computed as in the main experiment with the run's own taught set. D is the difference between the C run and the N run of the same unit.
- Exclusion: a C run is excluded if acc_by_context is below 0.90 on more than one taught emotion. If N fails, the unit is dropped. Failed runs are not repeated.

## 4. Primary test and decision rule

- Unit: (set, model, seed) for the new sets s1 and s2 (12 units). d = X_al - X_na.
- Test: a sign-flip permutation test on the mean of d (10,000 flips, seed 20270102), one-sided, alpha 0.05.
- **Supported**: mean d > 0 with p < 0.05, AND the mean d of each new set is > 0.
- **Not supported**: otherwise. We then report that the alignment effect does not generalize to these sets.

## 5. The pilot-7 set (H2'')

- We report the mean d of the p7 set, the same sign-flip test (6 units) and the mean X at al and na.
- H2'' predicts X_na at least as large as X_al for p7. H2' predicts d > 0.
- We state in advance that this part is descriptive: its na level keeps a large G contrast (ratio 0.50), so it is a weaker manipulation than in s1 and s2.

## 6. What this test cannot show

- The same limits as the main experiment, section 7.
- Sets were chosen by a rule that favours a large valence contrast at al, so they are not a random sample of sets.
