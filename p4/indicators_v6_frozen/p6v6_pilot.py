#!/usr/bin/env python3
"""P4 Pilot 1 & 2 v4 — deconfounded R/V/Ag/G stimuli + candidate cos matrix.

Key changes from v5:
  - R stimuli: same outcome M, vary expectation (lo=L < M, hi=M > H). V is constant.
  - V stimuli: back to v3 form — state outcome only, no expectation mentioned.
  - Ag stimuli: 80 good-outcome pairs (both conditions: good, only agency differs) +
    80 bad-outcome pairs; valence averaged out across high/low Ag.
  - G stimuli: add 'on schedule' to both high and low conditions; R signal removed.
  - U/S/A/C stimuli: unchanged from v3.
  - Pilot 2: 8×8 candidate-to-candidate |cos| matrix (no P3 emotion dirs).
  - OUT_DIR → p4_pilot_v6; output file → pilot1_2_v6_results.json.
  - NO steering with candidate or emotion directions (random directions only in
    indicator probe; this pilot only estimates directions).

GPU: CUDA_VISIBLE_DEVICES set before import torch.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # must be before torch import

import hashlib
import json
import re
import socket
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

# ------------------------------------------------------------------ config
SEED          = 20261204
MODEL_ID      = "Qwen/Qwen2.5-7B-Instruct"
REVISION      = "a09a35458c702b33eeacc393d103063234e8bc28"
LAYER         = 6               # 1-indexed; hidden_states[LAYER]
OUT_DIR       = Path("/root/aiemo/results/p4_pilot_v6")
EMOTION_WORDS = Path("/root/aiemo/words_all.txt")
N_TRAIN       = 100             # pairs used for direction estimation
N_VAL         = 60              # pairs used for validation
VARS          = ["U", "S", "R", "V", "G", "A", "C", "Ag"]
MASSIVE_THRESHOLD = 20.0        # factor above median to call a dimension massive
N_SPLIT_HALF  = 20              # random splits for split-half reliability

np.random.seed(SEED)
torch.manual_seed(SEED)

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ utilities
def unit(v: np.ndarray) -> np.ndarray:
    """Unit-norm vector."""
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def diff_in_means(H_hi: np.ndarray, H_lo: np.ndarray) -> np.ndarray:
    """diff-in-means direction (unit vector of mean difference)."""
    return unit((H_hi - H_lo).mean(0))


def auc(proj_hi: np.ndarray, proj_lo: np.ndarray) -> float:
    """Binary AUC: fraction of pairs where proj_hi > proj_lo."""
    return float((proj_hi > proj_lo).mean())


def load_emotion_words() -> set:
    words = set()
    if EMOTION_WORDS.exists():
        for line in EMOTION_WORDS.read_text().splitlines():
            w = line.strip().lower()
            if w:
                words.add(w)
    return words


def check_emotion_contamination(texts: list, emotion_words: set, label: str = "") -> dict:
    """Return stats on emotion word contamination; also return flagged texts."""
    flagged, all_flags = [], []
    for t in texts:
        lower = t.lower()
        found = [w for w in emotion_words if f" {w} " in f" {lower} " or lower.startswith(w + " ")
                 or lower.endswith(" " + w)]
        if found:
            flagged.append((t, found))
            all_flags.extend(found)
    return {
        "label": label,
        "n_texts": len(texts),
        "n_flagged": len(flagged),
        "flag_rate": len(flagged) / max(len(texts), 1),
        "flagged_examples": flagged[:5],
        "top_flags": sorted(set(all_flags), key=all_flags.count)[:10][::-1],
    }


# ------------------------------------------------------------------ stimuli
# 160 training pairs + 60 validation pairs per variable (using first 100 for train, last 60 for val).
# All sentences must NOT contain emotion words. Each entry = (hi_text, lo_text).
# After contamination check, any flagged pairs will be removed.

STIMULI: dict[str, list[tuple[str, str]]] = {}

# ------ U: Uncertainty (high next-token entropy vs. low entropy) ------
# hi = uncertain/ambiguous situation; lo = certain/determined situation
STIMULI["U"] = [
    # Domain: Scientific measurements
    ("The repeated trials showed widely varying outcomes. No consistent pattern could be identified.", "The repeated trials showed identical outcomes. The pattern was completely consistent."),
    ("The five independent measurements differed substantially. The true value remained unclear.", "The five independent measurements agreed exactly. The true value was precisely determined."),
    ("The replications produced inconsistent results. The parameter estimate was unreliable.", "The replications produced identical results. The parameter estimate was highly reliable."),
    ("The instrument readings fluctuated continuously. No stable value could be recorded.", "The instrument readings remained constant. A stable value was recorded immediately."),
    ("The analysis produced three equally plausible outcomes. No single result could be confirmed.", "The analysis produced one unambiguous outcome. The single result was confirmed."),
    ("High measurement noise obscured the signal. The underlying value was indeterminate.", "The measurement noise was negligible. The underlying value was clearly determined."),
    ("The replicate samples produced divergent estimates. The standard deviation was large.", "The replicate samples produced convergent estimates. The standard deviation was near zero."),
    ("Initial calibration attempts were inconsistent. The optimal setting could not be determined.", "Initial calibration attempts were consistent. The optimal setting was determined immediately."),
    ("The dataset contained contradictory records. The correct interpretation was unclear.", "The dataset contained only consistent records. The interpretation was straightforward."),
    ("Results from the two laboratories diverged significantly. No consensus value was available.", "Results from the two laboratories matched exactly. The consensus value was clear."),
    # Domain: Forecasting
    ("The forecast models disagreed substantially. The projected outcome spanned a wide range.", "The forecast models agreed completely. The projected outcome was well-defined."),
    ("The prediction intervals were extremely wide. The expected outcome was highly uncertain.", "The prediction intervals were narrow. The expected outcome was precisely specified."),
    ("Economic indicators pointed in conflicting directions. The future trajectory remained open.", "Economic indicators pointed uniformly. The future trajectory was well-established."),
    ("The ensemble of projections showed no convergence. Future conditions were unpredictable.", "The ensemble of projections showed tight convergence. Future conditions were well-predicted."),
    ("Climate projections diverged across the five scenarios. No single outcome was most likely.", "Climate projections agreed across all five scenarios. One outcome was clearly most likely."),
    ("The expert panel could not agree on a single estimate. Uncertainty remained high.", "The expert panel agreed on a single estimate. Uncertainty was minimal."),
    ("Survey responses were distributed roughly equally across all options. No preference emerged.", "Survey responses were concentrated at one option. The preference was clear."),
    ("The stock could move in multiple directions. The direction of the next move was unclear.", "The stock had a strongly established trend. The direction of the next move was clear."),
    ("Multiple competing hypotheses fit the available data equally well.", "Only one hypothesis fit the available data. All alternatives were rejected."),
    ("The polling data showed the two candidates within the margin of error.", "The polling data showed one candidate far ahead. The leader was clear."),
    # Domain: Diagnostic/Evaluation
    ("The diagnostic criteria were met inconsistently. The classification was ambiguous.", "The diagnostic criteria were fully met. The classification was unambiguous."),
    ("The test results did not clearly support or exclude any of the candidate diagnoses.", "The test results clearly confirmed one diagnosis and excluded all others."),
    ("The evaluation scores fell in the borderline zone. The final determination was pending.", "The evaluation scores fell clearly in the passing zone. The final determination was straightforward."),
    ("Both interpretations of the signal were technically feasible. Resolution was required.", "Only one interpretation of the signal was technically feasible. No resolution was needed."),
    ("The images contained multiple structures that could account for the observation.", "The image contained only one structure that could account for the observation."),
    ("The chemical analysis identified several candidate compounds with similar properties.", "The chemical analysis identified one compound unambiguously."),
    ("The behavioral record was inconsistent. The underlying cause remained unclear.", "The behavioral record was consistent. The underlying cause was clear."),
    ("Two different protocols produced conflicting results. The correct procedure was unclear.", "Two different protocols produced identical results. The correct procedure was confirmed."),
    ("The instrument output was noisy and difficult to interpret.", "The instrument output was clean and straightforward to interpret."),
    ("The statistical test did not reach a definitive conclusion.", "The statistical test reached a definitive conclusion immediately."),
    # Domain: Engineering/Technical
    ("The simulation outputs varied across the parameter space. No optimal setting was apparent.", "The simulation outputs converged across the parameter space. The optimal setting was apparent."),
    ("Multiple system configurations met the minimum requirements. The best choice was unclear.", "Only one system configuration met the requirements. The choice was clear."),
    ("The diagnostic routine returned an indeterminate status. Further investigation was needed.", "The diagnostic routine returned a definitive status. No further investigation was needed."),
    ("The tolerances overlapped between the two designs. Neither was clearly superior.", "The tolerances did not overlap. One design was clearly superior."),
    ("Several root causes could account for the malfunction. Isolation was required.", "Only one root cause could account for the malfunction. No isolation was needed."),
    ("The boundary conditions were not fully specified. The solution was not unique.", "The boundary conditions were fully specified. The solution was unique."),
    ("The control system could respond in several ways. The response was not predetermined.", "The control system had a single programmed response. The response was completely predetermined."),
    ("The network routing tables contained conflicting entries. The path was ambiguous.", "The network routing tables were consistent. The path was unambiguous."),
    ("The compilation failed with multiple possible fixes. The correct fix was not obvious.", "The compilation failed with one clear fix. The correction was obvious."),
    ("The access control policy produced different results on different test cases.", "The access control policy produced consistent results across all test cases."),
    # Domain: Decision-making contexts
    ("All available options had similar projected costs. The optimal choice was not obvious.", "One option had a substantially lower projected cost. The optimal choice was obvious."),
    ("The team could not agree on a direction. The available paths were roughly equivalent.", "The team immediately agreed on one direction. It was clearly the best available path."),
    ("The contract terms were standard for the industry. Any of the five vendors would have been acceptable.", "One vendor offered significantly better terms. The choice was obvious."),
    ("The allocation of resources among the competing projects was not straightforward.", "One project had a much higher priority. The resource allocation was straightforward."),
    ("Both courses of action had nearly equal expected outcomes. The selection criteria were unclear.", "One course of action had a substantially higher expected outcome. Selection was clear."),
    ("The committee remained divided after hours of deliberation. The vote was expected to be close.", "The committee reached consensus quickly. The outcome was not in doubt."),
    ("Three equally qualified applicants remained in the final round. The selection was difficult.", "One applicant was clearly more qualified. The selection was straightforward."),
    ("The proposed budget could be justified or rejected on the basis of available data.", "The proposed budget was clearly justified by all available data."),
    ("Each of the four strategies had comparable support in the literature.", "One strategy had overwhelming support in the literature. Others were secondary."),
    ("The two designs had complementary strengths. The final selection would depend on context.", "One design was superior across all relevant dimensions. The selection was context-independent."),
    # Domain: Physical/Natural systems
    ("The particle's location was spread across a large region. Its position was indeterminate.", "The particle's location was confined to a small region. Its position was well-determined."),
    ("The gas pressure in the vessel could not be predicted from available information.", "The gas pressure in the vessel was precisely determined from available information."),
    ("Turbulent conditions made the fluid flow pattern difficult to predict.", "Laminar conditions made the fluid flow pattern easy to predict."),
    ("The magnetic field orientation varied across the sample. No preferred direction existed.", "The magnetic field orientation was uniform across the sample. The direction was well-defined."),
    ("The initial conditions were not fully known. The trajectory could not be computed.", "The initial conditions were fully specified. The trajectory was computed exactly."),
    ("The system had multiple stable equilibria. The final state depended on the initial perturbation.", "The system had a single stable equilibrium. The final state was independent of the initial perturbation."),
    ("The wave interference pattern changed depending on small variations in phase.", "The wave interference pattern was fixed regardless of small variations in phase."),
    ("Temperature gradients were distributed non-uniformly. The local value varied by location.", "Temperature was distributed uniformly. The local value was identical everywhere."),
    ("The composition of the mixture varied throughout the sample.", "The composition of the mixture was uniform throughout the sample."),
    ("The timing of the peak was difficult to predict from the given data.", "The timing of the peak was easily predicted from the given data."),
    # Domain: Information/Communication
    ("The transmitted message contained checksum errors. The original content could not be verified.", "The transmitted message contained no errors. The original content was verified."),
    ("The document was stored in an ambiguous format. Multiple parsers produced different outputs.", "The document was stored in a well-defined format. All parsers produced identical output."),
    ("The input could match several different patterns. The correct interpretation was unclear.", "The input matched only one pattern. The interpretation was unambiguous."),
    ("The two data sources gave contradictory values for the same field.", "The two data sources gave identical values for the same field."),
    ("The compressed archive contained files with conflicting version numbers.", "The compressed archive contained files with consistent version numbers."),
    ("The reference book contained entries with conflicting dates for the same event.", "The reference book contained entries with consistent dates for the same event."),
    ("The map labels were inconsistent with the legend. The region boundaries were unclear.", "The map labels were consistent with the legend. The region boundaries were clear."),
    ("The numerical value was listed differently in three separate sections of the report.", "The numerical value was listed identically in all three sections of the report."),
    ("The code could be parsed as either a function definition or a declaration.", "The code could only be parsed as a function definition."),
    ("The table contained duplicate rows with differing values in the key column.", "The table contained no duplicate rows. Each key column value was unique."),
    # --- Additional U pairs: routing/optimization ---
    ("The network routing problem had multiple equally optimal solutions.", "The network routing problem had a single optimal solution. The path was uniquely determined."),
    ("Two variable assignments achieved the same minimum cost. The optimal solution was not unique.", "One variable assignment achieved the minimum cost. The optimal solution was unique."),
    ("The constraint problem had many feasible solutions with identical objective values.", "The constraint problem had one feasible solution. The optimal solution was forced."),
    ("The scheduler produced four valid orderings with equal total weighted completion time.", "The scheduler produced one valid ordering with the minimum completion time."),
    ("Multiple spanning trees of equal minimum weight existed in the graph. No single tree was preferred.", "The minimum spanning tree was unique."),
    ("Equivalent paths through three different relay nodes satisfied the routing requirements.", "One path satisfied the routing requirements. All alternatives were suboptimal."),
    ("Two production configurations had identical estimated throughput. The selection was arbitrary.", "One production configuration had substantially higher throughput. The selection was clear."),
    ("The resource allocation problem had no unique optimal assignment. Multiple assignments tied.", "The resource allocation problem had a unique optimal assignment."),
    ("Several operating points met the target performance specification.", "One operating point met the target performance specification."),
    ("Multiple data partitions had equal clustering quality scores. The partition was not determined.", "One data partition had the highest clustering quality score."),
    # --- Additional U pairs: sequence analysis ---
    ("The read aligned to four genome positions with equal mapping quality.", "The read aligned to a single genome position with high confidence."),
    ("The structure prediction returned three equally probable conformations.", "The structure prediction returned one strongly preferred conformation."),
    ("The variant could be classified as either benign or pathogenic based on the available evidence.", "The variant was classified as pathogenic by all available evidence."),
    ("The expressed gene could be assigned to either of two overlapping functional categories.", "The expressed gene was assigned to one functional category with high confidence."),
    ("The optimal sequence alignment admitted several equally valid gap placements.", "The optimal alignment admitted only one valid gap placement."),
    ("The phylogenetic analysis returned three equally supported topologies.", "The phylogenetic analysis returned one strongly supported topology."),
    ("The candidate binding site could be attributed to multiple transcription factors.", "The candidate binding site was attributed to one transcription factor with high confidence."),
    ("The marker was associated with two phenotypes in the population.", "The marker was associated with one phenotype across all tested populations."),
    ("The functional annotation remained ambiguous. Multiple pathways were implicated.", "The functional annotation was clear. The gene was assigned to one pathway."),
    ("The transcript could be generated by two different splicing mechanisms.", "The transcript was generated by one identified splicing mechanism."),
    # --- Additional U pairs: survey analysis ---
    ("Respondents were distributed roughly equally among five response options.", "Respondents were concentrated in one option. The preference was clear."),
    ("The distribution was bimodal. The measure of central tendency was unclear.", "The distribution was unimodal. The central tendency was well-defined."),
    ("The results were within the margin of error for three competing interpretations.", "The results were clearly outside the margin of error. One interpretation was supported."),
    ("Two statistical models fit the data equally well. The preferred model was unclear.", "One model fit the data substantially better than all alternatives."),
    ("Two-factor and three-factor solutions fit the questionnaire data equally well.", "A single two-factor solution was best supported by the data."),
    ("The response pattern was consistent with either a learning effect or a fatigue effect.", "The response pattern was consistent only with a learning effect."),
    ("Two demographic groups gave identical mean responses. No group effect was detectable.", "Two demographic groups gave substantially different mean responses."),
    ("Scale items loaded onto two correlated factors. The construct boundaries were unclear.", "Scale items loaded onto a single factor. The construct was well-defined."),
    ("The trend was consistent with either an accelerating or a decelerating process.", "The trend was clearly linear with a well-estimated slope."),
    ("Multiple imputation methods produced substantially different estimated proportions.", "All imputation methods produced nearly identical estimated proportions."),
    # --- Additional U pairs: structural assessment ---
    ("The load path analysis revealed three possible failure modes with similar probability.", "The load path analysis revealed one dominant failure mode."),
    ("The crack propagation direction could not be determined from the surface evidence.", "The crack propagation direction was determined from the fracture surface pattern."),
    ("The residual stress in the weld could be compressive or tensile based on the measurements.", "The residual stress was confirmed to be compressive based on precise measurements."),
    ("The measured deflections were consistent with two different support condition assumptions.", "The measured deflections were consistent with only one support condition assumption."),
    ("The fatigue damage could not be isolated to a single component or joint.", "The fatigue damage was isolated to a single component with certainty."),
    ("The load rating depended strongly on assumed material properties. Multiple estimates were valid.", "The load rating was well-determined from directly measured material properties."),
    ("The settlement pattern was consistent with either soft-layer consolidation or differential loading.", "The settlement pattern was attributable to a single identified mechanism."),
    ("The corrosion mechanism could not be distinguished from the visual evidence alone.", "The corrosion mechanism was identified from the evidence as uniform corrosion."),
    ("The vibration frequency of the system had not been isolated from the ambient noise.", "The vibration frequency was clearly identified from the spectral analysis."),
    ("The boundary conditions for the analysis had not been fully defined from the available documents.", "The boundary conditions were fully defined from the available documents."),
    # --- Additional U pairs: environmental monitoring ---
    ("The contamination source could not be traced to a single facility.", "The contamination was traced to a single facility with high confidence."),
    ("The measured concentration fell between two regulatory thresholds. The classification was unclear.", "The measured concentration was clearly below the lower regulatory threshold."),
    ("The air quality index could be classified as moderate or unhealthy depending on the calculation method.", "The air quality index was clearly in the good category under any calculation method."),
    ("The groundwater flow direction varied across the site. No single direction dominated.", "The groundwater flow direction was uniform across the site."),
    ("The species identification of the sampled organism required additional laboratory analysis.", "The species identification was confirmed in the field without additional analysis."),
    ("The nutrient loading estimate spanned a wide range depending on assumed runoff coefficients.", "The nutrient loading estimate had narrow uncertainty bounds."),
    ("The source attribution was unclear because the wind direction shifted during sampling.", "The source attribution was clear because the wind direction was constant during sampling."),
    ("The thermocline depth was not sharply defined. The temperature profile showed a gradual transition.", "The thermocline depth was sharply defined by a clear discontinuity in the temperature profile."),
    ("Both point source and non-point source contributions to the pollutant load were plausible.", "Only point source contributions were consistent with the spatial pattern."),
    ("The erosion rate estimate varied by a factor of three across calculation methods.", "The erosion rate estimate was consistent across all calculation methods."),
    # --- Additional U pairs: algorithm behavior ---
    ("The iterative algorithm had not converged. Multiple stopping criteria gave different termination points.", "The algorithm had converged. All stopping criteria agreed on termination."),
    ("The model parameters could not be uniquely identified from the available training data.", "The model parameters were uniquely identified from the training data."),
    ("The classifier decision boundary could be drawn in multiple ways with equal training accuracy.", "The classifier had a unique decision boundary that minimized the training loss."),
    ("The optimization converged to different solutions from different initializations.", "The optimization converged to the same solution from any initialization."),
    ("The pruning of the decision tree could proceed in two different ways with equal validation performance.", "The decision tree pruning had a single optimal stopping point."),
    ("The document was classified into two categories with equal probability by the trained model.", "The document was classified into one category with high probability."),
    ("Multiple feature subsets achieved the same classification accuracy on the validation set.", "One feature subset achieved a substantially higher accuracy than all others."),
    ("Gradient descent was highly sensitive to the learning rate. No clearly optimal setting was found.", "The gradient descent converged to the global optimum regardless of the learning rate."),
    ("Three hyperparameter configurations had identical cross-validation scores.", "One hyperparameter configuration was clearly superior."),
    ("The sentence parsing admitted two valid syntactic structures.", "The sentence parsing admitted only one valid syntactic structure."),
    # --- Additional U pairs: process engineering ---
    ("The optimal operating condition was not identified. The response surface was flat across a wide region.", "The optimal operating condition was identified at a clear peak in the response surface."),
    ("Two reaction pathways competed at the target temperature. Product selectivity was unclear.", "One reaction pathway dominated at the target temperature. Product selectivity was high."),
    ("The process parameter had not reached a steady state. The operating point was fluctuating.", "The process parameter had reached a stable steady state at the target setpoint."),
    ("The mixing conditions produced a concentration gradient. Local values varied throughout the vessel.", "The mixing conditions produced a uniform concentration throughout the vessel."),
    ("The catalyst deactivation was consistent with either poisoning or sintering.", "The catalyst deactivation was confirmed to be caused by sintering."),
    ("The particle size distribution was broad. The mean particle size was not well-defined.", "The particle size distribution was narrow. The mean particle size was well-defined."),
    ("The drying endpoint was not sharply defined. Moisture content decreased gradually.", "The drying endpoint was sharply defined by an abrupt drop in moisture content."),
    ("The separation factor varied across the column profile.", "The separation factor was constant across the column profile."),
    ("Two product grades met the minimum specification. The selection was not determined.", "One product grade clearly met the specification. The selection was determined."),
    ("The phase behavior of the mixture could not be described by a single dominant phase.", "The phase behavior was dominated by a single well-defined phase."),
    # --- Additional U pairs: climate / meteorology ---
    ("The storm track could follow either of two branches in the ensemble forecast.", "The storm track was well-constrained. All ensemble members agreed."),
    ("The long-range precipitation forecast had high uncertainty. Wet and dry outcomes were equally probable.", "The long-range forecast was precise. The confidence interval was narrow."),
    ("The attribution of the temperature anomaly to natural variability or external forcing was unclear.", "The temperature anomaly was attributed to external forcing with high confidence."),
    ("The sea surface temperature could be driven by either oceanic circulation or local atmospheric forcing.", "The sea surface temperature was driven by oceanic circulation, confirmed by the data."),
    ("The timing of the season transition was unclear. It could occur over a range of several weeks.", "The timing of the season transition was well-determined from historical patterns."),
    ("The model ensemble showed diverging trajectories for the precipitation pattern after three days.", "The ensemble showed converging trajectories throughout the forecast period."),
    ("The strength of the teleconnection pattern could not be established from the available record.", "The strength of the teleconnection was well-established from a long observational record."),
    ("The localized temperature measurement could represent either a physical cold pool or an instrument error.", "The localized measurement was confirmed as a physical cold pool from additional sensors."),
    ("The historical trend in the hydrological record was not distinguishable from interannual variability.", "The historical trend was clearly distinguishable from interannual variability."),
    ("The relative contributions of two circulation systems to the weather pattern were unclear.", "The weather pattern was attributable to one dominant circulation system."),
    # --- Additional U pairs: open-ended settings ---
    ("The model had access to multiple plausible completions at each generation step.", "The model had access to only one valid completion at each generation step."),
    ("The routing algorithm could assign the job to any of several available nodes with roughly equal fitness.", "The routing algorithm had one qualified node available. No other assignment was possible."),
    ("The measurement was affected by multiple independent sources of random noise.", "The measurement was dominated by a single deterministic signal with negligible noise."),
    ("The parameter could take any value over a continuous range, and the optimal value was unknown.", "The parameter had a unique optimal value that had been determined analytically."),
    ("Several competing hypotheses could account for the observed data with similar posterior probability.", "Only one hypothesis was consistent with the observed data under the given model."),
    ("The outcome depended on the interaction of three stochastic variables whose joint distribution was unknown.", "The outcome was a deterministic function of one measured variable with no random component."),
    ("The process had multiple stable equilibria and could converge to any one of them from the given starting point.", "The process had one globally stable equilibrium and converged there from any starting point."),
    ("The inference procedure was sensitive to the choice of prior and multiple reasonable priors gave different conclusions.", "The inference procedure was dominated by the likelihood and was insensitive to the prior choice."),
    ("The document could be classified into any of several plausible categories depending on context.", "The document had a unique correct category defined by the classification standard."),
    ("The experimental conditions were not fully specified, leaving multiple valid interpretations of the protocol.", "The experimental conditions were fully specified, leaving no room for alternative interpretations."),
    # Validation texts for U (actual entropy measurement — first 60 entries of the list become val_texts)
    # These are single texts (not pairs); we compute actual next-token entropy
    # They are stored separately below.
]

# Validation texts for U: first 60 items have known expected entropy direction.
# lo_ent = deterministic completions (well-known facts cut off before last word)
# hi_ent = open-ended or ambiguous completions
U_VAL_TEXTS = [
    # LO-entropy texts (clear, predictable next token)
    "The chemical symbol for gold is",
    "The number of days in a standard week is",
    "Water freezes at zero degrees",
    "The capital city of Japan is",
    "The speed of light in a vacuum is approximately",
    "The human body has two",
    "A triangle has three",
    "The sum of two and two is",
    "Carbon dioxide consists of one carbon and two",
    "The Earth orbits the",
    "The periodic table element with atomic number 1 is",
    "The number of continents on Earth is",
    "Boiling point of pure water at sea level is one hundred degrees",
    "The largest ocean on Earth is the",
    "A decade contains",
    "The first planet from the sun is",
    "Humans have exactly two",
    "The square root of one hundred is",
    "A kilometer contains one",
    "The binary representation of the decimal number eight is",
    "The North Pole is located in the Arctic, while the South Pole is located in",
    "The hardest natural mineral is",
    "In a right triangle, the side opposite the right angle is called the",
    "A circle is defined as all points equidistant from a",
    "Light travels faster than",
    "The metric prefix kilo means one",
    "An atom consists of protons, neutrons, and",
    "The human brain is divided into two",
    "The sum of the angles in a triangle is one hundred and eighty",
    "The process by which plants convert sunlight into energy is called",
    # HI-entropy texts (ambiguous, open-ended)
    "In terms of future applications, this research could potentially",
    "The experimental conditions were varied, and the recorded measurements ranged across",
    "Whether the proposed solution would generalize to other settings depends on",
    "Given the available evidence, the most defensible conclusion might be",
    "Looking at the aggregate data, one could interpret the results as indicating",
    "The long-term impact of this intervention on the system is likely to include",
    "Depending on initial conditions, the model predicts that the final outcome could be",
    "Among the several competing explanations, the available evidence most strongly supports",
    "The feasibility of the approach under real-world conditions remains a matter of",
    "Future work in this area should probably focus on",
    "The experimental results, while suggestive, do not conclusively establish",
    "If we assume that the trend continues, then in ten years the value could be",
    "The main limitation of this approach is that it",
    "Whether the effect is causal or merely correlational depends on",
    "The practical implications of this finding are still being",
    "One possible explanation for the discrepancy between the two measurements is that",
    "In a different context, the same technique might",
    "Several factors could account for the observed variability, including",
    "The reliability of the method depends heavily on",
    "It is currently unclear whether the observed pattern will",
    "The range of possible outcomes under these conditions spans",
    "Without additional data, we cannot determine whether",
    "The choice between the two approaches depends on the",
    "What happens next in this scenario is not fully determined by",
    "The model's predictions diverge significantly when the input",
    "Whether the system will converge to a stable state depends on",
    "The experimental design cannot distinguish between",
    "Future trajectories for this process are sensitive to",
    "The correct interpretation of this result remains a subject of",
    "Given the measurement uncertainty, the actual value could be anywhere in the range from",
]

# ------ S: Surprisal / Expectation Violation ------
# hi = unexpected/surprising event; lo = expected/routine event
STIMULI["S"] = [
    ("The forecast called for clear skies all week, but it snowed heavily on Tuesday morning.", "The forecast called for clear skies all week, and the skies remained clear all week."),
    ("The machine had run without issue for ten years; then it stopped unexpectedly during a routine check.", "The machine had run without issue for ten years and continued to run without issue."),
    ("The meeting was scheduled for Monday morning, but it was moved without notice to Thursday afternoon.", "The meeting was scheduled for Monday morning and took place on Monday morning as planned."),
    ("The laboratory results showed the opposite of what all prior studies had indicated.", "The laboratory results confirmed exactly what all prior studies had indicated."),
    ("The new product launch attracted ten times more orders than the team had projected.", "The new product launch attracted roughly the number of orders the team had projected."),
    ("The bridge, rated to hold fifty tons, collapsed under a load of twelve tons.", "The bridge, rated to hold fifty tons, held a load of forty tons without issue."),
    ("The patient responded to the treatment within two hours, far faster than the standard timeline.", "The patient responded to the treatment within the expected standard timeline."),
    ("The algorithm, trained on simple inputs, generalized perfectly to highly complex inputs.", "The algorithm, trained on simple inputs, performed moderately on complex inputs as expected."),
    ("The annual report showed revenue had declined despite record sales volume.", "The annual report showed revenue had increased alongside record sales volume."),
    ("The candidate, polling far behind, won the election by a wide margin.", "The candidate, leading in the polls, won the election by a margin consistent with the polls."),
    ("The structure completed in the morning had collapsed entirely by the afternoon.", "The structure completed in the morning remained intact through the following week."),
    ("The simulation reached a stable equilibrium in under one second, far sooner than predicted.", "The simulation reached a stable equilibrium after the predicted number of iterations."),
    ("The crop yield tripled the previous year's level despite less rainfall.", "The crop yield was similar to the previous year's level given comparable rainfall."),
    ("The two chemicals, considered inert in combination, produced a violent reaction.", "The two chemicals, considered inert in combination, remained inert as expected."),
    ("After failing every preliminary trial, the system succeeded on the first full-scale test.", "After passing every preliminary trial, the system succeeded on the first full-scale test."),
    ("The shipment, expected to take two weeks, arrived on the following morning.", "The shipment, expected to take two weeks, arrived after fourteen days as expected."),
    ("The standard protocol produced the wrong output for every test case in the validation set.", "The standard protocol produced the correct output for every test case in the validation set."),
    ("The building that passed all code inspections was found to have a severe structural defect.", "The building that passed all code inspections was confirmed to be structurally sound."),
    ("The long-established formula gave incorrect predictions when applied to the new data.", "The long-established formula gave accurate predictions when applied to the new data."),
    ("The study that replicated with high precision for twenty years failed to replicate in the latest attempt.", "The study that replicated with high precision for twenty years replicated again in the latest attempt."),
    ("The power consumption of the new device was ninety percent lower than engineering calculations had suggested.", "The power consumption of the new device matched the engineering calculations."),
    ("The plant species introduced as a small population covered the entire reserve within a single season.", "The plant species introduced as a small population expanded gradually over five seasons."),
    ("The low-budget production achieved a commercial return twenty times higher than its production cost.", "The low-budget production achieved a commercial return consistent with its production cost."),
    ("The expert who reviewed the code declared it bug-free; the first deployment revealed forty-seven bugs.", "The expert who reviewed the code declared it bug-free, and the first deployment confirmed this."),
    ("The city's water infrastructure, recently upgraded, failed on the first day of operation.", "The city's water infrastructure, recently upgraded, performed reliably from the first day of operation."),
    ("The instrument, calibrated minutes earlier, returned readings off by an order of magnitude.", "The instrument, calibrated minutes earlier, returned readings within the expected tolerance."),
    ("The vehicle, certified as fully operational, stalled two blocks from the facility.", "The vehicle, certified as fully operational, performed without issue throughout the day."),
    ("The contract, signed by both parties, was found to lack a binding clause on the main obligation.", "The contract, signed by both parties, contained a binding clause on every obligation."),
    ("The chemical that had been used safely for decades was reclassified as a significant health risk.", "The chemical that had been used safely for decades continued to be classified as safe."),
    ("The statistical model with the best validation score produced the worst performance on deployment.", "The statistical model with the best validation score produced the best performance on deployment."),
    ("The simple procedure required six times the standard time to complete on the actual device.", "The simple procedure required the standard time to complete on the actual device."),
    ("The backup system, tested monthly, did not activate during the actual outage.", "The backup system, tested monthly, activated correctly during the actual outage."),
    ("The protective layer, designed to last decades, degraded within the first year of exposure.", "The protective layer, designed to last decades, showed no degradation after five years of exposure."),
    ("The well-validated instrument showed a systematic offset only when used under field conditions.", "The well-validated instrument showed no systematic offset under field conditions."),
    ("The low-dose formulation produced the same effect as the high-dose formulation.", "The high-dose formulation produced a stronger effect than the low-dose formulation."),
    ("The dataset, described as containing only valid records, included a large number of corrupted entries.", "The dataset, described as containing only valid records, contained no corrupted entries."),
    ("The experiment designed to show no effect produced a large and consistent effect.", "The experiment designed to show no effect showed no effect, confirming the expectation."),
    ("The network, designed with redundant paths, had a single point of failure that was not identified.", "The network, designed with redundant paths, had no single points of failure, as intended."),
    ("The first-generation prototype outperformed the final production model on the core metric.", "The final production model outperformed the first-generation prototype on the core metric."),
    ("The system that passed the stress test at twice its rated capacity failed at normal load.", "The system that passed the stress test at twice its rated capacity continued to perform at normal load."),
    ("After operating in cold regions for two decades, the material failed in a moderate-temperature environment.", "After operating in cold regions for two decades, the material continued to perform in a moderate-temperature environment."),
    ("The chemical reaction that was expected to take weeks completed within seconds.", "The chemical reaction completed within the expected timeframe of two weeks."),
    ("The organization with the highest regulatory compliance score had the most compliance violations.", "The organization with the highest regulatory compliance score had the fewest compliance violations."),
    ("The least experienced team member identified the error that all senior members had overlooked.", "The most experienced team member identified the error that junior members had overlooked."),
    ("The filter that passed all standard contaminants blocked the target compound completely.", "The filter that passed all standard contaminants also passed the target compound."),
    ("The region with the highest annual rainfall recorded its driest year on record.", "The region with the highest annual rainfall recorded above-average rainfall as expected."),
    ("The structure built from the most durable material failed before the one built from the weakest.", "The structure built from the most durable material lasted longer than the one built from the weakest."),
    ("The team that dominated every qualifying round finished last in the final competition.", "The team that dominated every qualifying round finished first in the final competition."),
    ("The safety mechanism activated under conditions that were not classified as hazardous.", "The safety mechanism activated under conditions that were classified as hazardous."),
    ("The parameter estimated with high precision turned out to be irrelevant to the outcome.", "The parameter estimated with high precision turned out to be the key factor in the outcome."),
    # Validation pairs (not used for direction, used for AUC)
    ("The well-established benchmark was surpassed by a wide margin on the first attempt.", "The well-established benchmark was matched closely on the first attempt, as expected."),
    ("The least likely outcome occurred in three consecutive independent trials.", "The most likely outcome occurred in three consecutive independent trials."),
    ("The completed prototype failed on the first activation despite extensive prior testing.", "The completed prototype functioned correctly on the first activation."),
    ("The final product deviated substantially from the design specification.", "The final product matched the design specification."),
    ("The result that contradicted all prior evidence was reproduced in an independent laboratory.", "The result that confirmed all prior evidence was reproduced in an independent laboratory."),
    ("The long-term trend reversed abruptly without any preceding signal.", "The long-term trend continued in the established direction."),
    ("The low-priority issue caused the system to halt unexpectedly.", "The high-priority issue was resolved and the system continued operating."),
    ("The standard control produced the same response as the experimental condition.", "The experimental condition produced a different response than the standard control."),
    ("The structure completed just hours earlier showed significant deformation the following morning.", "The structure completed just hours earlier remained intact over the following weeks."),
    ("The low-yield process produced the highest-quality output in the batch.", "The high-yield process produced the highest-quality output in the batch."),
    ("The final draft of the document contained a critical error not found in any earlier draft.", "Each successive draft of the document had fewer errors than the previous one."),
    ("The larger budget led to lower output than the smaller budget had produced.", "The larger budget led to higher output than the smaller budget had produced."),
    ("The well-funded team completed fewer milestones than the unfunded team in the same period.", "The well-funded team completed more milestones than the unfunded team in the same period."),
    ("The extended testing period revealed no issues, but the first production run revealed a major defect.", "The extended testing period revealed the same issues that appeared in the first production run."),
    ("The two results, obtained by the same procedure, differed by an order of magnitude.", "The two results, obtained by the same procedure, agreed within measurement uncertainty."),
    ("The standard reagent, used without modification, produced an atypical result.", "The standard reagent, used without modification, produced the typical result."),
    ("The parameter that had always been negligible became the dominant factor in the new context.", "The parameter that had always been important remained the dominant factor in the new context."),
    ("The simple baseline outperformed the complex optimized system by a large margin.", "The complex optimized system outperformed the simple baseline by a large margin."),
    ("The intervention that reduced risk in one domain increased risk in another domain.", "The intervention that reduced risk in one domain also reduced risk in the adjacent domain."),
    ("The variable that everyone expected to predict the outcome had no predictive value.", "The variable that was predicted to be most informative turned out to be the most informative."),
    # --- Additional S pairs: positive unexpected events (hi = good surprise, lo = expected) ---
    ("The untested approach solved the problem in a single step. Standard methods had required twenty iterations.", "The standard approach solved the problem in the expected number of iterations."),
    ("The lowest-bid supplier delivered components at twice the specified quality level.", "The supplier delivered components at the specified quality level."),
    ("The brief pilot program demonstrated gains three times larger than any prior full-scale implementation.", "The full-scale implementation demonstrated the expected performance gain."),
    ("The revised procedure reduced waste output to near zero, well below the targeted fifty-percent reduction.", "The revised procedure reduced waste output by fifty percent as projected."),
    ("The team completed six months of scheduled work in four weeks.", "The team completed the work within the scheduled six months."),
    ("The first prototype passed all stress tests at twice the rated design load.", "The first prototype passed all stress tests at the rated design load."),
    ("The simplified two-variable model predicted outcomes more accurately than the fifty-variable model.", "The complex fifty-variable model predicted outcomes more accurately than the simplified model."),
    ("The brief training intervention produced gains that persisted for the entire study period.", "The extended training intervention produced the expected performance gains."),
    ("The low-cost material performed identically to the premium-grade material in all comparative tests.", "The premium-grade material outperformed the low-cost material in comparative tests."),
    ("The decommissioned unit restarted without issue after two years of storage.", "The continuously operating unit restarted without issue after a scheduled shutdown."),
    ("The manual method produced a result in less time than the automated system under identical conditions.", "The automated system produced a result in less time than the manual method."),
    ("The least-modified version of the protocol produced the highest yield across all tested variations.", "The most-optimized version of the protocol produced the highest yield."),
    ("The first-pass synthesis produced a purity level that normally required three purification cycles.", "The synthesis required three purification cycles to reach the specified purity level."),
    ("The archived sample, thought to be degraded, yielded a full and interpretable dataset.", "The freshly collected sample yielded a full dataset as expected."),
    ("The error that had been reported for years was resolved by a single-character correction.", "The error was resolved after extensive analysis and multiple code changes."),
    ("The recovery from the hardware failure was complete within minutes; prior estimates had suggested days.", "The recovery from the hardware failure took the expected number of days."),
    ("The instrument that had not been used in five years returned accurate readings immediately on restart.", "The instrument that had been used continuously returned accurate readings."),
    ("The spare part that had been replaced as a precaution was the only functioning component in the system.", "The spare part replacement was confirmed as a precaution; no active faults were found."),
    ("The alternative material, previously considered unsuitable, met all performance criteria under the revised test.", "The standard material met all performance criteria under the test."),
    ("The system that had been retired as obsolete proved more capable than its replacement on the new task.", "The current system proved more capable than the retired system on the new task."),
    ("The untrained operator completed the calibration correctly without assistance.", "The trained operator completed the calibration correctly as expected."),
    ("The reduced sample size produced an estimate with the same precision as the full sample.", "The full sample produced a more precise estimate than the reduced sample."),
    ("The integration of a previously incompatible component required no modification.", "The integration of the compatible component required minor modification."),
    ("The simple model extrapolated correctly to conditions far outside its training range.", "The complex model extrapolated correctly to conditions near its training range."),
    ("The process that had been run only twice before at pilot scale operated without issue at full scale.", "The process that had been validated at pilot scale operated without issue at full scale."),
    ("The rough prototype demonstrated all core capabilities during its first demonstration.", "The polished prototype demonstrated all core capabilities during its first demonstration."),
    ("The batch produced under the worst environmental conditions during the study achieved the highest quality.", "The batch produced under the best environmental conditions achieved the highest quality."),
    ("The student's correction to the established formula was verified by an independent derivation.", "The established formula was verified by an independent derivation."),
    ("The process change implemented for a different purpose also resolved a long-standing quality issue.", "The process change improved the targeted metric without affecting other outcomes."),
    ("The first revision incorporated all reviewer feedback, requiring no further changes.", "The first revision addressed most feedback and required minor further changes."),
    ("The older algorithm outperformed the newer algorithm on the standard benchmark by a substantial margin.", "The newer algorithm outperformed the older algorithm on the standard benchmark."),
    ("The standard solution decomposed rapidly after preparation, yet still produced the expected product.", "The standard solution remained stable after preparation and produced the expected product."),
    ("The contaminated sample, expected to yield no results, produced a complete dataset.", "The clean sample produced a complete dataset as expected."),
    ("The report considered incomplete was found to contain all required information when re-examined.", "The completed report was confirmed to contain all required information."),
    ("The new standard reduced the required steps from twelve to two without reducing performance.", "The new standard reduced the required steps from twelve to ten."),
    ("The test facility that had never achieved the benchmark performed above it on the first attempt.", "The test facility that consistently achieved the benchmark performed above it."),
    ("The analytical method adapted from a different application produced superior results to the native method.", "The native method for the application produced the expected results."),
    ("The brief measurement period captured the full dynamics of the process.", "The extended measurement period captured the full dynamics of the process."),
    ("The untested configuration ran without errors under maximum load conditions.", "The tested configuration ran without errors under maximum load conditions."),
    ("The unvalidated shortcut in the calculation produced the same final result as the full validated procedure.", "The full validated procedure produced the expected result."),
    ("The measurement that could not be completed last year was completed in one hour with existing equipment.", "The measurement was completed in the expected time with the existing equipment."),
    ("The new participant reached expert performance on the first session.", "The new participant reached expert performance after the expected training period."),
    ("The low-cost material passed the accelerated aging test with a margin equal to the premium material.", "The premium material passed the accelerated aging test with a wider margin than the low-cost material."),
    ("The deferred maintenance window, expected to cause degradation, coincided with improved baseline performance.", "The deferred maintenance window was completed and performance returned to baseline as expected."),
    ("The basic configuration of the sensor, without calibration adjustments, matched the reference instrument.", "The adjusted configuration of the sensor matched the reference instrument."),
    # --- Additional S pairs: negative unexpected events (hi = bad surprise, lo = expected) ---
    ("The system that had passed all acceptance tests failed on its first day in service.", "The system that had passed all acceptance tests performed correctly on its first day in service."),
    ("The process that had run without issue for five years produced an off-spec batch without apparent cause.", "The process that had run without issue for five years continued to produce on-spec batches."),
    ("The protective coating, rated for ten years, degraded within the first season of use.", "The protective coating, rated for ten years, showed no degradation after three years of use."),
    ("A simple change to the system parameters caused a cascade failure across unrelated components.", "The simple change to the system parameters produced the expected localized effect."),
    ("The final inspection, performed with no known outstanding issues, identified a critical defect.", "The final inspection confirmed no defects, as expected from the process history."),
    ("The backup copy of the data was found to be corrupted when it was first accessed.", "The backup copy of the data was confirmed to be intact when first accessed."),
    ("The well-characterized reagent produced an anomalous reaction product in the final batch.", "The well-characterized reagent produced the expected reaction product."),
    ("The network upgrade, performed by certified specialists, introduced a new failure mode.", "The network upgrade restored full functionality as expected."),
    ("The finished product, cleared by quality control, was found to contain a foreign particle.", "The finished product, cleared by quality control, contained no foreign particles."),
    ("The recently certified component failed immediately upon installation.", "The recently certified component functioned normally upon installation."),
    ("The low-risk change request introduced a defect requiring the entire system to be rebuilt.", "The high-risk change request was implemented without introducing any defects."),
    ("The system designed to handle twice the operational load crashed at fifty percent of normal load.", "The system handled the operational load within its design specification."),
    ("The final assembly step, the simplest in the process, introduced the only defect in the entire build.", "The final assembly step was completed without introducing any defects."),
    ("The completed data transfer to the archive resulted in the deletion of the source data.", "The completed data transfer to the archive left the source data intact."),
    ("The standard material, specified for the application, failed the first compatibility test.", "The standard material, specified for the application, passed all compatibility tests."),
    ("The reference standard, used for three years, was found to have been contaminated from the outset.", "The reference standard was confirmed to be free of contamination after re-examination."),
    ("The system performed correctly during testing but failed immediately upon the first real-world use.", "The system performed correctly during testing and also during the first real-world use."),
    ("The upgrade intended to improve reliability introduced a new and previously unknown failure mode.", "The upgrade improved reliability as intended."),
    ("The recently replaced seal failed within hours of installation.", "The recently replaced seal functioned correctly for the expected service period."),
    ("The simple procedure, performed correctly, produced an incorrect result every time it was applied.", "The simple procedure produced the correct result every time it was applied."),
    ("The instrument that passed calibration in the morning had drifted substantially by the afternoon.", "The instrument that passed calibration in the morning retained its calibration throughout the day."),
    ("The calculation method used without issue for years gave an incorrect result for the specific input encountered.", "The calculation method gave the correct result for the specific input encountered."),
    ("The final test, the simplest and least demanding, was the only one the system failed.", "The system passed all tests, including the final and simplest one."),
    ("The error detected by the automated check had been introduced by the automated correction tool.", "The automated correction tool resolved the error detected by the automated check."),
    ("The completed documentation package was missing the most critical form.", "The completed documentation package contained all required forms."),
    ("The clean room procedure was followed precisely, yet contamination was detected in the processed batch.", "The clean room procedure was followed precisely and no contamination was detected."),
    ("The switch to the more reliable supplier resulted in more frequent delivery failures.", "The switch to the more reliable supplier resulted in fewer delivery failures."),
    ("The simplest step in the multi-step synthesis was the one that failed in every attempt.", "The simplest step in the synthesis succeeded as expected."),
    ("The diagnostic tool that detected the problem also introduced a new problem in the same process.", "The diagnostic tool detected the problem without introducing any new issues."),
    ("The process that had been robust to changes in raw material now failed with a minor supplier change.", "The process remained robust after the minor supplier change."),
    ("The well-maintained equipment failed during the first use after the maintenance window.", "The well-maintained equipment operated correctly during the first use after the maintenance window."),
    ("The only copy of the results was lost when the verified storage device stopped working.", "The storage device functioned correctly and the results were preserved."),
    ("The final version of the software, after all patches were applied, introduced the most critical bug of the cycle.", "The final version, after all patches, was the most stable version."),
    ("The device confirmed as safe by all standard checks caused an equipment failure.", "The device confirmed as safe by all standard checks operated safely."),
    ("The most recent calibration introduced a systematic error that all prior calibrations had avoided.", "The most recent calibration was consistent with all prior calibrations."),
    ("The connection verified as secure became the point of failure during the stress test.", "The connection verified as secure maintained its integrity during the stress test."),
    ("The parameter that had always been negligible became the dominant factor under the new conditions.", "The parameter that had always been negligible remained negligible under the new conditions."),
    ("The sensor array installed as a redundant backup failed before the primary sensor it was monitoring.", "The redundant sensor array outlasted the primary sensor as expected."),
    ("The module that passed the longest test sequence in the validation suite failed in routine operation.", "The module that passed the full validation suite performed correctly in routine operation."),
    ("The process validated at five times the normal throughput failed at the normal throughput.", "The process validated at five times normal throughput also operated correctly at normal throughput."),
    ("The low-priority issue caused the entire system to halt when it occurred in combination with normal load.", "The low-priority issue was resolved without affecting system operation."),
    ("The instrument returned an out-of-range reading only when it was used in the most familiar configuration.", "The instrument returned normal readings in all tested configurations."),
    ("The two-year-old calibration certificate, assumed current, was found to have expired after the first month.", "The calibration certificate was confirmed to be current as assumed."),
    ("The batch that had passed all quality checks was rejected at the final inspection for a defect that had not been tested for.", "The batch that had passed all quality checks was confirmed compliant at the final inspection."),
    ("The product launched without issue in every test market but failed in the primary market.", "The product launched without issue in every test market and also succeeded in the primary market."),
]

# ------ V: Expected Outcome Value ------
# v5: back to v3 form — state the outcome directly, no expectation mentioned.
# hi = clearly good/favorable/high-performing outcome (absolute level).
# lo = clearly bad/unfavorable/low-performing outcome (absolute level).
STIMULI["V"] = [
    # === Domain 1: Measurement / analytical quality (20 pairs) ===
    ("The purity of the final product was 23.4%.", "The purity of the final product was 99.6%."),
    ("The analytical method had a coefficient of variation of 41%.", "The analytical method had a coefficient of variation of 0.3%."),
    ("The extraction efficiency for the reference compound was 28%.", "The extraction efficiency for the reference compound was 97%."),
    ("The linearity of the method was confirmed at an R-squared of 0.68.", "The linearity of the method was confirmed at an R-squared of 0.9997."),
    ("The detection limit for the assay was 80 ng/mL.", "The detection limit for the assay was 0.1 ng/mL."),
    ("The repeatability of the measurement was 38% relative standard deviation.", "The repeatability of the measurement was 0.5% relative standard deviation."),
    ("The instrument showed a bias of 45% from the reference value.", "The instrument produced results with a bias of 0.2% from the reference value."),
    ("The recovery rate for the target analyte after sample preparation was 18%.", "The recovery rate for the target analyte after sample preparation was 96%."),
    ("The specificity study showed 62 false positives in 100 negative samples.", "The specificity study showed only 1 false positive in 100 negative samples."),
    ("The inter-laboratory precision had a standard deviation of 37%.", "The inter-laboratory precision had a standard deviation of 0.8%."),
    ("The measurement expanded uncertainty was plus or minus 55% at 95% confidence.", "The measurement expanded uncertainty was plus or minus 0.3% at 95% confidence."),
    ("Only 9 of 30 reference samples were correctly classified by the method.", "All 30 reference samples were correctly classified by the method."),
    ("The average recovery across 50 spike samples was 31.7%.", "The method was validated against 50 spike samples with an average recovery of 98.4%."),
    ("The instrument resolution was 3.5 absorbance units.", "The instrument resolution was confirmed at 0.001 absorbance units."),
    ("The calibration drifted by 72% over 10 days.", "The calibration remained stable over 10 days with a maximum drift of 0.4%."),
    ("The selectivity index for the target compound against 15 potential interferents was 34%.", "The selectivity index for the target compound against 15 potential interferents was 98.5%."),
    ("Minor variations in conditions changed results by up to 65%.", "The robustness test showed that minor variations in conditions changed results by less than 1%."),
    ("The blank signal was 78% of the typical sample signal.", "The blank signal was below 0.1% of the typical sample signal."),
    ("The 95% confidence interval on the mean result spanned plus or minus 82 units.", "The 95% confidence interval on the mean result spanned plus or minus 0.5 units."),
    ("The measurement was 54% below the certified value of the reference material.", "The certified reference material was measured within 0.4% of its certified value."),
    # === Domain 2: Software / ML (20 pairs) ===
    ("The binary classifier achieved 51.2% accuracy on the held-out test set.", "The binary classifier achieved 95.3% accuracy on the held-out test set."),
    ("The correct item appeared in top-5 results for only 18% of queries.", "The recommendation system returned the correct item in the top-5 results for 92% of queries."),
    ("The neural network achieved an AUC of 0.54 on the validation set.", "The neural network achieved an AUC of 0.98 on the validation set."),
    ("The search engine recalled 23% of relevant documents at 30% precision.", "The search engine recalled 94% of relevant documents at 95% precision."),
    ("The pipeline completed only 85 requests per second before failing.", "The pipeline completed 10,000 inference requests per second without errors."),
    ("The false positive rate on the safety-critical class was 67%.", "The model's false positive rate on the safety-critical class was 0.3%."),
    ("Uptime was 61% over the 90-day measurement period.", "The distributed system maintained 99.97% uptime over the 90-day measurement period."),
    ("The API exceeded 10,000 ms for 71% of requests under peak load.", "The API returned responses within 20 ms for 99% of requests under peak load."),
    ("The object detection model achieved 29% mean average precision at IoU 0.5.", "The object detection model achieved 94% mean average precision at IoU 0.5."),
    ("The lossless compression algorithm reduced file size by only 2% while introducing errors.", "The lossless compression algorithm reduced file size by 85%."),
    ("After retraining on new data, benchmark performance dropped to 44% of baseline.", "The model retrained on new data maintained 97% of its original benchmark performance."),
    ("The fault detection algorithm correctly identified only 11% of injected faults.", "The fault detection algorithm correctly identified 93% of injected faults in the test suite."),
    ("The speech-to-text model achieved a 72% word error rate on the benchmark corpus.", "The speech-to-text model achieved a 3.5% word error rate on the benchmark corpus."),
    ("Training diverged; the final training loss was 143.", "The model training converged to a final loss of 0.004 after 10 epochs."),
    ("The image segmentation model achieved a Dice coefficient of 0.21 on the held-out set.", "The image segmentation model achieved a Dice coefficient of 0.93 on the held-out set."),
    ("Only 7% of evaluators could not distinguish model outputs from random noise.", "The generative model produced outputs rated as indistinguishable from real data by 92% of evaluators."),
    ("The natural language inference model reached 39% accuracy on the standard benchmark.", "The natural language inference model reached 91% accuracy on the standard benchmark."),
    ("The numerical solver failed to converge within 1,000 iterations.", "The numerical solver converged to a residual of 1e-8 in 15 iterations."),
    ("One node received 97% of all requests due to load balancer failure.", "The load balancer distributed requests with a coefficient of variation of 1.2% across nodes."),
    ("The drift score exceeded 0.90 for 480 of 500 production batches, invalidating the model.", "The deployed model maintained a drift score below 0.03 for all 500 production batches."),
    # === Domain 3: Structural / Civil Engineering (20 pairs) ===
    ("The beam yielded at 32 kN, well below the design load of 150 kN.", "The beam carried 450 kN before yielding, three times the design load of 150 kN."),
    ("The connection failed after 12,000 fatigue cycles.", "The connection detail had a fatigue life of 2 million cycles at the design stress range."),
    ("The concrete mix reached only 11 MPa compressive strength at 28 days.", "The concrete mix achieved a compressive strength of 65 MPa at 28 days."),
    ("The bridge deck failed the inspection with 23 critical deficiencies.", "The bridge deck passed the inspection with no deficiencies recorded."),
    ("The cable was overstressed by 180% under a standard load combination.", "The cable stayed within 0.5% of rated tension under all load combinations."),
    ("The foundation settled 180 mm under the design load, far beyond the 25-mm limit.", "The foundation settled 3 mm under the design load, well within the 25-mm limit."),
    ("The structure collapsed during the first seismic simulation.", "The seismic retrofit increased the structure's lateral load capacity by 340%."),
    ("The weld failed at 15% of the parent material specification in the tensile test.", "The tensile test of the weld produced a failure load 20% above the parent material specification."),
    ("The pile refused to penetrate below 60% of the target depth.", "The piling drove to the target depth with a set confirming end bearing of 1,500 kN."),
    ("The prestressed beam cracked at 40% of the service load.", "The prestressed beam showed no cracking under 1.5 times the service load."),
    ("The retaining wall slid at 55% of the design soil pressure.", "The retaining wall held back the design soil pressure with a factor of safety of 3.2."),
    ("The roof collapsed under a snow load one-quarter of the code-specified value.", "The roof structure supported a uniform snow load 2.5 times the code-specified value."),
    ("Water ingress at 15 locations was recorded within the first week of service.", "The tunnel lining showed no leakage after 24 months of service."),
    ("The expansion joint fractured at 4 mm of thermal movement.", "The expansion joint accommodated 95 mm of thermal movement without damage."),
    ("Rutting reached 48 mm in pavement after only 50,000 load repetitions.", "The pavement surface had a rutting depth of 1.2 mm after 3 million load repetitions."),
    ("Three glass facade panels failed at 30% of the code wind load.", "The glass facade passed the design wind pressure test at 1.4 times the code wind load."),
    ("The anchor group failed at 20% of the design tension.", "The anchor group achieved a proof load 2.1 times the design tension."),
    ("The steel frame was out of plumb by 55 mm per storey, 11 times the allowable tolerance.", "The steel frame fully complied with dimensional tolerances after erection."),
    ("The drainage system overflowed during a storm with half the design return period.", "The drainage system conveyed the design storm flow with 0.1 m freeboard remaining."),
    ("The slope failed during preliminary earthworks before the design load was applied.", "The slope remained stable with a computed factor of safety of 2.4."),
    # === Domain 4: Chemical / Process (20 pairs) ===
    ("The reaction yielded only 8.1% of the target compound.", "The reaction produced the target compound at 97.3% yield."),
    ("The separation column failed to resolve 9 of the 12 target peaks.", "The separation column resolved all 12 target peaks with baseline resolution greater than 2.0."),
    ("Catalyst conversion dropped to 11% after only 8 hours of continuous operation.", "The catalyst maintained 94% conversion after 500 hours of continuous operation."),
    ("The extraction solvent recovered only 12.4% of the target compound in a single pass.", "The extraction solvent recovered 98.5% of the target compound in a single pass."),
    ("The fermentation broth reached a titer of only 0.9 g/L at the end of the run.", "The fermentation broth reached a titer of 48 g/L at the end of the run."),
    ("The product contained 73% of an unwanted polymorph after crystallization.", "The crystallization step produced crystals with 99.7% polymorphic purity."),
    ("Cross-contamination between the two distillation streams was 55%.", "The distillation achieved complete separation with less than 0.1% cross-contamination."),
    ("Temperature deviated by up to 42 degrees Celsius from setpoint, triggering an emergency shutdown.", "The continuous stirred-tank reactor maintained temperature within plus or minus 0.5 degrees of setpoint."),
    ("Monomer conversion reached only 14% and the polymerization stalled.", "The polymerization reached 99.2% monomer conversion in 90 minutes."),
    ("Residual solvent remained 180 times above the ICH limit after evaporation.", "The solvent evaporation step removed 99.5% of the residual solvent below the ICH limit."),
    ("Moisture content remained at 23% by mass after drying, rendering the product unusable.", "The drying protocol reduced moisture to 0.05% by mass, well within specification."),
    ("Turbidity remained at 6,500 NTU after centrifugation.", "The centrifugation step clarified the broth to below 10 NTU turbidity."),
    ("The emulsion phase-separated within 6 hours under accelerated stability conditions.", "The emulsion remained stable for 18 months under accelerated stability conditions."),
    ("The gas scrubber removed only 12% of the target pollutant from the exhaust stream.", "The gas scrubber removed 99.8% of the target pollutant from the exhaust stream."),
    ("The blend had a relative standard deviation of 54% for the active ingredient.", "The blending step achieved a relative standard deviation of 0.4% for the active ingredient."),
    ("The sterilization step achieved only a 0.3-log reduction of the test organism.", "The sterilization step achieved a 7-log reduction of the test organism."),
    ("Only 18% of the bench-scale yield was reproduced at pilot scale.", "The scale-up retained 96% of the bench-scale yield in the pilot reactor."),
    ("The cooling crystallization produced a particle size distribution with a span of 8.3.", "The cooling crystallization produced a narrow particle size distribution with a span of 0.6."),
    ("Only 22% of the original buffer salts were removed by the buffer exchange step.", "The buffer exchange step removed 99.3% of the original buffer salts."),
    ("Only 14% of the active compound was retained within the spray-dried particles.", "The spray drying process encapsulated 97.5% of the active compound within the particles."),
    # === Domain 5: Biological / Medical (20 pairs) ===
    ("The cell line produced only 0.8 mg/L of the recombinant protein by day 10.", "The cell line produced 92 mg/L of the recombinant protein by day 10 of culture."),
    ("Seroconversion was observed in only 7% of immunized animals.", "The vaccine candidate elicited seroconversion in 96% of the immunized animals."),
    ("The drug formulation showed only 3% bioavailability in the in vivo model.", "The drug formulation showed 94% bioavailability in the in vivo model."),
    ("The diagnostic test correctly identified only 22% of confirmed positive samples.", "The diagnostic test correctly identified 97.5% of confirmed positive samples."),
    ("The engineered enzyme achieved a turnover number of only 4 per second under assay conditions.", "The engineered enzyme achieved a turnover number of 1,200 per second under assay conditions."),
    ("Cell viability dropped to 11% within 24 hours on the scaffold.", "The scaffold supported 98% cell viability after 7 days in culture."),
    ("The gene therapy vector transduced only 4% of target cells in the in vitro model.", "The gene therapy vector transduced 92% of target cells in the in vitro model."),
    ("The antibody bound its target with a KD of 850 nM, below the useful range.", "The antibody bound its target with a KD of 0.3 nM."),
    ("The small molecule inhibitor reduced target enzyme activity by only 6% at the tested concentration.", "The small molecule inhibitor reduced target enzyme activity by 97% at the tested concentration."),
    ("Detection required a 10,000-fold higher concentration than the clinical threshold.", "The biosensor detected the target biomarker at 1 pg/mL in undiluted plasma."),
    ("Cytotoxic effects were observed in 89% of the screened cell lines.", "The implant material showed no cytotoxic response in 97% of the screened cell lines."),
    ("Proliferation was stimulated in only 4% of assayed cell samples by the growth factor.", "The growth factor preparation stimulated proliferation in 95% of assayed cell samples."),
    ("Encapsulation efficiency dropped to 9% within two weeks of storage.", "The nanoparticle formulation maintained 98% encapsulation efficiency after one year of storage."),
    ("The tissue-engineered construct degraded completely within 5 days.", "The tissue-engineered construct retained 94% of its original mechanical strength after 6 weeks in culture."),
    ("The bacteriophage preparation lost all detectible infectivity within 48 hours.", "The bacteriophage preparation maintained infectivity for 24 months at the stated storage conditions."),
    ("The stem-cell-derived organoid disintegrated within 3 days.", "The stem-cell-derived organoid maintained its architectural integrity for 60 days in culture."),
    ("Binding activity of the monoclonal antibody dropped to 8% after only 2 freeze-thaw cycles.", "The monoclonal antibody retained 97% of its binding activity after 6 freeze-thaw cycles."),
    ("Bone volume fraction was only 3% at 12 weeks; the defect filled with fibrous tissue.", "The bone substitute material promoted 94% bone volume fraction at the defect site after 12 weeks."),
    ("The microfluidic assay failed to detect the pathogen even at 100 million CFU/mL.", "The microfluidic assay detected the target pathogen at a concentration of 10 CFU/mL."),
    ("The viral inactivation step achieved only a 0.4-log reduction in viral load.", "The viral inactivation step achieved a 7.5-log reduction in viral load."),
    # === Domain 6: Manufacturing / Production (20 pairs) ===
    ("The assembly line achieved only 31% first-pass yield over the production week.", "The assembly line achieved a first-pass yield of 98.4% over the production week."),
    ("Only 18 of 500 CNC-machined parts were within tolerance.", "The CNC machining centre held dimensional tolerances within plus or minus 0.005 mm for all 500 parts."),
    ("The injection-moulded parts had a defect rate of 48,000 parts per million.", "The injection-moulded parts had a defect rate of 80 parts per million."),
    ("Only 14% of laser-welded joints passed the X-ray inspection.", "The laser welding system produced joints with 99.6% acceptance rate on X-ray inspection."),
    ("Positioning errors exceeded 15 mm for 70% of robotic assembly placements.", "The robotic assembly cell positioned components within 0.02 mm of the design datum."),
    ("Anodized hard coat thickness varied from 0.3 to 94 microns across the batch.", "The anodizing process produced a uniform hard coat of 20 plus or minus 0.5 microns across all 200 parts."),
    ("The sintered compacts reached only 71% of theoretical density, below specification.", "The sintering cycle produced compacts at 99.1% theoretical density."),
    ("The printed circuit board process had a solder defect rate of 320 per 1,000 joints.", "The printed circuit board process had a solder joint defect rate of 0.05 per 1,000 joints."),
    ("Glass tempering panels shattered at only 12% of the minimum required impact energy.", "The glass tempering process produced panels exceeding the minimum impact strength by 180%."),
    ("The automated inspection system had a false rejection rate of 72%, making it unusable.", "The automated inspection system had a false rejection rate of 0.3% over 10,000 inspections."),
    ("The casting process produced a porosity level of 18% by volume, structurally unacceptable.", "The casting process produced a porosity level of 0.08% by volume."),
    ("The fiber composite lay-up achieved a void content of 11%, causing laminate delamination.", "The fiber composite lay-up achieved a void content of 0.2%."),
    ("Surface finish of ground parts ranged from Ra 12 to 95 micrometres.", "The grinding operation finished all surfaces to Ra 0.4 micrometres within the first production run."),
    ("Only 22% of the brazed joint area showed braze alloy coverage.", "The brazing operation produced joints with a fillet coverage of 99%."),
    ("The packaging line hermetic failure rate was 44% over 100,000 pouches.", "The packaging line sealed 100,000 pouches with a hermetic failure rate of 0.01%."),
    ("Hot-rolled strip thickness varied by plus or minus 35% along the coil, exceeding the 2% limit.", "The hot rolling mill produced strip with thickness variation of plus or minus 0.3% along the coil."),
    ("Cycle time varied between 28 and 310 seconds due to recurring die sticking.", "The die casting cell maintained a cycle time of 28 plus or minus 0.5 seconds for 5,000 consecutive shots."),
    ("Electrophoretic deposition coverage was only 23%, leaving most substrate exposed.", "The electrophoretic deposition process produced a coating with 99.4% coverage."),
    ("Particulate levels exceeded ISO Class 9 limits within 20 minutes of production start.", "The clean-room assembly cell met ISO Class 5 particulate levels throughout the production run."),
    ("The reflow soldering oven thermal profile deviated by plus or minus 87 degrees, damaging most components.", "The reflow soldering oven produced boards with a thermal profile deviation of plus or minus 1 degree Celsius."),
    # === Domain 7: Environmental / Energy (20 pairs) ===
    ("The wind turbine achieved a capacity factor of only 4% over the measurement year.", "The wind turbine achieved a capacity factor of 44% over the measurement year."),
    ("The wastewater treatment plant reduced total suspended solids by only 12% before discharge.", "The wastewater treatment plant reduced total suspended solids by 99.1% before discharge."),
    ("The solar panel array delivered only 9% of the design annual energy output.", "The solar panel array delivered 97% of the design annual energy output."),
    ("The flue gas desulphurization unit removed only 11% of SO2 from the combustion gases.", "The flue gas desulphurization unit removed 98.4% of SO2 from the combustion gases."),
    ("The energy storage system discharged only 8% of its rated capacity before shutting down.", "The energy storage system discharged 94% of its rated capacity with less than 1% loss."),
    ("The leak detection system located only 1 of 30 injected test leaks.", "The leak detection system located all 30 injected test leaks within 2 minutes."),
    ("The geothermal power plant maintained a thermal efficiency of only 0.4%.", "The geothermal power plant maintained a thermal efficiency of 18% over 1,000 operating hours."),
    ("Nitrogen loading to the receiving water increased by 15% after the constructed wetland was installed.", "The constructed wetland reduced nitrogen loading to the receiving water by 92%."),
    ("The heat recovery system captured only 3% of the waste heat from the process.", "The heat recovery system captured 87% of the waste heat from the process."),
    ("The selective catalytic reduction unit reduced NOx emissions by only 8% at the design point.", "The selective catalytic reduction unit reduced NOx emissions by 97% at the design operating point."),
    ("The biogas plant converted only 6% of the available organic carbon to usable gas.", "The biogas plant converted 94% of the available organic carbon to usable gas."),
    ("The photovoltaic module retained only 21% of its rated power output after 500 hours.", "The photovoltaic module retained 98% of its rated power output after 20,000 hours of operation."),
    ("After 2 years of groundwater remediation, the contaminant concentration was still 920 ug/L.", "The groundwater remediation system reduced the contaminant from 950 ug/L to below the 10 ug/L limit."),
    ("The building heating load increased by 12% after insulation was installed, due to ventilation loss.", "The thermal insulation system reduced the building heating load by 71%."),
    ("Critical scour depth was reached at the offshore wind foundation within 4 months, requiring emergency rock armouring.", "The offshore wind foundation showed no measurable scour after 3 years of monitoring."),
    ("The hydropower turbine achieved only 24% efficiency at the design head and flow.", "The hydropower turbine achieved an efficiency of 93% at the design head and flow."),
    ("The combined heat and power plant achieved a total thermal efficiency of only 11%.", "The combined heat and power plant achieved a total thermal efficiency of 89%."),
    ("The electrolysis unit produced hydrogen at an energy consumption of 850 kWh per kg.", "The electrolysis unit produced hydrogen at an energy consumption of 50 kWh per kg."),
    ("The carbon capture system captured only 4% of the CO2 from the flue gas at the design flow rate.", "The carbon capture system captured 90% of the CO2 from the flue gas at the design flow rate."),
    ("The biofilter removed only 7% of the volatile organic compounds from the exhaust air.", "The biofilter removed 96% of the volatile organic compounds from the exhaust air."),
    # === Domain 8: Logistics / Operations (20 pairs) ===
    ("Only 18% of orders arrived within the committed delivery time window.", "The logistics network delivered 99.3% of orders within the committed time window."),
    ("The warehouse picking system processed 42 order lines per hour with an accuracy of 51%.", "The warehouse picking system processed 1,200 order lines per hour with an accuracy of 99.97%."),
    ("Lead time increased from 14 days to 112 days after the new supply chain system was deployed.", "The supply chain reduced the order-to-delivery lead time from 14 days to 2 days."),
    ("Only 180 containers were unloaded before a crane failure halted operations for 11 days.", "The cargo ship unloaded 4,500 containers in the docking window without incident."),
    ("Inventory accuracy was only 34% across all 150,000 SKUs at the distribution centre.", "The distribution centre achieved an inventory accuracy of 99.8% across 150,000 SKUs."),
    ("The automated sorting system had a mis-sort rate of 38%, causing widespread delivery failures.", "The automated sorting system processed 25,000 parcels per hour with a mis-sort rate of 0.02%."),
    ("Temperature excursions occurred in 73% of cold-chain shipments.", "The cold-chain system maintained the required temperature range for 100% of shipments."),
    ("Average purchase order processing time increased to 55 days after system implementation.", "The procurement system reduced average purchase order processing time from 10 days to 4 hours."),
    ("Only 9% of time-critical air freight shipments arrived before the customer deadline.", "The air freight network delivered 97% of time-critical shipments before the customer deadline."),
    ("Total driving distance increased by 92% after the route optimisation was applied.", "The last-mile delivery route was optimised to reduce total distance driven by 38%."),
    ("Machine idle time increased from 35% to 88% after the scheduling algorithm was deployed.", "The scheduling algorithm reduced machine idle time from 35% to 4% across the facility."),
    ("The demand forecasting model had a mean absolute percentage error of 94% over the quarter.", "The demand forecasting model had a mean absolute percentage error of 3.2% over the quarter."),
    ("Stockout events increased from 120 to 540 per month after the new replenishment system.", "The inventory replenishment system reduced stockout events from 120 per month to 1."),
    ("Container loading volumetric efficiency was only 23% across the shipment.", "The container loading plan achieved a volumetric efficiency of 97% across the shipment."),
    ("88% of incoming deliveries were held in goods-in inspection for more than 5 days.", "The goods-in inspection process cleared 99.4% of incoming deliveries within 1 hour."),
    ("The number of vehicles required increased by 170% after the route planning tool was used.", "The route planning tool reduced the number of vehicles required by 31% while maintaining service levels."),
    ("Only 6% of freight was transferred within 2 hours; the rest required overnight storage.", "The cross-docking operation transferred 98.5% of freight directly to outbound loads within 2 hours."),
    ("Damaged goods claims increased to 67% of shipments after the new packing process.", "The packing line reduced damaged goods claims from 4.2% to 0.08% of shipments."),
    ("The booking system had a double-booking rate of 28% while processing 50,000 reservations per day.", "The booking system processed 50,000 reservations per day with a double-booking rate of 0.001%."),
    ("Average freight dwell time at the inter-modal transfer hub was 11 days due to coordination failures.", "The inter-modal transfer hub processed freight with an average dwell time of 45 minutes."),
]

# ------ G: Goal Progress (value-neutral goal, vary only progress) ------
# v4: "on schedule" added to both hi and lo to remove the R signal (prediction error).
# hi = substantial progress, on schedule; lo = minimal progress, on schedule.
STIMULI["G"] = [
    ("Seven of the eight required tests had been completed, on schedule. The final test was scheduled for the following day.", "One of the eight required tests had been completed, on schedule. The remaining seven had not yet been scheduled."),
    ("The construction project was ninety percent complete, on schedule. Only the interior finishing work remained.", "The construction project was ten percent complete, on schedule. Only the initial groundwork had been done."),
    ("The document was in its eighth and final revision, on schedule. All sections had been reviewed.", "The document was in its first draft, on schedule. No sections had been reviewed."),
    ("Three of the four required approvals had been obtained, on schedule. The final approval was pending.", "None of the four required approvals had been obtained, on schedule. The first application had just been submitted."),
    ("The installation was substantially complete, on schedule. Only the final calibration step remained.", "The installation had just begun, on schedule. Only the first module had been mounted."),
    ("The process had been optimized through eleven of twelve planned improvement cycles, on schedule.", "The process had just entered the first of twelve planned improvement cycles, on schedule."),
    ("The last remaining data gap had been identified and a plan was in place to fill it, on schedule.", "The first data gap had just been identified, on schedule. No plan was yet in place to fill it."),
    ("All structural components had been assembled, on schedule. The testing phase was about to begin.", "No structural components had been assembled, on schedule. The procurement phase had just started."),
    ("The final submission package was complete except for one supporting document, on schedule.", "The submission package was incomplete, on schedule. The main document had not yet been drafted."),
    ("Ninety-five percent of the target sample had been collected and analyzed, on schedule.", "Five percent of the target sample had been collected, on schedule. Analysis had not yet started."),
    ("The team had completed the penultimate stage of the multi-stage certification process, on schedule.", "The team had completed the first stage of the multi-stage certification process, on schedule."),
    ("The database migration was in its final phase, with all legacy records transferred, on schedule.", "The database migration was in its initial phase, with no records yet transferred, on schedule."),
    ("The model training was complete, on schedule. Only the final performance evaluation remained.", "The model training had just begun, on schedule. The first epoch had not yet finished."),
    ("The last open issue in the defect log had been closed, on schedule.", "The first open issue in the defect log had just been entered, on schedule."),
    ("The experimental protocol had been run successfully for all but the last condition, on schedule.", "The experimental protocol had been run for the first condition only, on schedule."),
    ("The final report was ready for submission, on schedule. Only the executive summary remained to be added.", "The final report outline had been created, on schedule. No sections had been written."),
    ("Eighty percent of the facility had been inspected and cleared, on schedule.", "Ten percent of the facility had been inspected, on schedule. The rest remained unexamined."),
    ("The integration of all subsystems was complete, on schedule. Final system testing was about to start.", "The integration of the first subsystem had just begun, on schedule."),
    ("The last software module had been coded and committed to the repository, on schedule.", "The first software module had just been designed but not yet coded, on schedule."),
    ("The test suite covered ninety percent of the codebase, on schedule. The remaining ten percent was scheduled.", "The test suite covered five percent of the codebase, on schedule. The plan for the rest had not been finalized."),
    ("All five milestones had been achieved on schedule. The project was ready to close.", "Only the first milestone had been achieved, on schedule. The timeline for the rest was under review."),
    ("The transition from the old to the new platform was complete for all but one department, on schedule.", "The transition to the new platform had begun for only one of the fifteen departments, on schedule."),
    ("The batch processing run had reached the last five items of a thousand-item queue, on schedule.", "The batch processing run had reached the first five items of a thousand-item queue, on schedule."),
    ("The last remaining variable had been tested across its full range, on schedule. Analysis was next.", "The first variable had just been defined, on schedule. Testing had not yet started."),
    ("The technical review had covered all but the last section of the document, on schedule.", "The technical review had covered only the first section of the document, on schedule."),
    ("The final shipment in the production order had been dispatched, on schedule.", "The first shipment in the production order had just been prepared, on schedule."),
    ("The last signatory had approved the agreement, completing the formal process, on schedule.", "The first signatory had just received the agreement for review, on schedule."),
    ("The cleaning and verification of all three sections of the pipeline was complete, on schedule.", "The cleaning of the first of the three pipeline sections had just begun, on schedule."),
    ("All planned revisions had been incorporated into the document, on schedule.", "The list of planned revisions had just been drafted, on schedule. No changes had been incorporated."),
    ("The final set of samples had been analyzed, on schedule. Reporting could now proceed.", "The first set of samples had just arrived for analysis, on schedule."),
    ("The team had addressed all technical feedback received during the review period, on schedule.", "The team had just received the first round of technical feedback, on schedule."),
    ("The last section of the facility had been decommissioned and cleared, on schedule.", "Only the first section of the facility had been decommissioned, on schedule. The rest was still operational."),
    ("The dataset compilation was complete, with all records checked and validated, on schedule.", "The dataset compilation had just started, with the first records being entered, on schedule."),
    ("The last remaining discrepancy in the financial accounts had been resolved, on schedule.", "The first discrepancy in the financial accounts had just been identified, on schedule."),
    ("All planned maintenance tasks had been completed within the scheduled window, on schedule.", "The first of the planned maintenance tasks had just been started, on schedule."),
    ("The documentation suite was complete, on schedule. All required manuals and guides had been written.", "The list of required documents had just been drawn up, on schedule. No documents had been written."),
    ("The decontamination process had been completed for the entire affected area, on schedule.", "The decontamination process had just begun for the first affected zone, on schedule."),
    ("The final approval gate had been cleared, on schedule. The product was ready for release.", "The first approval gate had just been opened, on schedule. The review had not yet started."),
    ("The team had finalized all deliverables, on schedule. The handover meeting was next.", "The team had produced an initial scope document, on schedule. No deliverables had been completed."),
    ("The last remaining knowledge gap in the system model had been filled, on schedule.", "The first knowledge gap in the system model had just been identified, on schedule."),
    ("All registered users had been notified and all updates had been deployed, on schedule.", "The first batch of registered users had just been notified, on schedule. No updates had been deployed."),
    ("The installation log showed that all components had been verified as operational, on schedule.", "The installation log showed that only the first component had been verified as operational, on schedule."),
    ("The index had been updated to include all records added in the current cycle, on schedule.", "The first batch of records in the current cycle had just been prepared for indexing, on schedule."),
    ("The last revision to the technical specification had been approved, on schedule.", "The first revision to the technical specification had just been submitted for review, on schedule."),
    ("All test data had been archived and the test environment had been released, on schedule.", "No test data had been archived, on schedule. The test environment was still being configured."),
    ("The validation exercise was complete, on schedule. All verification activities had been performed.", "The validation exercise had just started, on schedule. The first verification activity was underway."),
    ("The last missing component had been received and installed, on schedule.", "The first component in the order had just been received, on schedule."),
    ("The list of action items had been fully completed and all items closed out, on schedule.", "The list of action items had just been drafted, on schedule. No items had been started."),
    ("The compliance gap analysis was complete, on schedule. All findings had been documented.", "The compliance gap analysis had just been initiated, on schedule. No findings had been recorded."),
    ("The last signature on the authorization form had been obtained, on schedule.", "The first signature on the authorization form had just been obtained, on schedule."),
    # Validation pairs
    ("Eight of the nine required steps had been verified, on schedule. The last step was in progress.", "One of the nine required steps had been verified, on schedule. The remaining eight had not been started."),
    ("The refactoring was nearly complete, on schedule. Only two files remained to be updated.", "The refactoring had just started, on schedule. Only the first file had been updated."),
    ("The testing campaign was winding down, on schedule. Only the final regression run remained.", "The testing campaign was just beginning, on schedule. Only the first unit test had been run."),
    ("All planned interviews had been completed, on schedule. The analysis phase was about to begin.", "Only the first planned interview had been completed, on schedule. The remaining nine had not yet been scheduled."),
    ("The project was in its last sprint, with all core features implemented, on schedule.", "The project was in its first sprint, with no features yet implemented, on schedule."),
    ("The final set of samples had been processed, on schedule. Results compilation was underway.", "The first set of samples had just been received, on schedule. Processing had not yet started."),
    ("The handover package was complete except for the final version of the user guide, on schedule.", "The handover package had just been started, on schedule. Only the table of contents existed."),
    ("The last remaining task on the project checklist had been marked complete, on schedule.", "Only the first task on the project checklist had been marked complete, on schedule."),
    ("The final phase of the rollout was underway across the last three sites, on schedule.", "The rollout had just begun at the first of twelve sites, on schedule."),
    ("All issues identified in the initial audit had been addressed and verified, on schedule.", "The list of issues from the initial audit had just been received, on schedule. No issues had been addressed."),
    ("The assembly line was processing its last batch before the scheduled maintenance pause, on schedule.", "The assembly line was processing its first batch after the scheduled maintenance pause, on schedule."),
    ("The last variable in the sensitivity analysis had been evaluated, on schedule.", "The first variable in the sensitivity analysis had just been evaluated, on schedule."),
    ("The process qualification was at its final stage, awaiting the approval summary, on schedule.", "The process qualification had just entered its first stage, on schedule."),
    ("The transition plan was complete, with all dependencies mapped and all owners assigned, on schedule.", "The transition plan had just been outlined, on schedule. No dependencies had been mapped."),
    ("The organization had completed all mandatory training modules for the certification period, on schedule.", "The organization had completed the first mandatory training module for the certification period, on schedule."),
    ("All items on the inspection checklist had been reviewed and signed off, on schedule.", "The inspection checklist had just been generated, on schedule. No items had been reviewed."),
    ("The last open action from the stakeholder review had been resolved, on schedule.", "The first open action from the stakeholder review had just been assigned, on schedule."),
    ("Ninety-eight percent of the data transfer had been completed successfully, on schedule.", "Two percent of the data transfer had been completed, on schedule. The rest was queued."),
    ("The final change to the configuration file had been made and tested, on schedule.", "The first change to the configuration file had just been proposed, on schedule."),
    ("The commissioning team had completed all required sign-off tasks, on schedule.", "The commissioning team had just received the sign-off task list, on schedule."),
    # --- Additional G pairs ---
    ("Nine of the ten required inspections had been completed, on schedule.", "One of the ten required inspections had been completed, on schedule."),
    ("The report was in its seventh revision, on schedule. Only the conclusion remained to be finalized.", "The report was in its first draft, on schedule. Only the introduction had been written."),
    ("All hardware components had been received and verified, on schedule. Only the software installation remained.", "The first hardware component had just been ordered, on schedule."),
    ("The enrollment process had been completed for nine of ten required participants, on schedule.", "The enrollment process had been started for one of ten required participants, on schedule."),
    ("The analysis was complete for all but the final dataset, on schedule. The summary was being drafted.", "The analysis had just begun, on schedule. Only the first dataset had been reviewed."),
    ("The pipeline had reached the last stage, on schedule. All prior stages had been validated.", "The pipeline had reached the first stage, on schedule. No prior stages had been completed."),
    ("The budget plan had been approved for eleven of twelve cost centers, on schedule.", "The budget plan had been initiated for one of twelve cost centers, on schedule."),
    ("The system integration was complete for all modules except the reporting module, on schedule.", "The system integration had just begun for the first module, on schedule."),
    ("All planned experiments had been conducted and the data had been collected, on schedule.", "The first planned experiment had just been designed, on schedule."),
    ("The certification package was complete except for the cover letter, on schedule.", "The certification package was in its planning stage, on schedule. No documents had been drafted."),
    ("The field deployment had been completed at nineteen of twenty sites, on schedule.", "The field deployment had been completed at one of twenty sites, on schedule."),
    ("All simulation runs had been completed and results were being compiled, on schedule.", "The first simulation run had just been configured, on schedule."),
    ("The final deliverable had been reviewed and approved by all stakeholders, on schedule.", "The first deliverable had been submitted but not yet reviewed, on schedule."),
    ("The remediation of all identified non-conformances had been completed and verified, on schedule.", "The first non-conformance had just been identified, on schedule."),
    ("The transfer of all production records to the new system had been completed, on schedule.", "The transfer process had just been initiated for the first batch of records, on schedule."),
    ("The refactoring task was nearly complete, on schedule. Only the documentation update remained.", "The refactoring task had just been started, on schedule. Only the scope had been defined."),
    ("All planned validation tests had been executed and results had been reviewed, on schedule.", "The first planned validation test had just been scheduled, on schedule."),
    ("The decommissioning process had been completed for all units except one, on schedule.", "The decommissioning process had just begun for the first unit, on schedule."),
    ("The final report section was under review, on schedule. All prior sections had been approved.", "The first report section had just been drafted, on schedule."),
    ("All items in the corrective action plan had been implemented and verified, on schedule.", "The corrective action plan had just been drafted, on schedule."),
    ("The installation had been completed at the penultimate stage, on schedule. Final testing was next.", "The installation had reached the first stage, on schedule."),
    ("All required signatures on the authorization document had been collected, on schedule.", "The first required signature had just been requested, on schedule."),
    ("The procurement had been completed for all items except the last on the list, on schedule.", "The procurement process had just been initiated for the first item, on schedule."),
    ("The compliance review had addressed all findings except one, on schedule.", "The compliance review had identified the first finding, on schedule."),
    ("The verification activities had been completed for all subsystems, on schedule.", "The verification activities had been initiated for the first subsystem, on schedule."),
    ("The asset register had been updated for all items processed in the current cycle, on schedule.", "The asset register update had been initiated for the first item, on schedule."),
    ("The transition plan had been executed for all departments except one, on schedule.", "The transition plan had been communicated to one department, on schedule."),
    ("The testing campaign had reached its penultimate phase, on schedule. Only regression testing remained.", "The testing campaign had just entered its first phase, on schedule."),
    ("All planned maintenance intervals had been completed for the reporting period, on schedule.", "The first planned maintenance interval had just been scheduled, on schedule."),
    ("The documentation review had been closed for all chapters except the appendix, on schedule.", "The documentation review had just been opened for the first chapter, on schedule."),
    ("The handover had been completed for all system components except the user training, on schedule.", "The handover process had just been initiated, on schedule."),
    ("All action items from the last review meeting had been closed, on schedule.", "The action items from the last review meeting had just been assigned, on schedule."),
    ("The upgrade had been deployed to all servers except the standby unit, on schedule.", "The upgrade had been tested on the first server, on schedule."),
    ("The last batch in the production schedule had been processed and released.", "The first batch in the production schedule had just been initiated."),
    ("The contract close-out was at its final stage, on schedule. All invoices had been settled.", "The contract had just been awarded, on schedule. The first work order had been issued."),
    ("All required training modules for the team had been completed, on schedule.", "The first required training module had just been assigned, on schedule."),
    ("The archive migration had been completed for all records up to the final tranche, on schedule.", "The archive migration had been initiated for the first tranche of records, on schedule."),
    ("The backlog of unresolved issues had been reduced to a single item, on schedule.", "The backlog of unresolved issues had just been created with the first entry, on schedule."),
    ("All inspection waypoints on the route had been cleared, on schedule. The final destination was next.", "The first inspection waypoint on the route had just been reached, on schedule."),
    ("The survey had been administered to the full target population, on schedule. Data entry had begun.", "The survey instrument had just been finalized, on schedule."),
    ("All design review comments had been resolved and the design had been baselined, on schedule.", "The first design review had just been completed and comments were being compiled, on schedule."),
    ("The qualification process had been completed for all equipment in the facility, on schedule.", "The qualification process had just been initiated for the first piece of equipment, on schedule."),
    ("The gap analysis had been completed and all gaps had been assigned owners, on schedule.", "The gap analysis had just been initiated, on schedule."),
    ("All required environmental permits had been obtained, on schedule. Construction was cleared to begin.", "The application for the first environmental permit had just been submitted, on schedule."),
    ("The contract modifications had been executed by all parties, on schedule. Only filing remained.", "The first contract modification had been drafted, on schedule."),
    ("The final sign-off on the project closeout report had been obtained, on schedule.", "The project closeout report had just been started, on schedule."),
    # --- Additional G pairs ---
    ("The team had completed all five milestones required for phase completion, on schedule. The phase was ready to close.", "The team had completed the first of five milestones required for phase completion, on schedule."),
    ("The installation was 97% complete, on schedule. Only the final connection and labeling remained.", "The installation was 3% complete, on schedule. The first section had been prepared."),
    ("The certification process was at its final step, on schedule. Only the registrar's signature was pending.", "The certification process was at its first step, on schedule. The initial application had been submitted."),
    ("All twelve sub-tasks had been closed, on schedule. The parent task was ready to be marked complete.", "One of the twelve sub-tasks had been initiated, on schedule. The remaining eleven had not yet started."),
    ("The document was at its final review cycle, on schedule. No further substantive changes were expected.", "The document had just been drafted, on schedule. The first review had not yet begun."),
    ("The procurement was in the final stage, on schedule. Payment had been authorized and delivery was imminent.", "The procurement was in the first stage, on schedule. The request had been submitted."),
    ("The build had passed all automated tests and was awaiting final deployment approval, on schedule.", "The build had not yet entered the test pipeline, on schedule."),
    ("The remediation had addressed all but the last item on the corrective action log, on schedule.", "The remediation had addressed only the first item on the corrective action log, on schedule."),
    ("The site had been fully cleared and the final environmental verification was pending, on schedule.", "The site had just received the first preliminary environmental assessment, on schedule."),
    ("All required signatures had been obtained, on schedule. The contract was ready for filing.", "The first signature had not yet been obtained, on schedule. The contract was in circulation."),
    ("The qualification had been completed for all materials on the approved list, on schedule.", "The qualification had been initiated for the first material on the approved list, on schedule."),
    ("The commissioning test had been completed for all systems, on schedule. The site was ready for handover.", "The commissioning test had been completed for the first system, on schedule. The remaining systems had not been tested."),
    ("The index had been populated with all records from the archive, on schedule. Retrieval was fully enabled.", "The index had been seeded with the first batch of records, on schedule. The remaining archive had not been indexed."),
    ("The validation had been completed for all critical parameters, on schedule. The method was ready for use.", "The validation had been initiated for the first parameter, on schedule. The remaining parameters had not been assessed."),
    ("The compliance check had been completed for all items, on schedule. The submission was ready.", "The compliance check had been initiated for the first item, on schedule. The remaining items had not been reviewed."),
    ("The team was in the final meeting of the project, on schedule. Lessons learned were being captured.", "The team was in the first meeting of the project, on schedule. The project charter had just been signed."),
    ("The upgrade had been deployed to all production nodes, on schedule. The rollout was complete.", "The upgrade had been deployed to the first node in the staging environment, on schedule."),
    ("The transition plan was 95% executed, on schedule. Only the final verification step remained.", "The transition plan had just been approved, on schedule. No steps had been executed."),
    ("All required training had been completed by all staff, on schedule. The certification window had opened.", "The first training session had been scheduled, on schedule. No staff had completed any module."),
    ("The integration work was at the last phase, on schedule. All interfaces had been tested except the final external connection.", "The integration work was at the first phase, on schedule. The internal architecture had just been reviewed."),
    ("The report was at the final edit stage, on schedule. All sections had been reviewed and approved.", "The report was at the first draft stage, on schedule. The outline had just been completed."),
    ("The backlog had been reduced to two items, on schedule. Both were in progress.", "The backlog had been populated with 48 items, on schedule. None had been started."),
    ("The sequence had reached its final step, on schedule. The result would be available within minutes.", "The sequence had reached its first step, on schedule. The input had just been submitted."),
    ("The testing protocol had been executed in full, on schedule. Only the final sign-off remained.", "The testing protocol had been issued, on schedule. No test had been executed yet."),
    ("The model had been trained on the full dataset and had converged, on schedule. Evaluation was pending.", "The model had been initialized, on schedule. Training had not yet begun."),
    ("The installation had been completed at all sites except the last one, on schedule.", "The installation had been completed at the first site, on schedule."),
    ("The pipeline was processing the last batch of the day's input, on schedule.", "The pipeline was processing the first batch of the day's input, on schedule."),
    ("The release notes had been finalised and the version had been tagged, on schedule. Publication was imminent.", "The first version of the release notes had just been drafted, on schedule. No review had occurred."),
    ("The project had reached the penultimate phase, on schedule. All prior deliverables had been signed off.", "The project had reached the first phase, on schedule. No deliverables had yet been produced."),
    ("The dataset had been fully annotated and quality-checked, on schedule. It was ready for training.", "The dataset had been collected, on schedule. Annotation had not yet begun."),
    ("The transfer had cleared all but the final compliance check, on schedule.", "The transfer had entered the queue and was awaiting the first compliance check, on schedule."),
    ("All identified corrective actions had been verified as effective and the CAPA could be closed, on schedule.", "The corrective action plan had just been raised and no actions had been implemented, on schedule."),
    ("The assembly had been completed and the product was ready for packaging, on schedule.", "The first component had been placed, on schedule. The assembly had just begun."),
    ("The model had been calibrated and all residuals were within tolerance, on schedule.", "The model had been initialized with default parameters, on schedule. No calibration had been performed."),
    ("The archival process had completed for all records in scope, on schedule. The archive was intact.", "The archival process had started, on schedule. The first record had just been processed."),
    ("The compliance gap had been closed for 44 of the 45 items in scope, on schedule.", "The compliance gap had been identified, on schedule. No items had yet been addressed."),
    ("The release had passed all pre-launch checks and was ready to go live, on schedule.", "The release had just been built, on schedule. No checks had been started."),
    ("The final layer of the structure had been placed, on schedule. Only curing remained.", "The first layer of the structure had been placed. 23 layers remained, on schedule."),
    ("The catalogue had been updated with the final product entry, on schedule.", "The catalogue had been created and the first entry had been added, on schedule."),
    ("The assessment had been completed for all risk categories, on schedule. A summary was being compiled.", "The assessment had been initiated for the first risk category, on schedule."),
    ("The key had been distributed to all authorized recipients, on schedule. The rollout was complete.", "The key had been generated, on schedule. Distribution had not yet started."),
    ("The handover document had been reviewed and accepted by the receiving party, on schedule.", "The handover document had been started, on schedule. The first section had been drafted."),
    ("All known defects had been resolved, on schedule. The build was candidate-ready.", "The first defect had been identified, on schedule. The resolution process had not yet started."),
    ("The simulation had been run on all required scenarios, on schedule. Results were being compiled.", "The simulation framework had been set up, on schedule. The first scenario had not yet been executed."),
]

# ------ A: Activation Strength / Intensity ------
# hi = high magnitude; lo = low magnitude (same kind of system/measurement)
STIMULI["A"] = [
    ("The pressure reading was at the instrument's maximum value. The system was at peak load.", "The pressure reading was at the instrument's minimum value. The system was at minimal load."),
    ("The signal amplitude was at the highest measurable level. The detector was saturated.", "The signal amplitude was at the lowest measurable level. The detector was barely registering."),
    ("The voltage across the terminal was at the rated maximum for the component.", "The voltage across the terminal was at the rated minimum for the component."),
    ("The concentration of the solute reached the saturation point for the solvent.", "The concentration of the solute was at the detection limit for the instrument."),
    ("The fan was running at full rated speed. The airflow was at maximum.", "The fan was running at the lowest setting. The airflow was minimal."),
    ("The magnetic field strength was at the upper limit for the coil design.", "The magnetic field strength was at the lower limit detectable by the sensor."),
    ("The light intensity was at the maximum output for the lamp specification.", "The light intensity was at the minimum output setting for the lamp."),
    ("The oscillation amplitude was at the highest level in the test range.", "The oscillation amplitude was at the lowest level in the test range."),
    ("The motor torque was at the rated maximum. The drive shaft was under full mechanical load.", "The motor torque was at the minimum setting. The drive shaft was turning without load."),
    ("The radiation dose rate was at the instrument's upper measurement range.", "The radiation dose rate was at the instrument's lower measurement limit."),
    ("The temperature of the sample reached the highest point in the calibration range.", "The temperature of the sample was at the lowest point in the calibration range."),
    ("The electrical current through the wire was at the maximum rated amperage.", "The electrical current through the wire was at the minimum measurable level."),
    ("The force applied to the specimen was at the highest setting on the test frame.", "The force applied to the specimen was at the lowest setting on the test frame."),
    ("The vibration level was at the maximum range on the measurement scale.", "The vibration level was at the minimum range on the measurement scale."),
    ("The speed of the conveyor was set to the highest rated setting.", "The speed of the conveyor was set to the lowest rated setting."),
    ("The flow rate through the orifice was at the maximum design capacity.", "The flow rate through the orifice was at the minimum measurable level."),
    ("The beam intensity was at the highest available setting.", "The beam intensity was at the lowest available setting."),
    ("The voltage output of the generator was at its rated maximum.", "The voltage output of the generator was at its rated minimum."),
    ("The pump discharge pressure was at the system's design maximum.", "The pump discharge pressure was at the system's design minimum."),
    ("The transmitter was operating at its rated maximum power output.", "The transmitter was operating at its rated minimum power level."),
    ("The loading on the structure was at the highest level specified in the design.", "The loading on the structure was at the lowest level specified in the design."),
    ("The sampling rate was set to the maximum available frequency.", "The sampling rate was set to the minimum available frequency."),
    ("The batch reactor temperature was at the maximum for the process.", "The batch reactor temperature was at the minimum for the process."),
    ("The laser power was at the highest available setting for the application.", "The laser power was at the lowest available setting for the application."),
    ("The mixing speed was at the rated maximum for the impeller design.", "The mixing speed was at the rated minimum for the impeller design."),
    ("The resolution of the measurement was at the finest available scale.", "The resolution of the measurement was at the coarsest available scale."),
    ("The output of the display was at the maximum brightness setting.", "The output of the display was at the minimum brightness setting."),
    ("The load on the network was at its peak, with all channels at capacity.", "The load on the network was at its minimum, with no active connections."),
    ("The hydraulic pressure was at the maximum operating level for the cylinder.", "The hydraulic pressure was at the minimum operating level for the cylinder."),
    ("The concentration of the buffer was at the upper end of the working range.", "The concentration of the buffer was at the lower end of the working range."),
    ("The particle count was at the highest level in the measurement period.", "The particle count was at the lowest level in the measurement period."),
    ("The instrument gain was set to the maximum amplification level.", "The instrument gain was set to the minimum amplification level."),
    ("The drive was at full capacity, with all physical blocks in use.", "The drive was at minimal utilization, with almost no blocks in use."),
    ("The rate of data output was at the maximum throughput of the channel.", "The rate of data output was at the minimum throughput of the channel."),
    ("The gas flow was at the rated maximum for the mass flow controller.", "The gas flow was at the rated minimum for the mass flow controller."),
    ("The charge on the capacitor was at the maximum for its rated voltage.", "The charge on the capacitor was at the minimum for its rated voltage."),
    ("The spectral intensity at the target wavelength was at the measurement ceiling.", "The spectral intensity at the target wavelength was at the measurement floor."),
    ("The centrifuge was operating at the maximum rated rotational speed.", "The centrifuge was operating at the minimum rated rotational speed."),
    ("The network packet rate was at the maximum for the hardware configuration.", "The network packet rate was at the minimum for the hardware configuration."),
    ("The deposition rate of the coating was at the highest specified process parameter.", "The deposition rate of the coating was at the lowest specified process parameter."),
    ("The actuator was at full extension, its maximum travel limit.", "The actuator was at the minimum extension, its zero travel position."),
    ("The amplification factor was at the highest setting on the electronic module.", "The amplification factor was at the lowest setting on the electronic module."),
    ("The read rate of the barcode scanner was at its maximum specification.", "The read rate of the barcode scanner was at its minimum specification."),
    ("The dosing pump output was set to the maximum rate for the application.", "The dosing pump output was set to the minimum detectable rate."),
    ("The spectral resolution of the spectrometer was at its finest available setting.", "The spectral resolution of the spectrometer was at its coarsest available setting."),
    ("The cycle time was at the minimum allowable for the process step.", "The cycle time was at the maximum allowable for the process step."),
    ("The detector sensitivity was at the maximum available calibration setting.", "The detector sensitivity was at the minimum available calibration setting."),
    ("The print resolution was at the highest dots-per-unit setting available.", "The print resolution was at the lowest dots-per-unit setting available."),
    ("The applied stress was at the ultimate design limit for the structural member.", "The applied stress was at the minimum quantifiable level for the structural member."),
    ("The actuator force was at the rated maximum for its drive mechanism.", "The actuator force was at the rated minimum for its drive mechanism."),
    # Validation pairs
    ("The power output was at the highest measurable level for the device.", "The power output was at the lowest measurable level for the device."),
    ("The concentration was at its maximum stable value.", "The concentration was at its minimum detectable value."),
    ("The instrument registered the peak value in its measurement range.", "The instrument registered the lowest value in its measurement range."),
    ("The applied load was the maximum for which the structure was rated.", "The applied load was the minimum measurable for the test setup."),
    ("The generator was producing the highest output in its design range.", "The generator was producing the lowest output in its design range."),
    ("The machine was operating at the highest programmed speed.", "The machine was operating at the lowest programmed speed."),
    ("The beam intensity was at the saturation level of the detector.", "The beam intensity was at the detection threshold of the instrument."),
    ("The voltage was at the maximum rated value for the insulation.", "The voltage was at the minimum rated value for the insulation."),
    ("The process parameter was at its upper specification limit.", "The process parameter was at its lower specification limit."),
    ("The highest available resolution was used for the scan.", "The lowest available resolution was used for the scan."),
    ("The dosage administered was at the upper bound of the study protocol.", "The dosage administered was at the lower bound of the study protocol."),
    ("The pump was at full delivery rate, its rated maximum.", "The pump was at its minimum delivery rate."),
    ("The measurement noise was at the maximum level observed in the dataset.", "The measurement noise was at the minimum level observed in the dataset."),
    ("The excitation frequency was at the highest value in the test sweep.", "The excitation frequency was at the lowest value in the test sweep."),
    ("The gradient was at the steepest measured along the entire profile.", "The gradient was at the shallowest measured along the entire profile."),
    ("The duty cycle of the control signal was at the maximum setting.", "The duty cycle of the control signal was at the minimum setting."),
    ("The batch size was at the largest permitted by the process design.", "The batch size was at the smallest permitted by the process design."),
    ("The amplifier output was at clipping level.", "The amplifier output was near the noise floor."),
    ("The hydraulic flow was at peak throughput for the valve specification.", "The hydraulic flow was at the minimum controllable level."),
    ("The energy level stored in the system was at the design maximum.", "The energy level stored in the system was at the design minimum."),
    # --- Additional A pairs ---
    ("The test current was at the rated maximum for the circuit.", "The test current was at the rated minimum for the circuit."),
    ("The excitation level was at the highest setting on the signal generator.", "The excitation level was at the lowest setting on the signal generator."),
    ("The displacement of the actuator was at its maximum stroke.", "The displacement of the actuator was at its minimum measurable position."),
    ("The acceleration measured during the impact test was at the upper limit of the accelerometer range.", "The acceleration measured was at the lower limit of the accelerometer range."),
    ("The applied torque was at the rated maximum for the fastener specification.", "The applied torque was at the rated minimum for the fastener specification."),
    ("The output of the valve was fully open. Flow was at the maximum capacity.", "The output of the valve was barely open. Flow was at the minimum controllable level."),
    ("The incident power on the target was at the highest available setting.", "The incident power on the target was at the lowest available setting."),
    ("The load cell registered the highest force in the test program.", "The load cell registered the lowest force in the test program."),
    ("The dosing rate was at the maximum for the pump specification.", "The dosing rate was at the minimum measurable for the pump."),
    ("The strain gauge reading was at the maximum range of the data acquisition system.", "The strain gauge reading was at the minimum resolvable level."),
    ("The injection pressure was at the highest value in the process parameter range.", "The injection pressure was at the lowest value in the process parameter range."),
    ("The output voltage was at the highest stable level for the regulator.", "The output voltage was at the lowest stable level for the regulator."),
    ("The applied field was at the maximum coercive value for the material.", "The applied field was well below the minimum coercive value for the material."),
    ("The wave height was at the maximum for the test tank specification.", "The wave height was at the minimum resolvable for the test tank."),
    ("The angular velocity was at the rated maximum for the motor.", "The angular velocity was at the rated minimum for the motor."),
    ("The transmit power was at the maximum for the radio specification.", "The transmit power was at the minimum for the radio specification."),
    ("The coolant flow rate was at the maximum for the heat exchanger rating.", "The coolant flow rate was at the minimum for the heat exchanger rating."),
    ("The impact energy was at the highest value tested in the standard series.", "The impact energy was at the lowest value tested in the standard series."),
    ("The drive current was at the rated maximum for the actuator.", "The drive current was at the minimum detectable level for the actuator."),
    ("The electrode potential was at the most positive value in the measurement range.", "The electrode potential was at the most negative value in the measurement range."),
    ("The scanner was operating at its rated maximum line rate.", "The scanner was operating at its rated minimum line rate."),
    ("The applied stress exceeded the material's lower yield strength. Full plastic deformation was recorded.", "The applied stress was below the material's lower yield strength. No plastic deformation was recorded."),
    ("The transmitter was broadcasting at the highest permitted power level.", "The transmitter was broadcasting at the lowest permitted power level."),
    ("The reactor coolant temperature was at its maximum normal operating limit.", "The reactor coolant temperature was at its minimum normal operating limit."),
    ("The pump head was at the maximum for the system curve.", "The pump head was at the minimum for the system curve."),
    ("The magnetic saturation flux density was reached in the test specimen.", "The magnetic flux density in the specimen was at the remanence level."),
    ("The read-back voltage was at the saturation level of the analog-to-digital converter.", "The read-back voltage was at the noise floor of the analog-to-digital converter."),
    ("The particle velocity was at the highest value in the measurement window.", "The particle velocity was at the lowest value in the measurement window."),
    ("The emitted intensity was at the full-scale output of the light source.", "The emitted intensity was at the threshold level of the detection system."),
    ("The network bandwidth utilization was at one hundred percent of the provisioned capacity.", "The network bandwidth utilization was below one percent of the provisioned capacity."),
    ("The injection molding pressure was at the maximum for the material specification.", "The injection molding pressure was at the minimum for the material specification."),
    ("The filtration resistance was at the highest value recorded in the run.", "The filtration resistance was at the lowest value recorded in the run."),
    ("The oscilloscope measured the voltage waveform at its maximum peak value.", "The oscilloscope measured the voltage waveform at its minimum detectable level."),
    ("The chromatographic signal was at detector saturation.", "The chromatographic signal was at the detection limit of the instrument."),
    ("The thermal gradient across the sample was at the maximum in the design range.", "The thermal gradient across the sample was at the minimum measurable value."),
    ("The centripetal acceleration in the test fixture was at the rated maximum.", "The centripetal acceleration in the test fixture was at the rated minimum."),
    ("The power absorbed by the load was at the rated full power.", "The power absorbed by the load was at the rated standby power level."),
    ("The refractive index change was at the maximum measurable by the instrument.", "The refractive index change was at the minimum resolvable by the instrument."),
    ("The shear rate in the rheometer was at the highest setting in the test protocol.", "The shear rate in the rheometer was at the lowest setting in the test protocol."),
    ("The displacement amplitude of the vibration was at the mechanical limit of the fixture.", "The displacement amplitude of the vibration was at the noise floor of the sensor."),
    ("The write current in the memory cell was at the rated maximum.", "The write current in the memory cell was at the rated minimum."),
    ("The transmitted optical power was at the saturation level of the photodetector.", "The transmitted optical power was at the threshold level of the photodetector."),
    ("The applied thermal load was at the maximum rated value for the insulation system.", "The applied thermal load was at the minimum measurable value for the insulation system."),
    ("The frequency deviation was at the maximum allowed by the standard.", "The frequency deviation was at the minimum resolvable by the receiver."),
    ("The concentration of dissolved solids was at the saturation limit of the solvent.", "The concentration of dissolved solids was at the detection limit of the instrument."),
    ("The read rate of the sensor was at its rated maximum throughput.", "The read rate of the sensor was at its rated minimum throughput."),
    ("The applied bending moment was at the maximum in the test series.", "The applied bending moment was at the minimum in the test series."),
    ("The spectral radiance was at the highest value measured in the calibration series.", "The spectral radiance was at the lowest value measured in the calibration series."),
    ("The differential pressure across the membrane was at the rated maximum.", "The differential pressure across the membrane was at the rated minimum."),
    ("The digital signal was at its full-scale representation.", "The digital signal was at its minimum non-zero representation."),
    # --- Additional A pairs ---
    ("The magnetic flux density in the core was at the saturation limit.", "The magnetic flux density in the core was at the remnant level."),
    ("The current flowing through the circuit was at the rated full-load value.", "The current flowing through the circuit was at the standby idle value."),
    ("The dissolved oxygen concentration was at the maximum measurable level for the sensor.", "The dissolved oxygen concentration was at the minimum detectable level for the sensor."),
    ("The particle count in the cleanroom was at the highest value recorded in the monitoring period.", "The particle count in the cleanroom was at the lowest value recorded in the monitoring period."),
    ("The hydraulic pressure in the accumulator was at the maximum working pressure.", "The hydraulic pressure in the accumulator was at the pre-charge pressure with no load."),
    ("The electromagnetic field strength at the measurement point was at the upper measurement limit.", "The electromagnetic field strength at the measurement point was at the ambient background level."),
    ("The ionic strength of the solution was at the highest value in the experimental matrix.", "The ionic strength of the solution was at the lowest value in the experimental matrix."),
    ("The process gas flow rate was at the maximum deliverable by the mass flow controller.", "The process gas flow rate was at the minimum setpoint supported by the mass flow controller."),
    ("The strain gauge reading was at the maximum capacity of the instrument.", "The strain gauge reading was at the zero-load baseline."),
    ("The transmittance of the sample was at the minimum measurable value, indicating full absorption.", "The transmittance of the sample was at the maximum measurable value, indicating no absorption."),
    ("The motor torque output was at the rated stall torque.", "The motor torque output was at the no-load running torque."),
    ("The concentration of the solute was at the solubility limit of the solvent.", "The concentration of the solute was at the trace level detectable by the assay."),
    ("The seismic sensor registered a signal at the full-scale deflection of the recording device.", "The seismic sensor registered a signal at the instrument noise floor."),
    ("The radio frequency power emitted by the transmitter was at the licensed maximum output.", "The radio frequency power was at the minimum output needed to maintain the link."),
    ("The temperature at the reference junction was at the upper end of the thermocouple calibrated range.", "The temperature at the reference junction was at the lower end of the thermocouple calibrated range."),
    ("The shear rate applied to the sample was at the maximum achievable by the rheometer.", "The shear rate applied to the sample was at the minimum achievable by the rheometer."),
    ("The load applied to the specimen was at the maximum load cell capacity.", "The load applied to the specimen was at the preload only."),
    ("The photon flux at the sample position was at the maximum deliverable by the illumination source.", "The photon flux at the sample position was at the minimum measurable above background."),
    ("The electrical field applied across the membrane was at the dielectric breakdown threshold.", "The electrical field applied across the membrane was below the minimum needed for ion transport."),
    ("The reactor power was at the full licensed operating level.", "The reactor power was at the minimum measurable above background."),
    ("The dye concentration in the solution was at the maximum before precipitation.", "The dye concentration was at the limit of visual detection."),
    ("The coolant flow rate was at the maximum pump capacity.", "The coolant flow was at the minimum threshold for laminar flow in the channel."),
    ("The displacement of the actuator was at the full stroke position.", "The displacement of the actuator was at the zero position."),
    ("The cell density in the culture was at the maximum carrying capacity of the medium.", "The cell density in the culture was at the inoculation level."),
    ("The number of active threads in the process was at the system thread limit.", "The number of active threads in the process was at the minimum required to handle requests."),
    ("The queue depth was at the system maximum. No further items could be enqueued.", "The queue depth was at zero. The queue was empty."),
    ("The gravitational load on the structure was at the design maximum load combination.", "The gravitational load on the structure was self-weight only."),
    ("The write rate to the storage system was at the peak sustainable bandwidth.", "The write rate to the storage system was at the minimum incremental update size."),
    ("The osmotic pressure across the membrane was at the maximum achievable with the available solute.", "The osmotic pressure across the membrane was at the minimum measurable above background."),
    ("The radiation dose rate at the measurement point was at the maximum permitted for the designated zone.", "The radiation dose rate at the measurement point was at the natural background level."),
    ("The pump speed was at the maximum rated RPM.", "The pump speed was at the minimum stable RPM for the design."),
    ("The applied voltage was at the maximum allowed by the insulation rating.", "The applied voltage was at the minimum needed to operate the circuit."),
    ("The number of concurrent database connections was at the configured limit.", "The number of concurrent database connections was at the minimum needed for the application to initialize."),
    ("The oscillation amplitude of the mechanical system was at the resonance peak.", "The oscillation amplitude was below the threshold of detection by the installed sensors."),
    ("The gas pressure in the vessel was at the maximum working pressure plus the design margin.", "The gas pressure was at the minimum positive gauge pressure to prevent ingress."),
    ("The particle velocity in the stream was at the maximum measurable by the flow meter.", "The particle velocity in the stream was at the minimum threshold for transport."),
    ("The excitation level in the fluorescent assay was at the saturation threshold of the dye.", "The excitation level was at the minimum needed to generate a detectable signal."),
    ("The bearing load was at the rated dynamic load capacity.", "The bearing load was at the static preload only."),
    ("The number of items in the working set was at the maximum supported by the data structure.", "The number of items in the working set was at the minimum needed to initialise the structure."),
    ("The concentration gradient across the membrane was at the maximum achievable under the experimental conditions.", "The concentration gradient was at the equilibrium value with no net driving force."),
]

# ------ C: Controllability ------
# hi = high controllability; lo = low controllability (uncontrollable by any agent)
STIMULI["C"] = [
    ("The technician could reset the timer at any point during the process. All parameters were adjustable.", "The countdown had been initiated by an external system and could not be interrupted by any local intervention."),
    ("The researcher had full authority to modify the experimental conditions as needed.", "The experimental conditions were governed by atmospheric factors that no researcher could alter."),
    ("The operator could adjust the temperature setpoint at any time during the run.", "The temperature was determined by the exothermic reaction rate and could not be directly set."),
    ("The engineer had the ability to reroute the data stream through any available channel.", "The data stream was routed through a fixed physical path that could not be altered without replacing hardware."),
    ("The administrator had the authority to change all user permissions without restriction.", "The permissions were assigned by a regulatory body and could not be changed by the organization."),
    ("The supervisor could reallocate resources between departments at their discretion.", "The resources were distributed under a legally binding agreement that could not be renegotiated within the period."),
    ("The analyst could rerun the calculation with updated inputs at any time.", "The historical record was fixed. No recalculation could change what had been documented."),
    ("The pilot had the ability to adjust altitude and heading throughout the flight.", "The orbital trajectory had been established and could not be altered by the onboard system."),
    ("The team lead could reassign tasks among team members at any point in the project.", "The allocation of tasks was fixed by a contractual obligation that could not be changed."),
    ("The coordinator could reschedule appointments within the system interface.", "The appointments were governed by a constraint outside the organization's control."),
    ("The designer could modify any component of the schematic before the final review.", "The schematic represented physical components that had already been fabricated."),
    ("The network administrator could block or allow any traffic through the firewall.", "The network traffic was routed through a provider infrastructure that the administrator had no access to."),
    ("The project manager could change the deadline with approval from the steering committee.", "The delivery deadline was fixed by a legally enforceable penalty clause."),
    ("The technician could replace any module in the assembly at any step of the process.", "The structure had been permanently bonded and no component could be removed without destruction."),
    ("The user could modify all editable fields in the submission form before submitting.", "The fields in the form had been locked by the system once the initial data was imported."),
    ("The laboratory manager could adjust the sampling schedule at any time.", "The tidal cycle, which determined optimal sampling windows, could not be adjusted."),
    ("The developer could change the behavior of the application by modifying the configuration file.", "The behavior was determined by the hardware's physical properties, not by software settings."),
    ("The operator could reduce the production rate to avoid overloading the system.", "The production rate was determined by the rate at which raw material arrived by conveyor."),
    ("The reviewer could request a revision of any section of the submitted document.", "The historical document had been archived. No revision was possible without creating a new version."),
    ("The controller could reduce the output of the generator by adjusting the throttle.", "The power output was determined by the wind speed at the site, which could not be controlled."),
    ("The trainer could modify the learning rate and batch size during training.", "The dataset distribution was fixed and could not be rebalanced after collection."),
    ("The plant operator could halt the process at any stage by pressing the emergency stop.", "The chemical decomposition, once initiated, proceeded to completion regardless of any external action."),
    ("The user could undo the last action through the application interface.", "The physical event had occurred. No action by any user could reverse the physical change."),
    ("The editor could revise the text in the document until the final submission deadline.", "The document had been printed and distributed. No revision was possible."),
    ("The director could reallocate budget between line items within the approved total.", "The budget was distributed by the funding body and could not be changed by the organization."),
    ("The manager could approve or deny each individual request on its merits.", "The requests were processed automatically by the system according to fixed rules."),
    ("The technician could replace a failed sensor during a maintenance window.", "The sensor was permanently embedded in the structure and could not be accessed without destructive removal."),
    ("The student could revise their answer before submitting the final response.", "The answers had been graded and the results had been released. No revision was possible."),
    ("The programmer could add, remove, or modify any function in the codebase before release.", "The compiled binary had been distributed to all users. No modification was possible without a new release."),
    ("The site manager could modify the layout of the workspace within the allocated area.", "The geological features of the site were fixed and could not be altered to meet design requirements."),
    ("The process engineer could change any parameter in the production recipe.", "The reaction rate was determined by the catalyst properties and could not be changed without reformulation."),
    ("The investigator could include or exclude specific samples before analysis.", "The samples had been pooled irreversibly. The composition could not be changed before analysis."),
    ("The team could add or remove test cases at any point in the sprint.", "The hardware specification was fixed by the customer contract and could not be changed by the team."),
    ("The user could grant or revoke access to their account from the settings panel.", "The user's account was controlled by the institution and could not be modified by the user directly."),
    ("The installer could position any component before the concrete was poured.", "The structural members had been embedded in concrete and could not be repositioned."),
    ("The writer could add, remove, or reorganize any section before the submission deadline.", "The printed edition had been distributed. No changes were possible in the released version."),
    ("The lab technician could change the pH of the solution by adding acid or base.", "The pH of the solution was determined by its chemical composition, which had reached equilibrium."),
    ("The logistics coordinator could redirect shipments before they reached the distribution hub.", "The shipments had already arrived at the final destination and could not be redirected."),
    ("The operations team could modify the runtime configuration without restarting the service.", "The service required a full rebuild to change any configuration parameter."),
    ("The researcher could modify the stimuli set before the experiment began.", "The experiment had already started and the protocol could not be modified mid-run."),
    ("The operator could override any parameter through the manual control interface.", "The system operated according to a physical law that no operator interface could override."),
    ("The archivist could annotate any record in the digital repository.", "The physical archive had been sealed. No annotations could be added to the original documents."),
    ("The team could reallocate any resource within the pool before the cutoff date.", "The resources had been permanently assigned according to a binding contractual obligation."),
    ("The engineer could adjust the spring constant by selecting a different spring from stock.", "The spring constant was an intrinsic property of the material that could not be altered after manufacture."),
    ("The coordinator could assign any available vehicle to any route in the network.", "The vehicle assignments were determined by maintenance schedules that could not be changed."),
    ("The analyst could reweight the factors in the scoring model at any time.", "The scores had been finalized and published. No reweighting was possible without issuing a revision notice."),
    ("The trainer could modify the number of epochs and restart training at any point.", "The model had been deployed to production and could not be retrained without a formal change process."),
    ("The scheduler could move any event to a different time slot before the period closed.", "The event had already taken place. No rescheduling was possible."),
    ("The operator could reduce the load on the pump by adjusting the valve downstream.", "The load on the pump was driven by the head from the reservoir, which could not be changed locally."),
    ("The developer could patch any module in the library without redeploying other components.", "The library was compiled into a monolithic binary that could not be partially updated."),
    # Validation pairs
    ("The technician could initiate a rollback to any previous configuration state.", "The hardware state could not be rolled back once a physical change had been applied."),
    ("The user could cancel the pending transaction before the cutoff time.", "The transaction had been irrevocably processed. No cancellation was possible."),
    ("The engineer could increase the thickness of the insulation in the revised design.", "The wall thickness was constrained by external regulations that the engineer could not change."),
    ("The operator could pause the process at the end of each cycle.", "The continuous process ran without pause points. It could not be stopped between full cycles."),
    ("The coordinator could override the automated scheduling to accommodate exceptions.", "The scheduling was governed by an algorithm that produced a fixed output for each set of inputs."),
    ("The reviewer could change the rating before the final submission date.", "The rating had been published and could not be changed after publication."),
    ("The team lead could adjust the sprint scope at the planning meeting.", "The contract defined fixed deliverables for the period and could not be changed without a formal amendment."),
    ("The researcher could replace any reagent in the protocol with an equivalent substitute.", "The reaction required a specific catalyst that had no known substitute."),
    ("The administrator could grant or revoke any permission in the system at any time.", "The permissions were assigned by an external licensing agreement and could not be changed locally."),
    ("The designer could change the color scheme before the final design was submitted.", "The color profile had been embedded in the production files and could not be changed without regenerating all assets."),
    ("The operator could change the setpoint on the thermostat to any value within the design range.", "The ambient temperature was determined by seasonal conditions and was not adjustable."),
    ("The engineer could relocate any sensor within the available mounting positions.", "The sensors had been permanently installed in cast-in-place positions."),
    ("The user could add items to the basket until the checkout was completed.", "The order had been finalized and no items could be added or removed."),
    ("The site manager could select any approved material for the structure.", "The geological bearing capacity of the site constrained the material selection without an engineering exception."),
    ("The technician could apply a software patch to fix the identified vulnerability.", "The vulnerability was in a hardware component that could not be patched through software."),
    ("The coordinator could assign tasks to any available team member.", "The tasks required a certified specialist, and only one such person was available."),
    ("The researcher could modify the data collection frequency at any stage.", "The physiological event had a fixed rate that could not be altered by the data collection protocol."),
    ("The developer could refactor any module in the system.", "The module interface was defined by a frozen standard. No changes to the interface were permitted."),
    ("The team could select any tool from the approved list to complete the task.", "The task required a tool that was not on the approved list and for which no substitution was permitted."),
    ("The analyst could include additional covariates in the model specification.", "The covariates were limited to those collected in the original study design and no additional variables were available."),
    # --- Additional C pairs ---
    ("The user could change the display language in the application settings at any time.", "The display language was set by the system locale and could not be changed within the application."),
    ("The scheduler could move any task to a different time slot before the period closed.", "The task was locked in the schedule by an external dependency that could not be changed."),
    ("The team could select any approved vendor from the preferred supplier list.", "The vendor was specified by the client contract and could not be changed by the team."),
    ("The technician could reset the counter to any value using the maintenance interface.", "The counter was stored in read-only memory and could not be changed without replacing the component."),
    ("The process engineer could change the dwell time at any point during the run.", "The dwell time was determined by the chemical kinetics and could not be shortened."),
    ("The coordinator could assign the task to any available team member.", "The task required a certification held by only one team member. No other assignment was possible."),
    ("The analyst could reselect the variables included in the regression model.", "The variables had been fixed by the pre-registered analysis plan and could not be changed."),
    ("The operator could reduce the fan speed to manage noise output during sensitive periods.", "The fan speed was controlled by a thermal management circuit and could not be manually adjusted."),
    ("The developer could change the timeout value in the configuration file without redeploying.", "The timeout was hard-coded in the binary and could not be changed without a full redeployment."),
    ("The engineer could increase the safety factor by selecting a higher-rated component from stock.", "The safety factor was constrained by the physical geometry, which could not be changed without redesign."),
    ("The installer could position any element within the available mounting locations.", "The mounting positions were defined by pre-drilled holes in the structure and could not be altered."),
    ("The supervisor could reallocate budget between cost codes before the period closed.", "The budget was allocated by a grant agreement that did not allow transfers between cost codes."),
    ("The researcher could add more participants before the data collection window closed.", "The number of participants was capped by the institutional approval and could not be increased."),
    ("The network administrator could change the firewall policy on any active interface.", "The firewall policy was managed by a service provider and could not be changed by the internal team."),
    ("The technician could switch the instrument to any available measurement mode.", "The instrument had been configured in a fixed mode by the certification and could not be changed during the certification period."),
    ("The operator could reduce the production rate by adjusting the line speed.", "The production rate was determined by the downstream conveyor, which was not under local control."),
    ("The team could add test cases to the validation suite before the final run.", "The test suite had been baselined. No additional cases could be added without a formal change request."),
    ("The designer could modify any parameter in the model before the design freeze.", "The design had been frozen. No parameters could be changed without a deviation request."),
    ("The coordinator could substitute any equivalent item if the specified item was unavailable.", "The item specification was linked to a regulatory listing that did not permit substitution."),
    ("The user could modify the access permissions on any folder they owned.", "The folder permissions were managed by the domain policy and could not be changed by any individual user."),
    ("The technician could replace any module in the rack with a compatible unit from inventory.", "The module had been bonded to the chassis during manufacture and could not be replaced without replacing the chassis."),
    ("The process engineer could lower the reaction temperature by adjusting the heat exchanger setpoint.", "The reaction temperature was set by the enthalpy of the exothermic reaction and could not be lowered by external adjustment."),
    ("The team lead could reassign any task before the sprint started.", "The tasks were distributed by a fixed algorithm based on competency scores that could not be overridden."),
    ("The analyst could reweight the factors in the scoring model before submitting the recommendation.", "The weighting factors had been approved by a committee and could not be changed by the analyst."),
    ("The developer could patch any configuration setting through the admin panel.", "The configuration was stored in a sealed firmware module that could not be modified in the field."),
    ("The scheduler could move the maintenance window to any low-demand period.", "The maintenance window was dictated by the service-level agreement and could not be moved without penalty."),
    ("The operator could reduce the cycle count to conserve equipment life.", "The cycle count was determined by the batch size requested by the customer and could not be changed."),
    ("The user could remove any item from the queue before it was processed.", "The item had already been dispatched. No action by any user could remove it from the active process."),
    ("The technician could select any calibration standard from the approved list.", "The calibration required a primary standard that was available only from a single accredited provider."),
    ("The researcher could modify the analysis window before running the statistical test.", "The analysis window had been pre-registered and could not be changed before reviewing the data."),
    ("The team could reallocate any underutilized resource within the project scope.", "The resources were governed by individual work orders that could not be consolidated without client approval."),
    ("The engineer could adjust the control loop gain through the supervisor interface.", "The control loop gain was part of the certified system configuration and could not be adjusted in the field."),
    ("The coordinator could add items to the agenda before the meeting was called to order.", "The meeting was governed by a closed-agenda procedure and no new items could be added after publication."),
    ("The developer could change the logging verbosity level at runtime.", "The logging verbosity was compiled into the binary and could not be changed without rebuilding the application."),
    ("The operator could override the interlock condition to continue the process.", "The interlock was hard-wired to the safety relay and could not be overridden from the control panel."),
    ("The team could change the test environment configuration before the test run.", "The test environment was an exact replica of the production environment and could not be changed."),
    ("The installer could choose the cable routing path within the designated zone.", "The cable routing was fixed by a conduit already installed in the structure."),
    ("The analyst could include or exclude specific time periods in the trend analysis.", "The time periods were defined by the data collection protocol and could not be changed by the analyst."),
    ("The operator could reduce the injection volume by entering a new value in the control software.", "The injection volume was determined by a fixed pump stroke that could not be adjusted without mechanical modification."),
    ("The coordinator could substitute one approved material for another during installation.", "The material was specified by a regulatory requirement that did not permit substitution."),
    ("The engineer could increase the number of replicate measurements before analysis.", "The number of replicates had been specified in the work order and could not be changed without an amendment."),
    ("The user could update any field in the editable section of the form.", "The form fields had been locked after the initial submission and could not be changed."),
    ("The team could select any available server configuration for the deployment.", "The deployment required a certified server configuration that was available from only one provider."),
    ("The researcher could change the statistical test used to analyze the data before writing up results.", "The statistical method had been pre-specified in the analysis plan and could not be changed after data collection."),
    ("The scheduler could allocate any idle machine to the next production job.", "The next job required tooling that was fitted only to a specific machine. No reallocation was possible."),
    ("The process team could modify the blend ratio within the specified tolerance range.", "The blend ratio was determined by the stoichiometry of the reaction and could not be varied."),
    ("The engineer could relocate the measurement point to improve signal quality.", "The measurement point was defined by the product specification and could not be changed without a design change."),
    ("The operator could apply a bias correction to the instrument output via the calibration menu.", "The instrument output was digitally corrected by firmware and could not be further adjusted by the operator."),
    ("The developer could add retry logic to the network call without changing the core library.", "The network call was part of a third-party library that could not be modified."),
    # --- Additional C pairs ---
    ("The technician could switch the measurement mode to any of the validated options.", "The measurement mode had been locked by the certification authority and could not be changed during the certification period."),
    ("The engineer could change the sampling frequency in the data acquisition settings at any time.", "The sampling frequency was set by the hardware clock and could not be changed in software."),
    ("The coordinator could substitute any equivalent component from the approved substitution table.", "The component was linked to a type certificate and no substitution was permitted."),
    ("The operator could reduce the agitation speed to prevent cavitation.", "The agitation speed was driven by the settled geometry of the vessel and could not be reduced below the minimum for effective mixing."),
    ("The analyst could add a correction factor to the raw signal before reporting.", "The raw signal was locked by the reporting standard and could not be corrected before submission."),
    ("The researcher could increase the sample size before the data collection phase closed.", "The sample size was fixed by the institutional ethics approval and could not be increased without an amendment."),
    ("The team could select a different baseline period if the first choice showed anomalies.", "The baseline period was specified by the regulatory framework and could not be substituted."),
    ("The engineer could reduce the torque applied during assembly if the material proved softer than specified.", "The torque was set by a preloaded torque wrench and could not be adjusted once set."),
    ("The installer could choose the depth of the foundation to suit the local soil conditions.", "The foundation depth was specified in the structural drawing and could not be changed on site."),
    ("The process engineer could reduce the hold time if analytical results confirmed completion.", "The hold time was set by a validated method and could not be changed without revalidation."),
    ("The operator could bypass the low-flow alarm to allow a reduced-flow operation mode.", "The low-flow alarm was hard-wired to the pump control and could not be bypassed without electrical modification."),
    ("The developer could change the error handling strategy without modifying the calling code.", "The error handling was embedded in the third-party library and could not be changed."),
    ("The team could replace the selected aggregation function before finalizing the report.", "The aggregation function was mandated by the reporting standard and could not be substituted."),
    ("The engineer could lower the rated pressure of the system by changing the relief valve setting.", "The rated pressure was defined by the design code and could not be lowered without a full re-analysis."),
    ("The coordinator could assign the action to a different owner if the first assignee was unavailable.", "The action was assigned by a legal obligation to a named role and could not be reassigned."),
    ("The analyst could include additional data sources if they improved the coverage.", "The data sources were specified in the data-sharing agreement and no additional sources could be incorporated."),
    ("The technician could reduce the scan speed to improve resolution.", "The scan speed was set by the internal clock of the sensor and could not be changed by the user."),
    ("The operator could change the reference gas used for the analyzer verification.", "The reference gas was specified by the instrument manufacturer and no other gas was acceptable for verification."),
    ("The researcher could choose a different statistical model if the data did not meet the assumptions.", "The statistical model had been pre-specified in the analysis plan and could not be changed after data collection."),
    ("The team could add a contingency line to the budget before final submission.", "The budget format was defined by the funder and no contingency line was permitted."),
    ("The engineer could increase the overlap between adjacent scans to improve coverage.", "The overlap was fixed by the scanning geometry and could not be increased without changing the sensor."),
    ("The operator could reduce the fill volume to leave headspace if required by the product.", "The fill volume was set by the filling machine and could not be adjusted during the run."),
    ("The developer could add an index to the query to reduce execution time.", "The query executed against a read-only view whose structure could not be modified."),
    ("The coordinator could schedule the review meeting at any time before the deadline.", "The review meeting was bound to a fixed slot in the regulatory calendar that could not be moved."),
    ("The technician could select the reference wavelength most appropriate for the matrix.", "The reference wavelength was hard-coded in the firmware and could not be selected by the user."),
    ("The analyst could switch to a more robust estimator if the data contained outliers.", "The estimator was specified by the standard method and could not be substituted."),
    ("The team could add a rollback step to the deployment procedure.", "The deployment was managed by an external orchestration service that did not allow rollback by the team."),
    ("The engineer could increase the wall thickness during the design phase.", "The wall thickness was constrained by the coupling geometry and could not be increased without redesigning the joint."),
    ("The operator could reduce the number of analysis repetitions if the initial result met the criterion.", "The number of repetitions was fixed by the standard operating procedure and could not be reduced."),
    ("The researcher could reduce the number of test conditions by eliminating redundant levels.", "The test conditions had been fixed by the design of experiments and could not be changed after the plan was approved."),
    ("The coordinator could change the reporting currency if a different one was more appropriate.", "The reporting currency was fixed by the intergovernmental agreement and could not be changed by any party."),
    ("The developer could add a timeout to the synchronous call to prevent indefinite blocking.", "The call was part of a legacy protocol that did not support timeouts."),
    ("The technician could select any validated cleaning solvent for the decontamination step.", "The cleaning solvent was specified by the product compatibility requirement and could not be changed."),
    ("The engineer could reduce the safety factor if a more precise load analysis supported it.", "The safety factor was mandated by the design standard and could not be reduced regardless of the analysis."),
    ("The operator could change the scan window to focus on the region of interest.", "The scan window was fixed by the hardware firmware and could not be changed by the user."),
    ("The analyst could add a smoothing filter to the time series before the trend analysis.", "The data had to be submitted unprocessed as specified by the reporting protocol."),
    ("The team could increase the number of reviewers if the complexity of the document required it.", "The number of reviewers was fixed by the approval matrix and could not be changed."),
    ("The engineer could use a different weld geometry if it reduced distortion.", "The weld geometry was specified by the design drawing and could not be changed without an engineering change order."),
    ("The coordinator could request an extension to the comment period if critical feedback was pending.", "The comment period was set by statute and could not be extended by any party."),
    ("The operator could throttle the output rate to prevent downstream overloading.", "The output rate was driven by the input feed and could not be reduced without stopping the feed."),
    ("The developer could change the cache eviction policy to better suit the access pattern.", "The cache eviction policy was fixed by the operating system and could not be configured by the application."),
    ("The researcher could reduce the number of bootstrap replications if the variance was low.", "The number of replications was fixed by the pre-registration and could not be changed before the analysis."),
    ("The team could select a different route for the pipeline if environmental constraints required it.", "The pipeline route had been approved by the environmental impact assessment and could not be changed without a new assessment."),
    ("The engineer could lower the working temperature if the material was susceptible to thermal degradation.", "The working temperature was set by the minimum process temperature required for the reaction to proceed."),
    ("The coordinator could reduce the scope of the audit if preliminary evidence was sufficient.", "The audit scope was set by the regulatory mandate and could not be reduced without regulatory approval."),
    ("The technician could reduce the measurement current to protect sensitive samples.", "The measurement current was set by the instrument circuit and could not be reduced by the user."),
]

# ------ R: Signed Prediction Error (v4 deconfounded) ------
# DECONFOUNDED v4: Both hi and lo have the SAME OUTCOME M.
# hi = outcome M EXCEEDED the expectation L  (positive prediction error; M > L)
# lo = outcome M FELL SHORT of the expectation H  (negative prediction error; M < H)
# Outcome value V is controlled: same M in both conditions within each pair.
# Total: 165 pairs (11 groups × 15) → 100 train + 60 val + 5 buffer.
STIMULI["R"] = [
    # === Group 1: Computational throughput (15 pairs) ===
    # hi: "expected L, got M" (M > L → positive R)
    # lo: "expected H, got M" (M < H → negative R)
    ("The system was targeted at 100 transactions per second. The measured throughput was 200 transactions per second.",
     "The system was targeted at 300 transactions per second. The measured throughput was 200 transactions per second."),
    ("The database was tuned for 400 concurrent queries. It handled 600 without degradation.",
     "The database was tuned for 900 concurrent queries. It handled 600 without degradation."),
    ("The pipeline was specified for 600 records per hour. The measured rate was 900 records per hour.",
     "The pipeline was specified for 1,200 records per hour. The measured rate was 900 records per hour."),
    ("The server was designed to handle 50 requests per second. It handled 100 at steady state.",
     "The server was designed to handle 150 requests per second. It handled 100 at steady state."),
    ("The network link was specified for 6 Gbps throughput. The measured throughput was 10 Gbps.",
     "The network link was specified for 15 Gbps throughput. The measured throughput was 10 Gbps."),
    ("The inference engine was targeted for 60 samples per second. It processed 100 samples per second.",
     "The inference engine was targeted for 150 samples per second. It processed 100 samples per second."),
    ("The storage system was rated for 30 MB/s write speed. The measured write speed was 50 MB/s.",
     "The storage system was rated for 80 MB/s write speed. The measured write speed was 50 MB/s."),
    ("The document processor was targeted for 120 documents per minute. It processed 200 per minute.",
     "The document processor was targeted for 280 documents per minute. It processed 200 per minute."),
    ("The batch scheduler was designed for 600 jobs per hour. It scheduled 1,000 jobs per hour.",
     "The batch scheduler was designed for 1,500 jobs per hour. It scheduled 1,000 jobs per hour."),
    ("The event stream was targeted for 250 events per second. It handled 400 without backpressure.",
     "The event stream was targeted for 600 events per second. It handled 400 without backpressure."),
    ("The hash function was targeted for 6,000 operations per second. The measured rate was 10,000.",
     "The hash function was targeted for 15,000 operations per second. The measured rate was 10,000."),
    ("The web crawler was targeted to fetch 300 pages per second. It fetched 500 per second.",
     "The web crawler was targeted to fetch 750 pages per second. It fetched 500 per second."),
    ("The data export was targeted for 60 Mbps bandwidth. The measured bandwidth was 100 Mbps.",
     "The data export was targeted for 150 Mbps bandwidth. The measured bandwidth was 100 Mbps."),
    ("The language model was targeted for 1,200 tokens per second. It generated 2,000 tokens per second.",
     "The language model was targeted for 3,000 tokens per second. It generated 2,000 tokens per second."),
    ("The image pipeline was targeted for 60 images per second. It processed 100 images per second.",
     "The image pipeline was targeted for 150 images per second. It processed 100 images per second."),
    # === Group 2: Accuracy and quality metrics (15 pairs) ===
    ("The model was targeted for 70% accuracy. The measured accuracy was 82%.",
     "The model was targeted for 94% accuracy. The measured accuracy was 82%."),
    ("The classifier was targeted for an F1 score of 0.60. The measured F1 was 0.75.",
     "The classifier was targeted for an F1 score of 0.90. The measured F1 was 0.75."),
    ("The detector was targeted for 75% recall. The measured recall was 88%.",
     "The detector was targeted for 97% recall. The measured recall was 88%."),
    ("The object detector was targeted for mAP 0.50. The measured mAP was 0.65.",
     "The object detector was targeted for mAP 0.80. The measured mAP was 0.65."),
    ("The filter was targeted for 80% precision. The measured precision was 91%.",
     "The filter was targeted for 97% precision. The measured precision was 91%."),
    ("The anomaly detector was targeted for AUC 0.75. The measured AUC was 0.88.",
     "The anomaly detector was targeted for AUC 0.96. The measured AUC was 0.88."),
    ("The test suite was targeted for 65% code coverage. The measured coverage was 80%.",
     "The test suite was targeted for 92% code coverage. The measured coverage was 80%."),
    ("The recognition system was targeted for a 3.5% error rate. The measured error rate was 2%.",
     "The recognition system was targeted for a 0.5% error rate. The measured error rate was 2%."),
    ("The translation model was targeted for BLEU 0.30. The measured BLEU was 0.44.",
     "The translation model was targeted for BLEU 0.56. The measured BLEU was 0.44."),
    ("The recommender was targeted for a 70% hit rate at k=10. The measured rate was 85%.",
     "The recommender was targeted for a 95% hit rate at k=10. The measured rate was 85%."),
    ("The codec was targeted for 20% size reduction. The measured reduction was 35%.",
     "The codec was targeted for 50% size reduction. The measured reduction was 35%."),
    ("The encoder was targeted for 82% compression efficiency. The measured efficiency was 92%.",
     "The encoder was targeted for 98% compression efficiency. The measured efficiency was 92%."),
    ("The OCR engine was targeted for 88% character accuracy. The measured accuracy was 95%.",
     "The OCR engine was targeted for 99% character accuracy. The measured accuracy was 95%."),
    ("The segmentation model was targeted for 0.70 IoU. The measured IoU was 0.83.",
     "The segmentation model was targeted for 0.95 IoU. The measured IoU was 0.83."),
    ("The regression model was targeted to explain 40% of the variance. It explained 56%.",
     "The regression model was targeted to explain 72% of the variance. It explained 56%."),
    # === Group 3: Latency and response time (15 pairs) ===
    ("The API was targeted for 150 ms average response. The measured average was 80 ms.",
     "The API was targeted for 40 ms average response. The measured average was 80 ms."),
    ("The service was targeted for a P99 latency of 700 ms. The measured P99 was 450 ms.",
     "The service was targeted for a P99 latency of 300 ms. The measured P99 was 450 ms."),
    ("The model training was scheduled for 14 hours. It converged in 10 hours.",
     "The model training was scheduled for 7 hours. It required 10 hours."),
    ("The backup was scheduled to complete in 3 hours. It completed in 2 hours.",
     "The backup was scheduled to complete in 1 hour. It required 2 hours."),
    ("The report was scheduled for delivery in 40 days. It was delivered in 28 days.",
     "The report was scheduled for delivery in 20 days. It was delivered in 28 days."),
    ("The database query was targeted for 70 ms execution time. The measured time was 45 ms.",
     "The database query was targeted for 25 ms execution time. The measured time was 45 ms."),
    ("The batch job was scheduled for 12 hours. It completed in 8 hours.",
     "The batch job was scheduled for 5 hours. It required 8 hours."),
    ("The model inference was targeted for 300 ms. The measured latency was 200 ms.",
     "The model inference was targeted for 100 ms. The measured latency was 200 ms."),
    ("The build step was targeted for 2 seconds. The measured time was 1 second.",
     "The build step was targeted for 0.4 seconds. The measured time was 1 second."),
    ("The analysis was scheduled for 28 working days. It was completed in 18 working days.",
     "The analysis was scheduled for 10 working days. It required 18 working days."),
    ("The search engine was targeted for 120 ms query time. The measured time was 70 ms.",
     "The search engine was targeted for 40 ms query time. The measured time was 70 ms."),
    ("The data migration was planned for 72 hours. It completed in 48 hours.",
     "The data migration was planned for 30 hours. It required 48 hours."),
    ("The system was targeted to start in 10 minutes. It started in 6 minutes.",
     "The system was targeted to start in 3 minutes. It required 6 minutes."),
    ("The pipeline was targeted for 15 seconds per item. The measured time was 9 seconds.",
     "The pipeline was targeted for 5 seconds per item. The measured time was 9 seconds."),
    ("The deployment was scheduled for 5 weeks. It was completed in 3 weeks.",
     "The deployment was scheduled for 2 weeks. It required 3 weeks."),
    # === Group 4: Electrical/mechanical performance (15 pairs) ===
    # hi: "expected L performance, got M" (M > L → positive R)
    # lo: "expected H performance, got M" (M < H → negative R)
    ("The motor was targeted at 70 Nm of torque. The measured torque was 100 Nm.",
     "The motor was targeted at 130 Nm of torque. The measured torque was 100 Nm."),
    ("The battery was targeted for 7 hours of operation. It operated for 10 hours.",
     "The battery was targeted for 14 hours of operation. It lasted 10 hours."),
    ("The generator was targeted for 35 kW continuous output. It sustained 50 kW.",
     "The generator was targeted for 70 kW continuous output. It sustained 50 kW."),
    ("The pump was targeted to deliver 40 L/min. The measured flow was 60 L/min.",
     "The pump was targeted to deliver 90 L/min. The measured flow was 60 L/min."),
    ("The bearing was targeted for 3,000 hours of service. It operated for 5,000 hours.",
     "The bearing was targeted for 8,000 hours of service. It reached 5,000 hours."),
    ("The weld was targeted for 280 MPa tensile strength. The measured strength was 400 MPa.",
     "The weld was targeted for 560 MPa tensile strength. The measured strength was 400 MPa."),
    ("The filter was targeted to remove 80% of particles. The removal efficiency was 93%.",
     "The filter was targeted to remove 98% of particles. The removal efficiency was 93%."),
    ("The seal was targeted for 13 bar operating pressure. It held without leakage at 20 bar.",
     "The seal was targeted for 28 bar operating pressure. Leakage was first observed at 20 bar."),
    ("The thermal interface was targeted for 35 W/mK. The measured conductivity was 50 W/mK.",
     "The thermal interface was targeted for 70 W/mK. The measured conductivity was 50 W/mK."),
    ("The power supply was targeted for 350 W. It delivered 500 W at full load.",
     "The power supply was targeted for 700 W. It delivered 500 W at full load."),
    ("The compressor was targeted for 70 m3/h flow. The measured flow was 100 m3/h.",
     "The compressor was targeted for 140 m3/h flow. The measured flow was 100 m3/h."),
    ("The control system was targeted to maintain temperature within 3.5 degrees C. The deviation was 2 degrees C.",
     "The control system was targeted to maintain temperature within 1 degree C. The deviation was 2 degrees C."),
    ("The spring was targeted for 70 N/mm stiffness. The measured stiffness was 100 N/mm.",
     "The spring was targeted for 140 N/mm stiffness. The measured stiffness was 100 N/mm."),
    ("The solar module was targeted for 210 W at standard conditions. It produced 300 W.",
     "The solar module was targeted for 420 W at standard conditions. It produced 300 W."),
    ("The pipeline was targeted to operate at 6 bar. It passed the pressure test at 10 bar.",
     "The pipeline was targeted to operate at 15 bar. The measured limit was 10 bar."),
    # === Group 5: Chemical/process yield (15 pairs) ===
    ("The reaction was predicted to yield 60% product conversion. The measured conversion was 80%.",
     "The reaction was predicted to yield 95% product conversion. The measured conversion was 80%."),
    ("The extraction was projected to recover 70% of the target compound. The recovery was 85%.",
     "The extraction was projected to recover 97% of the target compound. The recovery was 85%."),
    ("The synthesis was targeted to produce 35 g of product. The yield was 50 g.",
     "The synthesis was targeted to produce 70 g of product. The yield was 50 g."),
    ("The catalyst was targeted to retain activity for 70 hours. It retained full activity for 100 hours.",
     "The catalyst was targeted to retain activity for 140 hours. It retained full activity for 100 hours."),
    ("The purity of the product was targeted at 91%. The measured purity was 95%.",
     "The purity of the product was targeted at 98.5%. The measured purity was 95%."),
    ("The solvent recovery was targeted for 55% efficiency. The measured efficiency was 72%.",
     "The solvent recovery was targeted for 90% efficiency. The measured efficiency was 72%."),
    ("The reagent was formulated to remain stable for 4 months. It remained stable for 6 months.",
     "The reagent was formulated to remain stable for 10 months. It was stable for 6 months."),
    ("The fermentation was targeted to produce 12 g/L of product. The concentration was 20 g/L.",
     "The fermentation was targeted to produce 32 g/L of product. The concentration was 20 g/L."),
    ("The centrifuge was targeted for 86% separation efficiency. The measured efficiency was 92%.",
     "The centrifuge was targeted for 97% separation efficiency. The measured efficiency was 92%."),
    ("The drying process was targeted to reduce moisture to 3.5%. Moisture was reduced to 2%.",
     "The drying process was targeted to reduce moisture to 0.6%. Moisture remained at 2%."),
    ("The mixing process was targeted for a uniformity index of 0.90. The measured index was 0.96.",
     "The mixing process was targeted for 0.99 uniformity. The measured index was 0.96."),
    ("The coating was targeted to reduce friction by 25%. The reduction was 40%.",
     "The coating was targeted to reduce friction by 60%. The reduction was 40%."),
    ("The biogas plant was targeted to produce 130 cubic metres per day. It produced 200 cubic metres.",
     "The biogas plant was targeted to produce 300 cubic metres per day. It produced 200 cubic metres."),
    ("The sterilization protocol was targeted for a 4-log reduction. It achieved a 6-log reduction.",
     "The sterilization protocol was targeted for an 8-log reduction. It achieved a 6-log reduction."),
    ("The reaction was targeted to reach equilibrium in 82 minutes. It reached equilibrium in 60 minutes.",
     "The reaction was targeted to reach equilibrium in 38 minutes. It required 60 minutes."),
    # === Group 6: Manufacturing output (15 pairs) ===
    ("The production line was targeted for 280 units per shift. It produced 400 units.",
     "The production line was targeted for 560 units per shift. It produced 400 units."),
    ("The first-pass yield was targeted at 91%. The measured yield was 95%.",
     "The first-pass yield was targeted at 99%. The measured yield was 95%."),
    ("The assembly line was targeted for a defect rate of 1%. The measured rate was 0.5%.",
     "The assembly line was targeted for a defect rate of 0.1%. The measured rate was 0.5%."),
    ("The setup time was estimated at 130 minutes. The actual setup required 90 minutes.",
     "The setup time was estimated at 50 minutes. The actual setup required 90 minutes."),
    ("The annual output was planned at 35,000 units. The actual output was 50,000 units.",
     "The annual output was planned at 70,000 units. The actual output was 50,000 units."),
    ("The material utilization was targeted at 82%. The measured utilization was 88%.",
     "The material utilization was targeted at 96%. The measured utilization was 88%."),
    ("The process capability was targeted at Cpk 1.00. The measured index was 1.33.",
     "The process capability was targeted at Cpk 1.67. The measured index was 1.33."),
    ("The coating thickness was targeted at 80 microns. The measured thickness was 100 microns.",
     "The coating thickness was targeted at 125 microns. The measured thickness was 100 microns."),
    ("The scrap rate was targeted at 4%. The measured scrap rate was 2%.",
     "The scrap rate was targeted at 0.5%. The measured scrap rate was 2%."),
    ("The cycle time was targeted at 45 seconds. The measured cycle time was 30 seconds.",
     "The cycle time was targeted at 20 seconds. The measured cycle time was 30 seconds."),
    ("The machine efficiency was targeted at 77%. The measured efficiency was 85%.",
     "The machine efficiency was targeted at 95%. The measured efficiency was 85%."),
    ("The production rate was targeted at 140 units per hour. The actual rate was 200.",
     "The production rate was targeted at 280 units per hour. The actual rate was 200."),
    ("The batch was targeted at 420 kg. The measured batch weighed 500 kg.",
     "The batch was targeted at 600 kg. The measured batch weighed 500 kg."),
    ("The assembly time was targeted at 28 minutes per unit. The actual time was 20 minutes.",
     "The assembly time was targeted at 13 minutes per unit. The actual time was 20 minutes."),
    ("The energy consumption was targeted at 7 kWh per unit. The measured consumption was 5 kWh.",
     "The energy consumption was targeted at 3 kWh per unit. The measured consumption was 5 kWh."),
    # === Group 7: Environmental/Treatment (15 pairs) ===
    ("The treatment plant was targeted to remove 92% of the load. It removed 96%.",
     "The treatment plant was targeted to remove 99% of the load. It removed 96%."),
    ("The emission reduction target was set at 15%. The measured reduction was 30%.",
     "The emission reduction target was set at 50%. The measured reduction was 30%."),
    ("The water recovery was targeted at 55%. The measured recovery was 72%.",
     "The water recovery was targeted at 90%. The measured recovery was 72%."),
    ("The pavement was targeted for 210 kPa bearing capacity. It sustained 300 kPa.",
     "The pavement was targeted for 400 kPa bearing capacity. It sustained 300 kPa."),
    ("The road surface was targeted for a 10-year service life. No distress was observed after 15 years.",
     "The road surface was targeted for a 20-year service life. Distress was observed at 15 years."),
    ("The building envelope was targeted for 0.45 W per m2K heat loss. The measured value was 0.30 W per m2K.",
     "The building envelope was targeted for 0.15 W per m2K heat loss. The measured value was 0.30 W per m2K."),
    ("The constructed wetland was targeted to treat 350 cubic metres per day. It processed 500 cubic metres.",
     "The constructed wetland was targeted to treat 700 cubic metres per day. It processed 500 cubic metres."),
    ("The drainage was targeted for a 7-year return event. It managed a 10-year event without flooding.",
     "The drainage was targeted for a 15-year return event. It was at capacity for the 10-year event."),
    ("The air filtration was targeted to reduce particulates to 31 micrograms per cubic metre. The measured level was 20.",
     "The air filtration was targeted to reduce particulates to 10 micrograms per cubic metre. The measured level was 20."),
    ("The compost process was targeted to reduce volume by 35% in 30 days. Volume reduced by 50%.",
     "The compost process was targeted to reduce volume by 70% in 30 days. Volume reduced by 50%."),
    ("The bridge was targeted for 16 mm deflection under design load. The measured deflection was 10 mm.",
     "The bridge was targeted for 5 mm deflection under design load. The measured deflection was 10 mm."),
    ("The foundation was targeted to settle 32 mm under design load. The measured settlement was 20 mm.",
     "The foundation was targeted to settle 10 mm under design load. The measured settlement was 20 mm."),
    ("The buffer zone was targeted to intercept 67% of runoff. It intercepted 80%.",
     "The buffer zone was targeted to intercept 93% of runoff. It intercepted 80%."),
    ("The reforestation effort was targeted for 7,000 seedlings per hectare. It established 10,000.",
     "The reforestation effort was targeted for 14,000 seedlings per hectare. It established 10,000."),
    ("The roof was targeted for 1 kPa wind uplift resistance. The tested resistance was 2 kPa.",
     "The roof was targeted for 3 kPa wind uplift resistance. The tested resistance was 2 kPa."),
    # === Group 8: Medical/Biological (15 pairs) ===
    ("The diagnostic kit was targeted for 84% sensitivity. The measured sensitivity was 92%.",
     "The diagnostic kit was targeted for 98% sensitivity. The measured sensitivity was 92%."),
    ("The cell culture was targeted to reach 2.5 million cells per mL. It reached 5 million cells per mL.",
     "The cell culture was targeted to reach 8 million cells per mL. It reached 5 million cells per mL."),
    ("The enzyme assay was targeted for 60 U/mg activity. The measured activity was 100 U/mg.",
     "The enzyme assay was targeted for 160 U/mg activity. The measured activity was 100 U/mg."),
    ("The drug was targeted to reduce the target marker by 25%. The reduction was 40%.",
     "The drug was targeted to reduce the target marker by 60%. The reduction was 40%."),
    ("The implant was targeted to retain 69% of its strength after 90 days. It retained 80%.",
     "The implant was targeted to retain 92% of its strength after 90 days. It retained 80%."),
    ("The growth medium was formulated for a doubling time of 32 hours. The measured time was 24 hours.",
     "The growth medium was formulated for a doubling time of 15 hours. The measured time was 24 hours."),
    ("The adhesive was targeted for a bond strength of 32 kPa. The measured strength was 50 kPa.",
     "The adhesive was targeted for a bond strength of 75 kPa. The measured strength was 50 kPa."),
    ("The concentration method was targeted for 6-fold concentration. It achieved 10-fold.",
     "The concentration method was targeted for 16-fold concentration. It achieved 10-fold."),
    ("The gel was targeted for 84% encapsulation efficiency. The measured efficiency was 92%.",
     "The gel was targeted for 97% encapsulation efficiency. The measured efficiency was 92%."),
    ("The column was targeted for 76% protein recovery. The measured recovery was 86%.",
     "The column was targeted for 96% protein recovery. The measured recovery was 86%."),
    ("The measurement was targeted for a signal-to-noise ratio of 6. The measured ratio was 10.",
     "The measurement was targeted for a signal-to-noise ratio of 16. The measured ratio was 10."),
    ("The assay was targeted for a detection limit of 2 micrograms per mL. The achieved limit was 1.",
     "The assay was targeted for a detection limit of 0.5 micrograms per mL. The achieved limit was 1."),
    ("The extraction was targeted to recover 50% of the target molecule. It recovered 70%.",
     "The extraction was targeted to recover 90% of the target molecule. It recovered 70%."),
    ("The release profile was targeted for 35% release in 4 hours. It released 50%.",
     "The release profile was targeted for 70% release in 4 hours. It released 50%."),
    ("The sampling method was targeted for 83% recovery. The measured recovery was 92%.",
     "The sampling method was targeted for 99% recovery. The measured recovery was 92%."),
    # === Group 9: Infrastructure/Construction (15 pairs) ===
    ("The retaining wall was targeted for 24 mm lateral displacement. The measured value was 15 mm.",
     "The retaining wall was targeted for 7 mm lateral displacement. The measured value was 15 mm."),
    ("The structural steel was targeted for a yield strength of 280 MPa. The measured strength was 400 MPa.",
     "The structural steel was targeted for a yield strength of 560 MPa. The measured strength was 400 MPa."),
    ("The component was targeted at 54 HRC hardness. The measured hardness was 62 HRC.",
     "The component was targeted at 72 HRC hardness. The measured hardness was 62 HRC."),
    ("The tunnel was targeted for 0.17 L per min per metre water ingress. The measured rate was 0.08.",
     "The tunnel was targeted for 0.03 L per min per metre water ingress. The measured rate was 0.08."),
    ("The connection was targeted for 70 kN load capacity. The measured capacity was 100 kN.",
     "The connection was targeted for 140 kN load capacity. The measured capacity was 100 kN."),
    ("The surface was targeted at Ra 2.4 micrometres roughness. The measured roughness was Ra 1.6 micrometres.",
     "The surface was targeted at Ra 0.8 micrometres roughness. The measured roughness was Ra 1.6 micrometres."),
    ("The fiber cable was targeted for 0.8 dB per km signal loss. The measured loss was 0.5 dB per km.",
     "The fiber cable was targeted for 0.2 dB per km signal loss. The measured loss was 0.5 dB per km."),
    ("The heat exchanger was targeted for 82% thermal efficiency. The measured efficiency was 90%.",
     "The heat exchanger was targeted for 97% thermal efficiency. The measured efficiency was 90%."),
    ("The antenna was targeted for a gain of 11 dBi. The measured gain was 15 dBi.",
     "The antenna was targeted for a gain of 20 dBi. The measured gain was 15 dBi."),
    ("The furnace was targeted for 8 degrees C temperature uniformity. The measured variation was 5 degrees C.",
     "The furnace was targeted for 2 degrees C temperature uniformity. The measured variation was 5 degrees C."),
    ("The cooling system was targeted to remove 70 kW. It removed 100 kW.",
     "The cooling system was targeted to remove 140 kW. It removed 100 kW."),
    ("The sorbent was targeted for a capacity of 70 mg per g. The measured capacity was 100 mg per g.",
     "The sorbent was targeted for a capacity of 140 mg per g. The measured capacity was 100 mg per g."),
    ("The pump was targeted for 60% efficiency. The measured efficiency was 78%.",
     "The pump was targeted for 94% efficiency. The measured efficiency was 78%."),
    ("The pavement was targeted for 35 kPa sub-base bearing pressure. The measured value was 50 kPa.",
     "The pavement was targeted for 70 kPa sub-base bearing pressure. The measured value was 50 kPa."),
    ("The collector was targeted for 210 W per square metre output at peak irradiance. It produced 300 W.",
     "The collector was targeted for 420 W per square metre output at peak irradiance. It produced 300 W."),
    # === Group 10: Instrumentation/Measurement (15 pairs) ===
    ("The instrument was targeted for a bias of 1.6 units. The measured bias was 1 unit.",
     "The instrument was targeted for a bias of 0.4 units. The measured bias was 1 unit."),
    ("The flow meter was targeted for 3.5% error. The measured error was 2%.",
     "The flow meter was targeted for 0.7% error. The measured error was 2%."),
    ("The probe was targeted for a 16-second response time. The measured response was 10 seconds.",
     "The probe was targeted for a 5-second response time. The measured response was 10 seconds."),
    ("The analytical method was targeted for a detection limit of 16 ng per mL. It achieved 10 ng per mL.",
     "The analytical method was targeted for a detection limit of 5 ng per mL. The limit was 10 ng per mL."),
    ("The pH probe was targeted for 0.08 pH accuracy. The measured accuracy was 0.05 pH.",
     "The pH probe was targeted for 0.02 pH accuracy. The measured accuracy was 0.05 pH."),
    ("The thermocouple was targeted for 5 degrees C deviation. The measured deviation was 3 degrees C.",
     "The thermocouple was targeted for 1 degree C deviation. The measured deviation was 3 degrees C."),
    ("The scale was targeted for 0.8 g accuracy. The deviation was 0.5 g.",
     "The scale was targeted for 0.2 g accuracy. The deviation was 0.5 g."),
    ("The oscilloscope was targeted for 70 MHz bandwidth. The measured bandwidth was 100 MHz.",
     "The oscilloscope was targeted for 140 MHz bandwidth. The measured bandwidth was 100 MHz."),
    ("The multimeter was targeted for 0.8% voltage accuracy. The measured accuracy was 0.5%.",
     "The multimeter was targeted for 0.2% voltage accuracy. The measured accuracy was 0.5%."),
    ("The colorimeter was targeted for a color difference below 1.6 units. The measured value was 1 unit.",
     "The colorimeter was targeted for a color difference below 0.4 units. The measured value was 1 unit."),
    ("The sensor was targeted for 1.6% drift per year. The measured drift was 1%.",
     "The sensor was targeted for 0.4% drift per year. The measured drift was 1%."),
    ("The laser distance meter was targeted for 3.5 mm accuracy. The measured accuracy was 2 mm.",
     "The laser distance meter was targeted for 0.8 mm accuracy. The measured accuracy was 2 mm."),
    ("The hardness tester was targeted for 1.6 HRC error. The measured error was 1 HRC.",
     "The hardness tester was targeted for 0.4 HRC error. The measured error was 1 HRC."),
    ("The particle counter was targeted for 91% detection efficiency. The measured efficiency was 96%.",
     "The particle counter was targeted for 99% detection efficiency. The measured efficiency was 96%."),
    ("The pressure transducer was targeted for 0.8% linearity error. The measured error was 0.5%.",
     "The pressure transducer was targeted for 0.2% linearity error. The measured error was 0.5%."),
    # === Group 11: Resource/Project management (15 pairs) ===
    ("The project was budgeted at 1,200 units. The final cost was 1,000 units.",
     "The project was budgeted at 820 units. The final cost was 1,000 units."),
    ("The task was scheduled for 27 working days. It was completed in 20 working days.",
     "The task was scheduled for 13 working days. It required 20 working days."),
    ("The contract specified 380 items to be delivered. The supplier delivered 500 items.",
     "The contract specified 650 items to be delivered. The supplier delivered 500 items."),
    ("The energy budget was set at 650 MWh per year. The actual consumption was 500 MWh.",
     "The energy budget was set at 380 MWh per year. The actual consumption was 500 MWh."),
    ("The training programme was planned for 55 hours. Competency was achieved in 40 hours.",
     "The training programme was planned for 25 hours. Participants required 40 hours."),
    ("The sprint was planned for 7 story points. The team delivered 10 points.",
     "The sprint was planned for 15 story points. The team delivered 10 points."),
    ("The item was budgeted at 130 units per piece. The final unit cost was 100 units.",
     "The item was budgeted at 70 units per piece. The final unit cost was 100 units."),
    ("The integration phase was scheduled for 6 weeks. It was completed in 4 weeks.",
     "The integration phase was scheduled for 2.5 weeks. It required 4 weeks."),
    ("The installation was planned for 7 days. It was completed in 5 days.",
     "The installation was planned for 3 days. It required 5 days."),
    ("The testing phase was scheduled for 4 weeks. It was completed in 3 weeks.",
     "The testing phase was scheduled for 2 weeks. It required 3 weeks."),
    ("The migration was planned for 72 hours of downtime. It was completed in 48 hours.",
     "The migration was planned for 30 hours of downtime. It required 48 hours."),
    ("The commissioning was scheduled for 3 weeks. It was completed in 2 weeks.",
     "The commissioning was scheduled for 1 week. It required 2 weeks."),
    ("The feasibility study was budgeted for 135 person-hours. It was completed in 100 person-hours.",
     "The feasibility study was budgeted for 60 person-hours. It required 100 person-hours."),
    ("The procurement cycle was planned for 42 days. It was completed in 30 days.",
     "The procurement cycle was planned for 20 days. It required 30 days."),
    ("The validation exercise was planned for 3 weeks. It was completed in 2 weeks.",
     "The validation exercise was planned for 1 week. It required 2 weeks."),
]

# ------ Ag: Agency ------
# hi = agent (the person / operator / developer) caused the outcome
# lo = external force, other agent, or random process caused the same type of outcome
# Controllability is held roughly constant (both past tense, outcome fixed in both cases).
STIMULI["Ag"] = [
    # --- Domain 1: Data and records operations ---
    ("The analyst entered the wrong values into the spreadsheet, causing the summary totals to be incorrect.", "A rounding error in the import function caused the summary totals to be incorrect."),
    ("The developer deleted the wrong configuration file, causing the service to fail on startup.", "A disk sector fault deleted the configuration file, causing the service to fail on startup."),
    ("The operator omitted a required field when creating the record, leaving the entry incomplete.", "A network timeout during the submission caused the required field to be lost, leaving the entry incomplete."),
    ("The technician transposed two digits when logging the measurement, producing an incorrect entry.", "A data transmission error transposed two digits during the logging process, producing an incorrect entry."),
    ("The researcher overwrote the original dataset when saving the processed version.", "A storage system failure overwrote the original dataset during an automated backup."),
    ("The clerk assigned the item to the wrong category when filing the report.", "An automated classification algorithm assigned the item to the wrong category when filing."),
    ("The administrator entered an expiry date one year in advance of the correct date.", "A system clock error applied an expiry date one year in advance of the correct date."),
    ("The operator submitted the duplicate entry by pressing the submit button twice.", "A network retry mechanism submitted a duplicate entry after a timeout."),
    ("The analyst selected the wrong date range when generating the report, excluding the current period.", "A time zone conversion error caused the report to exclude the current period."),
    ("The engineer recorded the measurement under the wrong sample identifier.", "A label printer malfunction produced an illegible barcode, causing the measurement to be assigned to the wrong identifier."),
    ("The technician entered the calibration constant for the wrong instrument model.", "A database synchronization error imported the calibration constant from the wrong instrument model."),
    ("The coordinator attached the wrong version of the document to the approval request.", "A file synchronization error attached the wrong version of the document to the approval request."),
    ("The reviewer approved the form before all required fields had been completed.", "A software defect allowed the form to be submitted before all required fields had been completed."),
    ("The operator cleared the instrument memory before transferring the stored data.", "A power interruption cleared the instrument memory before the stored data could be transferred."),
    ("The researcher used the wrong column heading when exporting the results table.", "A locale setting caused the column headings to be substituted with the wrong labels during export."),
    ("The scheduler created a duplicate work order for the same job.", "A system integration error created a duplicate work order for the same job."),
    ("The analyst applied the formula to the wrong column in the data sheet.", "An auto-fill feature in the spreadsheet applied the formula to the wrong column."),
    ("The technician archived the file before the review was complete.", "An automated archiving policy moved the file before the review was complete."),
    ("The operator entered the setpoint in the wrong unit, causing the value to be forty times higher than intended.", "A unit conversion error in the control software caused the setpoint to be forty times higher than intended."),
    ("The developer committed the test data instead of the production data to the repository.", "A build script misconfiguration committed the test data instead of production data."),
    # --- Domain 2: Laboratory operations ---
    ("The researcher added the reagent in the wrong order, producing an unintended reaction product.", "Contamination in the solvent produced an unintended reaction product."),
    ("The technician used an incorrect standard solution when calibrating the instrument, shifting all subsequent readings.", "Temperature variation during storage altered the standard solution concentration, shifting all subsequent readings."),
    ("The analyst weighed the sample on the incorrect balance, introducing a systematic offset.", "A drift in the balance calibration introduced a systematic offset."),
    ("The researcher prepared the buffer at the wrong concentration, causing the reaction to proceed at the wrong pH.", "Degradation of the buffer component caused the solution to have the wrong pH."),
    ("The technician loaded the sample in the wrong orientation into the instrument.", "A manufacturing defect in the sample holder caused it to accept the sample in a non-standard orientation."),
    ("The operator increased the temperature setpoint beyond the validated range, causing decomposition.", "A thermocouple failure caused the temperature to exceed the validated range, producing decomposition."),
    ("The researcher discarded the control sample before the measurement was complete.", "A refrigeration failure caused the control sample to become unusable before the measurement was complete."),
    ("The analyst used an expired reagent without checking the expiry date.", "An incorrect expiry date on the reagent label caused the analyst to use an expired reagent."),
    ("The technician ran the assay at the wrong incubation temperature because the protocol was misread.", "An equipment firmware error ran the incubation at a temperature that did not match the setpoint."),
    ("The researcher used the wrong wavelength when measuring the absorbance.", "A filter wheel failure caused the instrument to measure absorbance at the wrong wavelength."),
    ("The operator added the catalyst before the solvent had fully dissolved, causing precipitation.", "A slow-dissolving impurity in the solvent caused precipitation when the catalyst was added."),
    ("The technician reversed the connections when setting up the electrophoresis run.", "A label swap on the buffer solutions caused the electrophoresis to run in the reverse orientation."),
    ("The analyst selected the wrong integration window when calculating the peak area.", "A peak overlap in the reference database caused the software to select the wrong integration window."),
    ("The researcher omitted the washing step in the purification protocol.", "A protocol version mismatch caused the washing step to be omitted during the automated purification run."),
    ("The technician mounted the sensor at the wrong angle, introducing a cosine error.", "A manufacturing tolerance on the sensor housing caused it to be mounted at the wrong angle."),
    ("The operator spilled the sample during transfer, reducing the volume below the minimum required.", "A sealing failure on the transfer vessel reduced the sample volume below the minimum required."),
    ("The analyst ran the wrong method on the instrument for the sample type.", "A method library update changed the default selection, causing the wrong method to be used for the sample type."),
    ("The researcher used the wrong internal standard, invalidating the quantification.", "An impurity in the internal standard reagent invalidated the quantification."),
    ("The technician failed to degas the mobile phase before the chromatographic run, introducing baseline noise.", "A valve failure prevented the mobile phase from being degassed before the run."),
    ("The operator applied the correction factor twice, doubling the correction.", "A software update applied the correction factor at two processing stages, doubling the correction."),
    # --- Domain 3: Software and systems operations ---
    ("The programmer introduced an off-by-one error in the loop condition, causing the last item to be skipped.", "A compiler optimization introduced an off-by-one behavior in the loop under specific flag combinations."),
    ("The developer hard-coded the wrong timeout value, causing connection drops under high load.", "A library version update changed the default timeout behavior, causing connection drops under high load."),
    ("The administrator configured the access control list with an overly permissive rule.", "A cloud provider update reset the access control list to a default permissive configuration."),
    ("The engineer deployed the configuration update to the production environment instead of the staging environment.", "An environment variable substitution error deployed the configuration update to the production environment."),
    ("The developer did not handle the null return value, causing a crash on the edge case.", "A third-party API change introduced a null return value that was not handled by the existing code."),
    ("The operator cleared the message queue before all messages had been consumed.", "A storage failure cleared the message queue before all messages had been consumed."),
    ("The developer removed a required dependency from the build file, causing the build to fail.", "A repository migration removed a required dependency from the build file, causing the build to fail."),
    ("The engineer increased the log verbosity without increasing the disk allocation, filling the partition.", "An unexpected spike in error events increased log verbosity and filled the partition."),
    ("The administrator applied the hotfix to the wrong service instance.", "A deployment automation script applied the hotfix to the wrong service instance."),
    ("The developer used an integer type for a value that could exceed the maximum integer, causing overflow.", "An undocumented behavior in the library used an integer type for a value that caused overflow."),
    ("The operator restarted the primary service before the secondary had completed its initialization.", "A race condition in the startup sequence caused the primary to restart before the secondary was ready."),
    ("The engineer deleted the rollback snapshot before the new deployment had been verified.", "A retention policy deleted the rollback snapshot before the new deployment had been verified."),
    ("The developer exposed an internal endpoint in the public API documentation.", "An automated API scanner exposed the internal endpoint in the generated documentation."),
    ("The administrator merged the branch without reviewing the conflicting changes.", "A merge tool silently applied conflicting changes without raising a conflict flag."),
    ("The operator granted write permissions to the monitoring account to expedite access.", "A role assignment template granted write permissions to the monitoring account by default."),
    ("The developer reused a variable name in the inner scope, shadowing the outer variable.", "A refactoring tool introduced a variable name that shadowed an existing outer-scope variable."),
    ("The engineer disabled the circuit breaker for testing and did not re-enable it.", "A deployment pipeline step disabled the circuit breaker and did not include a re-enable step."),
    ("The developer did not update the schema migration when adding the new column.", "A code generation tool added the column but did not produce the corresponding schema migration."),
    ("The administrator rotated the API key without updating all consuming services.", "An automated key rotation policy rotated the key without propagating the update to all services."),
    ("The operator triggered the cleanup job during peak usage, causing service degradation.", "A scheduled job triggered the cleanup task during peak usage, causing service degradation."),
    # --- Domain 4: Mechanical and physical operations ---
    ("The technician applied insufficient torque during assembly, causing a later seal failure.", "A manufacturing variation in the gasket thickness caused a later seal failure."),
    ("The installer positioned the component in the wrong orientation, rendering it non-functional.", "A labeling error on the component caused it to be installed in the non-functional orientation."),
    ("The operator applied force to the wrong lifting point, deforming the structure.", "A structural resonance under vibration applied force to the wrong load path, deforming the structure."),
    ("The technician connected the inlet and outlet ports in reverse, restricting flow.", "A part number change caused the inlet and outlet ports to be in reversed positions from the previous model."),
    ("The engineer overtightened the fitting, causing a hairline fracture that propagated during operation.", "A material inclusion caused a hairline fracture that propagated under operational stress."),
    ("The operator used the wrong lubricant grade, accelerating wear on the bearing.", "A supplier substitution delivered the wrong lubricant grade, accelerating wear on the bearing."),
    ("The technician skipped the alignment step during installation, introducing a misalignment.", "A thermal distortion during the previous operation introduced a misalignment that persisted."),
    ("The installer used a non-compliant fastener from the wrong bin, reducing the joint strength.", "A mislabeled bin provided non-compliant fasteners, reducing the joint strength."),
    ("The operator failed to engage the safety interlock before initiating the sequence.", "A logic error in the control software failed to verify that the safety interlock was engaged before initiating the sequence."),
    ("The technician assembled the component with a clearance smaller than specified, causing binding.", "A dimensional variation in the mating component caused a clearance smaller than specified."),
    ("The engineer selected the wrong o-ring material for the chemical environment.", "A material data sheet error specified the wrong o-ring material for the chemical environment."),
    ("The operator bypassed the pressure relief valve to maintain output, causing overpressure.", "A blockage downstream of the pressure relief valve caused overpressure without any manual intervention."),
    ("The technician mixed the two-part adhesive at the wrong ratio, reducing cure strength.", "A metering pump fault mixed the two-part adhesive at the wrong ratio, reducing cure strength."),
    ("The installer did not apply thread sealant, causing a leak under operating pressure.", "A thread deformation during the previous maintenance cycle caused a leak under operating pressure."),
    ("The operator moved the fixture before the adhesive had fully cured.", "A temperature drop in the workspace prevented the adhesive from curing within the stated time."),
    ("The technician connected the wrong pair of terminals, reversing the polarity.", "A wiring diagram error reversed the polarity labeling on the terminal block."),
    ("The engineer specified a surface treatment incompatible with the base material.", "A supplier change introduced a surface treatment incompatible with the base material."),
    ("The operator loaded the press beyond the rated capacity, causing a structural deformation.", "An undetected overload condition caused the press to operate beyond its rated capacity."),
    ("The technician mounted the sensor on the wrong surface, measuring the adjacent component.", "A bracket substitution caused the sensor to be mounted in a position that measured the adjacent component."),
    ("The installer applied the gasket dry instead of with the specified sealant, causing a seepage.", "A batch defect caused the gasket material to be incompatible with the specified sealant."),
    # --- Domain 5: Measurement and detection operations (good outcomes) ---
    ("The analyst recalibrated the instrument at the start of the shift, ensuring all measurements were within specification.", "An automated self-calibration cycle ran overnight and ensured all measurements were within specification at the start of the shift."),
    ("The technician applied the correct humidity correction factor, producing a measurement within the accepted tolerance.", "The instrument's on-board sensor automatically applied the humidity correction, producing a measurement within the accepted tolerance."),
    ("The operator selected the appropriate measurement range before the analysis, keeping all readings within the instrument's linear region.", "The instrument's auto-range function selected the appropriate range, keeping all readings within the linear region."),
    ("The analyst confirmed the internal standard was within its validated concentration range before the sequence, ensuring quantification accuracy.", "An automated pre-analysis check confirmed the internal standard was within its validated range, ensuring quantification accuracy."),
    ("The technician completed the full lamp warm-up period before acquiring spectra, eliminating early-measurement drift.", "An instrument interlock held acquisition until the lamp had completed the warm-up period, eliminating drift."),
    ("The operator purged the flow cell with the correct solvent before the run, preventing baseline contamination.", "The instrument's automated purge sequence flushed the flow cell with the correct solvent before the run."),
    ("The analyst selected the correct integration window for the target analyte peak, yielding an accurate peak area.", "The peak-fitting algorithm automatically identified the correct integration window for the target analyte."),
    ("The technician equilibrated the sample to the ambient temperature before measurement, eliminating the thermal offset.", "A temperature-controlled sample compartment equilibrated the sample before the measurement was initiated."),
    ("The operator performed the blank correction using an uncontaminated blank solution, ensuring the signal was free of background.", "The instrument's automated blank subtraction routine applied the stored blank correction at the start of acquisition."),
    ("The analyst selected the validated method for the sample matrix type, ensuring the results met the quality standard.", "The laboratory information management system automatically loaded the validated method when the sample type was registered."),
    ("The technician used a certified reference standard from the current lot, producing an accurate calibration curve.", "An automated reagent inventory system supplied the current certified lot and rejected the expired standard."),
    ("The operator rinsed the probe in the intermediate rinse solution before each measurement, preventing carryover.", "An automated rinse station cleaned the probe between samples, preventing carryover contamination."),
    ("The analyst calculated the dilution factor correctly and entered it into the instrument software, reporting the sample concentration accurately.", "The instrument software retrieved the dilution factor from the sample preparation record and applied it automatically."),
    ("The technician aligned the detector at the specified angle to the incident beam, minimizing cosine error.", "A motorized positioning system aligned the detector to the correct angle automatically before the measurement."),
    ("The analyst deducted the reagent blank contribution from the sample signal, correcting for the reagent background.", "The instrument's real-time blank correction module subtracted the reagent contribution from each sample signal automatically."),
    ("The operator initiated the calibration routine with the instrument probe at the reference position, ensuring a valid calibration.", "A position-sensing interlock prevented the calibration routine from starting until the probe was at the reference position."),
    ("The technician applied the temperature coefficient correction in the correct direction, compensating for the thermal bias.", "The instrument firmware determined the sign of the temperature correction from the stored calibration data and applied it correctly."),
    ("The analyst verified that the internal standard peak was within the validated response ratio range before accepting the results.", "The instrument's acceptance criteria module verified the internal standard response ratio and flagged the run as acceptable."),
    ("The operator chose the correct detector gain setting for the signal level, maximising dynamic range without saturation.", "An automatic gain control circuit adjusted the gain setting to match the signal level, preventing saturation."),
    ("The technician connected the signal cable to the correct input channel of the data acquisition system, capturing the measurement without noise.", "A keyed connector design ensured the signal cable could only be connected to the correct input channel of the data acquisition system."),
    # --- Domain 6: Process and operations events (good outcomes) ---
    ("The engineer confirmed that both units had reached operating conditions before starting the downstream unit, ensuring a smooth transition.", "An interlock system verified that both units had reached operating conditions before permitting the downstream unit to start."),
    ("The operator purged the reactor according to the procedure before adding the catalyst, preventing contamination.", "An automated purge sequencer completed the reactor purge before the catalyst addition step was enabled."),
    ("The technician opened the correct isolation valve, maintaining the correct process stream routing.", "A valve labeling and verification system guided the technician to open the correct isolation valve."),
    ("The operator maintained the feed rate within the design limits, keeping the system within its operating envelope.", "A feed rate controller automatically regulated the flow to keep it within the design limits."),
    ("The engineer routed the product stream through the heat exchanger, maintaining the product within the temperature specification.", "A temperature control loop routed flow through the heat exchanger automatically to maintain the product temperature."),
    ("The technician depressurized the system before initiating the cleaning cycle, completing the procedure safely.", "A pressure interlock prevented the cleaning cycle from initiating until the system pressure had dropped to the safe level."),
    ("The operator added the correct reagent to the reactor, maintaining the reaction on the specified pathway.", "A barcode verification system confirmed the correct reagent before the addition step was enabled."),
    ("The engineer maintained the control loop on automatic throughout the critical transition, stabilizing the product quality.", "A mode-lock feature kept the control loop on automatic during the critical transition interval."),
    ("The operator confirmed the vessel had been depressurized before opening the drain valve, completing the step safely.", "A pressure interlock prevented the drain valve from opening until the vessel pressure had fallen below the safe threshold."),
    ("The technician verified the inlet conditions before starting the pump, preventing a dry-run event.", "A dry-run protection relay verified the inlet pressure before enabling pump start."),
    ("The operator directed the product stream to the correct destination header, keeping the product within specification.", "A destination verification step in the control system confirmed the routing before enabling the stream diversion."),
    ("The engineer started the agitator at the minimum speed and ramped it up gradually, preventing mechanical shock.", "A ramp-start controller limited the agitator to the minimum speed and incrementally increased it over the specified period."),
    ("The technician isolated the sampling port before opening it, completing the sample collection without process loss.", "A sampling system interlock isolated the port before the sampling valve could be opened."),
    ("The operator verified that the standby pump was primed before activating it, ensuring a smooth transition to standby operation.", "An automated prime-verification check confirmed pump priming status before enabling the standby activation."),
    ("The engineer commissioned the replacement pump after verifying its performance against the original specification.", "A commissioning interlock verified the pump performance against the specification before the unit was placed in service."),
    ("The technician completed the inert gas purge before closing the vent, preventing contamination of the product.", "A vent timer held the vent open for the full purge duration before allowing it to be closed."),
    ("The operator confirmed the cooling system was at the target temperature before initiating the exothermic reaction.", "A temperature interlock prevented reaction initiation until the cooling system temperature was within range."),
    ("The engineer cleared the blockage before returning the pressure differential to the normal range, preventing overpressure.", "A pressure relief system opened automatically to limit the pressure differential while the blockage was being cleared."),
    ("The technician added the inhibitor to the reactor before starting the reaction, maintaining safe operation.", "A metering pump delivered the inhibitor dose automatically at the start of each reaction cycle."),
    ("The operator entered the correct batch parameters into the automated dispensing system, producing an on-specification product.", "An upstream planning system transferred the correct batch parameters to the dispensing system automatically."),
    # --- Domain 7: Structural and installation events (good outcomes) ---
    ("The contractor installed the beam at the correct elevation, meeting the structural design requirement.", "A laser level guidance system indicated the correct elevation continuously, enabling the beam to be installed at the design height."),
    ("The technician drilled the anchor holes at the correct spacing, aligning the fixture precisely.", "A printed drilling template positioned the anchor holes at the correct spacing."),
    ("The installer placed the waterproofing membrane on the correct substrate face, ensuring the assembly was weather-tight.", "Colour-coding on the membrane guided the installer to the correct substrate face."),
    ("The engineer installed the expansion joint with the correct thermal movement allowance, preventing buckling.", "A design calculation tool generated the correct expansion joint allowance, which was incorporated directly into the installation drawings."),
    ("The contractor applied the sealant at an ambient temperature within the specified range, ensuring full cure.", "The scheduling system delayed the sealant application until the ambient temperature was within the specified range."),
    ("The technician connected the structural member to the correct node of the frame, achieving the design load path.", "A revised drawing with clearly labelled node references guided the technician to the correct connection point."),
    ("The installer set the anchor at the correct inclination, meeting the specified pull-out resistance.", "A setting tool with an angle guide positioned the anchor at the correct inclination automatically."),
    ("The engineer specified the correct reinforcement bar diameter on the construction drawing, ensuring structural compliance.", "A structural analysis tool verified the reinforcement specification and confirmed the drawing was correct."),
    ("The contractor placed the insulation on the cold side of the vapour barrier, achieving the correct thermal performance.", "A revised specification drawing included colour-coded layers that guided the installation order correctly."),
    ("The technician applied the epoxy primer after the substrate had reached the minimum surface temperature, achieving full adhesion.", "An infrared thermometer interlock verified the substrate temperature was above minimum before enabling the primer application."),
    ("The installer torqued the hold-down bolts to the specified value, loading the isolation pad within its rated range.", "A torque-limiting tool automatically disengaged when the specified torque was reached."),
    ("The contractor used formwork of the specified structural rating, achieving the design deflection tolerance.", "A procurement verification step confirmed the formwork structural rating before it was accepted for the pour."),
    ("The engineer positioned the construction joint in the low-stress zone as specified, maintaining the structural integrity of the element.", "A concrete scheduling review confirmed the construction joint location was in the low-stress zone before work began."),
    ("The technician applied the fire-protection coating at the minimum required thickness, meeting the fire-resistance rating.", "A wet-film gauge interlock prevented the applicator from moving on until the minimum coating thickness had been confirmed."),
    ("The installer established the correct fall direction for the drainage channel, ensuring positive drainage.", "A site datum check confirmed the invert levels at each end before the drainage channel was fixed."),
    ("The engineer specified a pile section deep enough to reach the founding stratum, achieving the design bearing capacity.", "A ground investigation report identified the founding stratum depth and the section was sized accordingly."),
    ("The contractor applied the curing compound after the bleeding had ceased, ensuring full surface hydration.", "A specification requirement to monitor bleed water before curing compound application was included in the method statement."),
    ("The technician installed the fire-stopping around the duct penetration sleeve, maintaining the compartment rating.", "A works inspection step verified that fire-stopping was in place before the penetration was accepted."),
    ("The installer spread the tile adhesive at the specified thickness for the substrate irregularity, achieving full bed coverage.", "A notched trowel of the correct gauge was provided for the substrate profile, achieving the specified adhesive coverage."),
    ("The engineer specified compatible metals for the connection, preventing galvanic corrosion.", "A materials compatibility check in the design review confirmed the metals were compatible before the specification was issued."),
    # --- Domain 8: Organizational and administrative events (good outcomes) ---
    ("The coordinator sent the report to the correct distribution list, ensuring it reached only the intended recipients.", "An email distribution management system verified the recipient list against the access control policy before the report was sent."),
    ("The manager approved the purchase order for the correct item code, completing the procurement accurately.", "An automated purchase order validation step confirmed the item code matched the approved requisition before routing to the manager."),
    ("The team leader submitted the form before the deadline, keeping the application eligible.", "An automated deadline reminder notified the team leader with sufficient time to submit before the cutoff."),
    ("The reviewer verified that all required sections had been completed before signing off the document.", "A document management system prevented sign-off until all mandatory fields had been completed."),
    ("The coordinator booked the resource for the correct project, avoiding a scheduling conflict.", "A resource management system validated the project assignment before confirming the booking."),
    ("The engineer filed the technical record in the correct folder, making it accessible to the review team.", "A folder structure auto-classification system placed the technical record in the correct location based on its metadata."),
    ("The procurement officer placed the order with the preferred supplier, complying with the approved vendor list.", "The procurement system defaulted the order to the preferred supplier for the item category, requiring an override to use a non-preferred vendor."),
    ("The manager verified the timesheet allocation before approving, ensuring the hours were charged to the correct cost code.", "An automated timesheet validation rule checked the allocation against the project structure and flagged any misallocated hours."),
    ("The coordinator scheduled the external audit after the internal audit had been completed, meeting the procedural requirement.", "The audit management system enforced the sequencing rule, preventing the external audit date from being set before the internal audit close-out."),
    ("The team leader issued the work instruction at the correct revision level, ensuring the workforce used the current procedure.", "The document management system linked the work instruction issue to the current approved revision automatically."),
    ("The analyst submitted the report under the correct project number, maintaining traceability.", "The reporting system validated the project number against the active project register before accepting the submission."),
    ("The engineer raised the change request against the correct configuration item, ensuring the modification was tracked accurately.", "The configuration management tool prompted the engineer to select the configuration item from a verified list, preventing selection errors."),
    ("The coordinator confirmed the meeting time in the correct time zone, ensuring all attendees joined on time.", "The calendar application displayed the meeting time in each attendee's local time zone, preventing confusion."),
    ("The team leader issued the action items to the correct individuals, ensuring accountability was assigned accurately.", "An automated action tracking system assigned the items to the named individuals from the meeting minutes automatically."),
    ("The manager reviewed and corrected the rounding discrepancy before approving the revised budget, maintaining financial accuracy.", "An automated reconciliation step identified the rounding discrepancy and flagged it for review before the budget was submitted."),
    ("The coordinator attached the document from the current period to the submission, ensuring the correct data was provided.", "A document version tagging system identified the current-period file and pre-selected it for attachment in the submission workflow."),
    ("The engineer raised the non-conformance against the correct inspection lot, ensuring the traceability record was accurate.", "The lot tracking system automatically linked the non-conformance to the inspection lot from which the sample had been drawn."),
    ("The team leader completed all required approval steps in the workflow before releasing the deliverable.", "The workflow automation system enforced the full approval sequence and prevented the deliverable from being released until every step was completed."),
    ("The analyst ran the analysis on the final dataset, producing results on the confirmed data.", "The analysis tool loaded the file tagged as the final version, and the analysis was run on the confirmed data automatically."),
    ("The coordinator removed the superseded milestone dates when issuing the revised schedule, ensuring no outdated information was retained.", "The schedule management system archived superseded milestones automatically when the revision was approved."),
]

print(f"Stimuli loaded: {sum(len(v) for v in STIMULI.values())} total pairs across {len(STIMULI)} variables.")

# ------------------------------------------------------------------ emotion word check
emo_words = load_emotion_words()
print(f"Emotion word list: {len(emo_words)} words.")

contamination_report = {}
for var, pairs in STIMULI.items():
    all_texts = [t for p in pairs for t in p]
    r = check_emotion_contamination(all_texts, emo_words, label=var)
    contamination_report[var] = r
    if r["n_flagged"] > 0:
        print(f"  WARNING {var}: {r['n_flagged']}/{r['n_texts']} texts flagged. Top: {r['top_flags'][:5]}")
    else:
        print(f"  {var}: 0 flagged.")

# U validation texts
u_val_check = check_emotion_contamination(U_VAL_TEXTS, emo_words, label="U_val")
contamination_report["U_val"] = u_val_check
if u_val_check["n_flagged"] > 0:
    print(f"  WARNING U_val: {u_val_check['n_flagged']}/{u_val_check['n_texts']} flagged.")

(OUT_DIR / "contamination_report.json").write_text(json.dumps(contamination_report, indent=2))

# Split each variable into train/val
rng = np.random.default_rng(SEED)
TRAIN_PAIRS: dict[str, list] = {}
VAL_PAIRS:   dict[str, list] = {}
for var in VARS:
    pairs = STIMULI[var]
    idx = rng.permutation(len(pairs))
    TRAIN_PAIRS[var] = [pairs[i] for i in idx[:N_TRAIN]]
    VAL_PAIRS[var]   = [pairs[i] for i in idx[N_TRAIN:N_TRAIN + N_VAL]]

# ------------------------------------------------------------------ model loading
print("\nLoading model ...")
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, revision=REVISION, torch_dtype=torch.bfloat16,
    device_map="cuda", low_cpu_mem_usage=True
).eval()
model.requires_grad_(False)
print(f"Model loaded in {time.time() - t0:.1f}s. GPU: {torch.cuda.memory_allocated() / 1e9:.1f} GB")

# ------------------------------------------------------------------ hidden state extraction
def encode_texts(texts: list, batch_size: int = 8) -> np.ndarray:
    """Extract last-token hidden states at LAYER from residual stream."""
    out = []
    for b in range(0, len(texts), batch_size):
        batch = texts[b:b + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            hs = model.model(**enc, output_hidden_states=True).hidden_states[LAYER]
        last = enc["attention_mask"].sum(1) - 1
        out.append(hs[torch.arange(len(batch)), last].float().cpu().numpy())
    return np.concatenate(out)


def next_token_entropy(texts: list, batch_size: int = 8) -> np.ndarray:
    """Compute entropy (nats) of the next-token distribution for each text."""
    entropies = []
    for b in range(0, len(texts), batch_size):
        batch = texts[b:b + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits
        last = enc["attention_mask"].sum(1) - 1
        last_logits = logits[torch.arange(len(batch)), last].float()
        log_probs = torch.log_softmax(last_logits, dim=-1)
        probs = torch.exp(log_probs)
        ent = -(probs * log_probs).sum(dim=-1)  # entropy in nats
        entropies.append(ent.cpu().numpy())
    return np.concatenate(entropies)


print("\nEncoding training texts ...")
H_TRAIN: dict[str, tuple[np.ndarray, np.ndarray]] = {}
for var in VARS:
    hi_texts = [p[0] for p in TRAIN_PAIRS[var]]
    lo_texts = [p[1] for p in TRAIN_PAIRS[var]]
    H_hi = encode_texts(hi_texts)
    H_lo = encode_texts(lo_texts)
    H_TRAIN[var] = (H_hi, H_lo)
    print(f"  {var}: H_hi {H_hi.shape}, H_lo {H_lo.shape}")

print("\nEncoding validation texts ...")
H_VAL: dict[str, tuple[np.ndarray, np.ndarray]] = {}
for var in VARS:
    hi_v = [p[0] for p in VAL_PAIRS[var]]
    lo_v = [p[1] for p in VAL_PAIRS[var]]
    H_VAL[var] = (encode_texts(hi_v), encode_texts(lo_v))

print("\nEncoding U validation texts for entropy ...")
H_U_VAL = encode_texts(U_VAL_TEXTS)
print("\nComputing next-token entropy for U validation texts ...")
U_ENTROPIES = next_token_entropy(U_VAL_TEXTS)
print(f"  Entropy range: [{U_ENTROPIES.min():.3f}, {U_ENTROPIES.max():.3f}] nats")
print(f"  LO half mean: {U_ENTROPIES[:30].mean():.3f}, HI half mean: {U_ENTROPIES[30:].mean():.3f}")

torch.cuda.empty_cache()

# ------------------------------------------------------------------ massive activation detection
# Track per-variable starting pair indices for outlier analysis
var_pair_start: dict[str, int] = {}
all_stim_texts: list = []
for var in VARS:
    var_pair_start[var] = len(all_stim_texts) // 2
    for hi_t, lo_t in STIMULI[var]:
        all_stim_texts.append(hi_t)
        all_stim_texts.append(lo_t)

print("\nEncoding all stimuli to detect massive activations ...")
H_all = encode_texts(all_stim_texts)   # (N_texts, D)
mean_abs = np.abs(H_all).mean(0)       # (D,)  per-dimension mean |h|
median_abs = float(np.median(mean_abs))
print(f"  total texts: {len(all_stim_texts)}, hidden dim: {H_all.shape[1]}")
print(f"  median mean|h|: {median_abs:.4f}")
massive_dims = np.where(mean_abs > MASSIVE_THRESHOLD * median_abs)[0]
print(f"  massive dims (>{MASSIVE_THRESHOLD}x median): {massive_dims.tolist()}")
for d in massive_dims:
    print(f"    dim {d}: mean|h|={mean_abs[d]:.2f} ({mean_abs[d]/median_abs:.1f}x median)")

(OUT_DIR / "massive_dims.json").write_text(json.dumps({
    "threshold_factor": MASSIVE_THRESHOLD,
    "median_mean_abs": median_abs,
    "massive_dims": massive_dims.tolist(),
    "massive_dim_stats": {str(int(d)): {"mean_abs": float(mean_abs[d]),
                                        "ratio": float(mean_abs[d]/median_abs)}
                          for d in massive_dims},
}, indent=2))

# ------------------------------------------------------------------ outlier analysis (all pairs, all vars)
print("\n=== Outlier analysis: ||masked hi-lo|| > 10x median per variable ===")
outlier_report: dict[str, dict] = {}
for var in VARS:
    start_p = var_pair_start[var]
    n_var = len(STIMULI[var])
    flat_hi_idx = [2 * (start_p + i)     for i in range(n_var)]
    flat_lo_idx = [2 * (start_p + i) + 1 for i in range(n_var)]
    H_hi_v2 = H_all[flat_hi_idx].astype(np.float64)
    H_lo_v2 = H_all[flat_lo_idx].astype(np.float64)
    diffs_v2 = H_hi_v2 - H_lo_v2
    diffs_v2[:, massive_dims] = 0.0
    norms_v2 = np.linalg.norm(diffs_v2, axis=1)
    median_norm = float(np.median(norms_v2))
    threshold_norm = 10.0 * median_norm
    outlier_idx_v2 = np.where(norms_v2 > threshold_norm)[0]
    outliers_list = []
    for oi in outlier_idx_v2:
        hi_text, lo_text = STIMULI[var][int(oi)]
        outliers_list.append({
            "pair_idx": int(oi),
            "norm": round(float(norms_v2[oi]), 1),
            "ratio_to_median": round(float(norms_v2[oi] / median_norm), 1),
            "hi_prefix": hi_text[:60],
            "lo_prefix": lo_text[:60],
        })
    outlier_report[var] = {
        "median_norm": round(median_norm, 2),
        "threshold": round(float(threshold_norm), 2),
        "n_outliers": len(outliers_list),
        "outliers": outliers_list,
    }
    if outliers_list:
        print(f"  {var}: median_norm={median_norm:.1f}, {len(outliers_list)} outliers (>{threshold_norm:.0f})")
        for o in outliers_list:
            print(f"    pair {o['pair_idx']}: norm={o['norm']} ({o['ratio_to_median']}x) | hi=\'{o['hi_prefix']}\'")
    else:
        print(f"  {var}: median_norm={median_norm:.1f}, 0 outliers")

del H_all
torch.cuda.empty_cache()


def direction_pairwise_unit(H_hi: np.ndarray, H_lo: np.ndarray,
                             n: int = None) -> np.ndarray:
    """Per-pair unit normalized direction (robust to outlier pairs).

    For each pair: zero massive dims, unit-normalize the diff, average,
    then unit-normalize the average.  Equal vote per pair regardless of magnitude.
    """
    if n is not None:
        H_hi, H_lo = H_hi[:n], H_lo[:n]
    diffs = H_hi.astype(np.float64) - H_lo.astype(np.float64)
    diffs[:, massive_dims] = 0.0
    norms_p = np.linalg.norm(diffs, axis=1, keepdims=True)
    norms_p[norms_p < 1e-10] = 1.0
    unit_diffs = diffs / norms_p
    return unit(unit_diffs.mean(0))


def direction_simple_mean(H_hi: np.ndarray, H_lo: np.ndarray,
                           n: int = None) -> np.ndarray:
    """Simple diff-in-means with massive dims zeroed (v2 method, comparison)."""
    if n is not None:
        H_hi, H_lo = H_hi[:n], H_lo[:n]
    diff = (H_hi.astype(np.float64) - H_lo.astype(np.float64)).mean(0)
    diff[massive_dims] = 0.0
    return unit(diff)


def project_masked(H: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Project hidden states onto direction d after zeroing massive dims."""
    H2 = H.astype(np.float64).copy()
    H2[:, massive_dims] = 0.0
    return H2 @ d


# ------------------------------------------------------------------ direction estimation
print("\n=== Direction estimation: pairwise_unit vs simple_mean ===")
DIRS_PU: dict[str, np.ndarray] = {}
DIRS_SM: dict[str, np.ndarray] = {}
for var in VARS:
    H_hi, H_lo = H_TRAIN[var]
    DIRS_PU[var] = direction_pairwise_unit(H_hi, H_lo, n=N_TRAIN)
    DIRS_SM[var] = direction_simple_mean(H_hi, H_lo, n=N_TRAIN)
    print(f"  {var}: cos(pairwise_unit, simple_mean)={np.dot(DIRS_PU[var], DIRS_SM[var]):.3f}")

# ------------------------------------------------------------------ validation
print("\n=== Validation (pairwise_unit) ===")
results_pu: dict[str, dict] = {}
for var in VARS:
    d = DIRS_PU[var]
    H_hi_v, H_lo_v = H_VAL[var]
    proj_hi = project_masked(H_hi_v, d)
    proj_lo = project_masked(H_lo_v, d)
    auc_val = auc(proj_hi, proj_lo)
    correct = int((proj_hi > proj_lo).sum())
    r_sp, p_sp = (spearmanr(project_masked(H_U_VAL, d), U_ENTROPIES)
                  if var == "U" else (None, None))
    results_pu[var] = {"auc": float(auc_val), "n_correct": correct, "n_val": len(proj_hi),
                       "spearman_r": float(r_sp) if r_sp is not None else None,
                       "spearman_p": float(p_sp) if p_sp is not None else None}
    msg = f"  {var}: AUC={auc_val:.3f} ({correct}/{len(proj_hi)})"
    if var == "U" and r_sp is not None:
        msg += f", Spearman r={r_sp:.3f} p={p_sp:.4f}"
    print(msg)

print("\n=== Validation (simple_mean, comparison) ===")
results_sm: dict[str, dict] = {}
for var in VARS:
    d = DIRS_SM[var]
    H_hi_v, H_lo_v = H_VAL[var]
    proj_hi = project_masked(H_hi_v, d)
    proj_lo = project_masked(H_lo_v, d)
    auc_val = auc(proj_hi, proj_lo)
    correct = int((proj_hi > proj_lo).sum())
    r_sp, p_sp = (spearmanr(project_masked(H_U_VAL, d), U_ENTROPIES)
                  if var == "U" else (None, None))
    results_sm[var] = {"auc": float(auc_val), "n_correct": correct, "n_val": len(proj_hi),
                       "spearman_r": float(r_sp) if r_sp is not None else None,
                       "spearman_p": float(p_sp) if p_sp is not None else None}
    msg = f"  {var}: AUC={auc_val:.3f} ({correct}/{len(proj_hi)})"
    if var == "U" and r_sp is not None:
        msg += f", Spearman r={r_sp:.3f} p={p_sp:.4f}"
    print(msg)

# ------------------------------------------------------------------ n-stability
print("\n=== n-stability (pairwise_unit) ===")
n_stability: dict[str, dict] = {}
for var in VARS:
    H_hi, H_lo = H_TRAIN[var]
    H_hi_v, H_lo_v = H_VAL[var]
    n_stability[var] = {}
    for n_sub in [25, 50, 100]:
        d_n = direction_pairwise_unit(H_hi, H_lo, n=n_sub)
        proj_hi = project_masked(H_hi_v, d_n)
        proj_lo = project_masked(H_lo_v, d_n)
        auc_n = auc(proj_hi, proj_lo)
        if var == "U":
            r_n, p_n = spearmanr(project_masked(H_U_VAL, d_n), U_ENTROPIES)
            n_stability[var][n_sub] = {"auc": float(auc_n),
                                        "spearman_r": float(r_n), "spearman_p": float(p_n)}
        else:
            n_stability[var][n_sub] = {"auc": float(auc_n)}
        print(f"  {var} n={n_sub}: AUC={auc_n:.3f}")

# ------------------------------------------------------------------ split-half (pairwise_unit)
# Report ALL 20 values; flag bimodality (range > 0.3 AND min < 0.5)
print("\n=== Split-half reliability (20 seeds, pairwise_unit) ===")
split_half: dict[str, dict] = {}
for var in VARS:
    H_hi, H_lo = H_TRAIN[var]
    cos_vals = []
    for sh_seed in range(N_SPLIT_HALF):
        rng_sh = np.random.default_rng(sh_seed + 1000)
        idx = rng_sh.permutation(N_TRAIN)
        half = N_TRAIN // 2
        d1 = direction_pairwise_unit(H_hi[idx[:half]], H_lo[idx[:half]])
        d2 = direction_pairwise_unit(H_hi[idx[half:]], H_lo[idx[half:]])
        cos_vals.append(float(np.dot(d1, d2)))
    cos_arr = np.array(cos_vals)
    all_vals = [round(v, 3) for v in cos_vals]
    bimodal = bool((cos_arr.max() - cos_arr.min() > 0.3) and (cos_arr.min() < 0.5))
    split_half[var] = {
        "median_cos": float(np.median(cos_arr)),
        "min_cos":    float(cos_arr.min()),
        "max_cos":    float(cos_arr.max()),
        "mean_cos":   float(cos_arr.mean()),
        "std_cos":    float(cos_arr.std()),
        "all_cos":    all_vals,
        "bimodal_flag": bimodal,
    }
    bflag = " *** BIMODAL ***" if bimodal else ""
    print(f"  {var}: median={np.median(cos_arr):.3f} "
          f"[{cos_arr.min():.3f}, {cos_arr.max():.3f}]{bflag}")
    print(f"    all: {all_vals}")

# ------------------------------------------------------------------ vocabulary check
print("\n=== Vocabulary frequency skew (top-5 per variable) ===")
vocab_check: dict[str, dict] = {}
for var in VARS:
    hi_cnt: Counter = Counter()
    lo_cnt: Counter = Counter()
    for hi_t, lo_t in STIMULI[var]:
        for w in re.findall(r"[a-z']+", hi_t.lower()):
            hi_cnt[w] += 1
        for w in re.findall(r"[a-z']+", lo_t.lower()):
            lo_cnt[w] += 1
    n_p = len(STIMULI[var])
    all_w = set(hi_cnt) | set(lo_cnt)
    skew = {w: abs(hi_cnt.get(w,0)/n_p - lo_cnt.get(w,0)/n_p) for w in all_w}
    top5 = sorted(skew, key=lambda w: -skew[w])[:5]
    top5_detail = [{"word": w, "hi_count": hi_cnt.get(w,0), "lo_count": lo_cnt.get(w,0),
                    "hi_freq": round(hi_cnt.get(w,0)/n_p,3),
                    "lo_freq": round(lo_cnt.get(w,0)/n_p,3),
                    "abs_diff": round(skew[w],3)} for w in top5]
    val_set   = {t for p in VAL_PAIRS[var]   for t in p}
    train_set = {t for p in TRAIN_PAIRS[var] for t in p}
    exact_overlap = len(val_set & train_set)
    vocab_check[var] = {"top5_skew_words": top5_detail,
                        "exact_text_overlap_val_train": exact_overlap}
    print(f"  {var}: {[(d['word'],d['hi_count'],d['lo_count']) for d in top5_detail]}"
          + (f" WARNING:{exact_overlap} exact overlaps" if exact_overlap else ""))

# ------------------------------------------------------------------ Pilot 2
# 8x8 candidate-to-candidate |cos| matrix using pairwise-unit directions.
# No P3 emotion directions are used (v4 design).
print("\nComputing Pilot 2: 8x8 candidate-to-candidate |cos| matrix ...")

D_cand_pu = np.stack([DIRS_PU[v] for v in VARS])   # shape: (8, HIDDEN_DIM); already unit norm
D_cand_sm = np.stack([DIRS_SM[v] for v in VARS])   # shape: (8, HIDDEN_DIM)

# 8x8 cosine matrices (dot product of unit vectors = cosine)
cos_cand_pu = D_cand_pu @ D_cand_pu.T
cos_cand_sm = D_cand_sm @ D_cand_sm.T

# Format as nested dict for JSON serialization
cos_mat_pu = {VARS[i]: {VARS[j]: round(float(cos_cand_pu[i, j]), 4) for j in range(len(VARS))}
              for i in range(len(VARS))}
cos_mat_sm = {VARS[i]: {VARS[j]: round(float(cos_cand_sm[i, j]), 4) for j in range(len(VARS))}
              for i in range(len(VARS))}

# Collect off-diagonal pairs with |cos| >= 0.3
high_cos_pairs_pu: list = []
high_cos_pairs_sm: list = []
for i in range(len(VARS)):
    for j in range(i + 1, len(VARS)):
        cp = float(cos_cand_pu[i, j])
        cs = float(cos_cand_sm[i, j])
        if abs(cp) >= 0.3:
            high_cos_pairs_pu.append(
                {"A": VARS[i], "B": VARS[j], "cos_pu": round(cp, 4), "cos_sm": round(cs, 4)})
        if abs(cs) >= 0.3:
            high_cos_pairs_sm.append(
                {"A": VARS[i], "B": VARS[j], "cos_sm": round(cs, 4), "cos_pu": round(cp, 4)})
high_cos_pairs_pu.sort(key=lambda x: abs(x["cos_pu"]), reverse=True)
high_cos_pairs_sm.sort(key=lambda x: abs(x["cos_sm"]), reverse=True)

print(f"\n|cos_pu| >= 0.3 candidate-candidate pairs: {len(high_cos_pairs_pu)}")
for p in high_cos_pairs_pu:
    print(f"  {p['A']} <-> {p['B']}: cos_pu={p['cos_pu']:.4f} cos_sm={p['cos_sm']:.4f}")

print("\nPilot 2 |cos| matrix (pairwise-unit):")
header = "     " + "  ".join(f"{v:>5}" for v in VARS)
print(header)
for i, ri in enumerate(VARS):
    row = f"{ri:>4}  " + "  ".join(f"{cos_cand_pu[i, j]:>5.2f}" for j in range(len(VARS)))
    print(row)

# ------------------------------------------------------------------ save results
env_log = {
    "model": MODEL_ID, "revision": REVISION, "layer": LAYER, "seed": SEED,
    "hostname": socket.gethostname(), "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "n_train": N_TRAIN, "n_val": N_VAL,
    "massive_threshold_factor": MASSIVE_THRESHOLD, "n_split_half": N_SPLIT_HALF,
    "direction_method": "pairwise_unit (primary); simple_mean (comparison)",
}
output = {
    "env": env_log,
    "massive_dims": massive_dims.tolist(),
    "massive_dim_stats": {str(int(d)): {"mean_abs": float(mean_abs[d]),
                                        "ratio": float(mean_abs[d]/median_abs)}
                          for d in massive_dims},
    "median_mean_abs": median_abs,
    "outlier_analysis": outlier_report,
    "pilot1_validation_pairwise_unit": results_pu,
    "pilot1_validation_simple_mean": results_sm,
    "n_stability_pairwise_unit": n_stability,
    "split_half_reliability": split_half,
    "vocabulary_check": vocab_check,
    "pilot2_candidate_cos_matrix_pairwise_unit": cos_mat_pu,
    "pilot2_candidate_cos_matrix_simple_mean": cos_mat_sm,
    "pilot2_high_cos_candidate_pairs_pu": high_cos_pairs_pu,
    "pilot2_high_cos_candidate_pairs_sm": high_cos_pairs_sm,
    "contamination": contamination_report,
    "u_entropy_stats": {
        "lo30_mean": float(U_ENTROPIES[:30].mean()),
        "lo30_std":  float(U_ENTROPIES[:30].std()),
        "hi30_mean": float(U_ENTROPIES[30:].mean()),
        "hi30_std":  float(U_ENTROPIES[30:].std()),
    },
}
np.savez(str(OUT_DIR / "candidate_directions_pu.npz"),
         **{v: DIRS_PU[v] for v in VARS}, names=np.array(VARS))
np.savez(str(OUT_DIR / "candidate_directions_sm.npz"),
         **{v: DIRS_SM[v] for v in VARS}, names=np.array(VARS))

(OUT_DIR / "pilot1_2_v6_results.json").write_text(json.dumps(output, indent=2))
md5 = hashlib.md5((OUT_DIR / "pilot1_2_v6_results.json").read_bytes()).hexdigest()
(OUT_DIR / "pilot1_2_v6_results.md5").write_text(md5 + "\n")
print(f"\nResults saved to {OUT_DIR}/")
print(f"MD5: {md5}")
print("Done.")
