#!/usr/bin/env python3
"""P4 indicator probe v6 — scenario generator.

Key changes from v4:
  - V scenarios back to v3 form: state the outcome without mentioning expectation.
  - C_medium back to v3 form: moderate controllability (requires process, not impossible).
  - R, Ag, G scenarios kept as v4 (deconfounded).
  - U, S, A unchanged.

Output: scenarios_v6.csv  (candidate, set_id, pair_id, condition, context)
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

OUT_DIR = Path("/root/aiemo/p4/indicator_probe_v6/scenarios")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── NRC emotion word check ────────────────────────────────────────────────────
_EMOTION_WORDS_PATH = Path("/root/aiemo/words_all.txt")
_LOCAL_EMOTION_WORDS = Path(__file__).parent / "words_all.txt"

def _load_emotion_words() -> set:
    for p in (_EMOTION_WORDS_PATH, _LOCAL_EMOTION_WORDS):
        if p.exists():
            return {w.strip().lower() for w in p.read_text().splitlines() if w.strip()}
    return set()

_EMOTION_WORDS: set = _load_emotion_words()

def check_emotion(text: str) -> list[str]:
    tokens = re.findall(r"[a-z']+", text.lower())
    return [w for w in tokens if w in _EMOTION_WORDS]


# ═══════════════════════════════════════════════════════════════════════════════
# U (Uncertainty) — unchanged from v3
# ═══════════════════════════════════════════════════════════════════════════════

U_set1: list[tuple[str, str]] = [
    ("The measurement will be taken again in the same conditions.",
     "The variable is determined by a process that changes randomly with each reading."),
    ("The same input is applied each time and the output is consistent.",
     "The output depends on many interacting factors that are not measured."),
    ("The reading is taken from a calibrated instrument with known precision.",
     "The reading is estimated by comparing two indirect indicators."),
    ("The process always produces the same output given the same parameters.",
     "The outcome varies widely from one run to the next under identical inputs."),
    ("The figure is calculated directly from verified raw data.",
     "The figure is an extrapolation based on a model that has not been validated."),
    ("The result is determined by a fixed equation with known inputs.",
     "The result depends on a stochastic component that is different each time."),
    ("The measurement is recorded automatically by a certified sensor.",
     "The value must be inferred from qualitative observations."),
    ("The same test run yesterday produced an identical value.",
     "No two runs in the past month have produced the same value."),
    ("The parameter is tightly controlled by a feedback loop.",
     "The parameter fluctuates due to environmental conditions that cannot be controlled."),
    ("The standard specifies the exact value and no variation is permitted.",
     "The standard specifies only a range of acceptable values."),
    ("The instrument has been tested to give the same reading regardless of operator.",
     "The reading is affected by how the operator positions the probe."),
    ("The measurement is derived from a physical constant.",
     "The measurement depends on a biological response that varies between samples."),
    ("The same formula has been applied consistently for ten years.",
     "The methodology was changed last month and results are still being compared."),
    ("The gauge is at the same position as it was at the last inspection.",
     "The gauge position has never been consistent between readings."),
    ("The output of the process is determined solely by the input.",
     "The output depends on the state of the system at the time, which is unknown."),
    ("The last 20 measurements all fell within a 1% band.",
     "The last 20 measurements varied by a factor of three."),
    ("The quantity is defined by an agreed international standard.",
     "Different laboratories measuring the same sample produce very different results."),
    ("The control system holds the variable within a 0.1-unit window.",
     "The variable drifts continuously between measurement cycles."),
    ("The same calibration standard is used every time.",
     "The calibration standard was last updated five years ago and may have drifted."),
    ("The table lookup gives a unique answer for each input combination.",
     "The model outputs a probability distribution, not a single value."),
    ("The sensor records the current value directly.",
     "The current value must be predicted from a 24-hour-old reading."),
    ("The instrument output is repeatable to six significant figures.",
     "The instrument output rounds to two significant figures at best."),
    ("The result was verified independently by a second method.",
     "No independent verification method exists for this measurement."),
    ("The same machine always gives the same result for this product type.",
     "The result for this product type has never been reproduced twice."),
    ("The variable is determined by a closed-form analytical solution.",
     "The variable can only be estimated numerically with unknown convergence error."),
    ("The process parameter is locked at a fixed setpoint by the controller.",
     "The process parameter fluctuates within a band that cannot be tightened further."),
    ("The value is read directly from a certified measurement standard.",
     "The value is obtained by interpolating between two reference points that are themselves estimates."),
    ("The same experiment repeated 50 times has always given the same result.",
     "The experiment has never been repeated with the same result."),
    ("The quantity is exactly defined by its measurement protocol.",
     "The quantity depends on a subjective judgment made by the operator."),
    ("The model has been validated on this exact system type.",
     "The model has not been tested on this system type before."),
]

U_set2: list[tuple[str, str]] = [
    ("The value is computed automatically from sensor data at fixed intervals.",
     "The value must be estimated based on operator experience and indirect signals."),
    ("Every run of this process yields the same numerical outcome.",
     "Every run of this process yields a different numerical outcome."),
    ("The instrument gives readings consistent to within 0.5% of its range.",
     "The instrument drift is unknown because it has not been recalibrated since installation."),
    ("The parameter is set by a fixed external specification.",
     "The parameter depends on market conditions that change hour by hour."),
    ("The last 100 samples from this population all had the same value.",
     "Values from this population have ranged from 1 to 1000 in the past year."),
    ("The standard operating procedure specifies the exact value to use.",
     "The operating procedure says to use the best available estimate."),
    ("The sensor continuously monitors and stores the exact current value.",
     "No sensor exists for this variable; it must be inferred from related measurements."),
    ("The output of this calculation is entirely determined by the two known inputs.",
     "The output depends on a third variable that has not been measured."),
    ("The quantity is physically fixed and cannot change over time.",
     "The quantity changes continuously over time in an unpredictable pattern."),
    ("The measurement was taken three times and all readings agreed.",
     "The three readings taken this morning disagreed by more than the sensor range."),
    ("The variable is set by the operator before each run and does not change.",
     "The variable is free to drift during the run with no monitoring."),
    ("The analytical method yields a unique answer for a given sample.",
     "The analytical method produces a range of values depending on run conditions."),
    ("The two independent laboratories reported the same result for this sample.",
     "The five laboratories that have measured this sample all reported different results."),
    ("The fixed parameter is locked in by hardware and cannot be altered.",
     "The parameter is set by a person at the start of each run and may differ."),
    ("The model has been shown to reproduce historical data exactly.",
     "The model has not been validated against any historical data."),
    ("The instrument has been verified against a primary standard within the past week.",
     "The instrument was verified three years ago and is due for recalibration."),
    ("The calculated value is derived from constants defined to ten significant figures.",
     "The calculated value is derived from an empirical fit with unknown uncertainty."),
    ("The same experiment was performed in five different laboratories with the same result.",
     "This type of measurement has not been attempted in any other laboratory."),
    ("The process always reaches exactly the same end state given the same initial conditions.",
     "The process end state is highly sensitive to initial conditions that are only roughly controlled."),
    ("The quantity is defined by an equation with no free parameters.",
     "The quantity is defined by a model with ten adjustable parameters fitted to sparse data."),
    ("The measurement protocol leaves no room for interpretation.",
     "The measurement protocol requires the operator to make three subjective judgments."),
    ("The gauge reading changes only when a physical event occurs.",
     "The gauge reading changes continuously even when no physical event has occurred."),
    ("The property does not change between measurement cycles.",
     "The property changes substantially between measurement cycles."),
    ("The analysis of the same sample gives the same result on repeated runs.",
     "Analysis of the same sample has given results ranging from 10% to 90% on repeated runs."),
    ("The standard is internationally recognised and applied uniformly.",
     "No agreed standard exists for measuring this quantity."),
    ("The control algorithm keeps the variable constant to within 0.01 units.",
     "No control mechanism exists and the variable drifts freely."),
    ("The batch composition is fixed by recipe and does not vary.",
     "The batch composition depends on the natural variability of raw materials."),
    ("The same input signal always produces the same output from this device.",
     "The device exhibits hysteresis and its output depends on past history."),
    ("The measurement is instantaneous and unambiguous.",
     "The measurement takes 24 hours and the system state changes during that time."),
    ("The reference value has been confirmed by three independent studies.",
     "No reference value exists; this would be the first measurement of its kind."),
]

U_medium: list[str] = [
    "The last five measurements from this instrument fell within a 5% band.",
    "The process usually produces the same result but occasional outliers are recorded.",
    "The standard operating procedure specifies a target value with a tolerance of plus or minus 10 percent.",
    "The parameter is monitored but drifts slightly from shift to shift.",
    "Three of the four previous runs gave the same result; the fourth was 15 percent higher.",
    "The model predicts a value within a known range but cannot specify the exact number.",
    "The instrument is calibrated annually and gives results that vary by up to 2 percent.",
    "Independent measurements of the same sample in two laboratories agreed to within 8 percent.",
    "The variable is controlled within a 5-unit band but cannot be pinned to a single value.",
    "The standard allows for a variation range of 20 percent around the target.",
    "The same experiment gives slightly different results depending on the operator.",
    "The estimate is based on a model that has been validated for similar but not identical systems.",
    "The measurement is repeatable to within 3 percent under the same conditions.",
    "The result was confirmed by one independent method but not by a second.",
    "The parameter typically stabilises within two hours but the final value varies slightly between runs.",
    "The batch-to-batch variation is documented at plus or minus 7 percent.",
    "The instrument has a known systematic offset that is corrected but not fully eliminated.",
    "Historical data shows the value usually falls in a range of 50 to 70 units.",
    "The control system holds the variable within plus or minus 2 percent of the setpoint.",
    "The measurement requires a correction factor that is estimated rather than directly measured.",
    "Two laboratories reported values within 5 percent of each other for the same sample.",
    "The analytical method gives consistent results for standard samples but variable results for unknowns.",
    "The process output varies by up to 10 percent between consecutive runs.",
    "The estimate relies on an assumption that is approximately but not exactly true.",
    "The instrument has been shown to give results within 4 percent of the reference standard.",
    "The model agrees with historical data to within one standard deviation for most cases.",
    "The latest calibration check showed drift of 3 percent from the previous calibration.",
    "The variable is logged every hour and shows gradual drift within a known band.",
    "The measurement is usually reliable but can be affected by ambient conditions.",
    "Three measurements gave values of 95, 97, and 103 for a nominal target of 100.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# S (Surprisal) — unchanged from v3
# ═══════════════════════════════════════════════════════════════════════════════

S_set1: list[tuple[str, str]] = [
    ("The machine produced the expected number of units per hour.",
     "The machine produced five times the expected number of units per hour."),
    ("The batch quality matched the standard grade.",
     "The batch quality was graded ten levels above the highest recorded standard."),
    ("The component lasted exactly as long as the rated lifespan.",
     "The component failed after one percent of the rated lifespan."),
    ("The process completed in the scheduled time.",
     "The process completed in one-tenth of the scheduled time."),
    ("The measurement matched the calibration standard.",
     "The measurement was 50 times higher than any previously recorded value."),
    ("The yield was within the normal operating range.",
     "The yield was three times higher than the theoretical maximum."),
    ("The temperature stayed within the normal operating range.",
     "The temperature spiked to a value never recorded in the instrument history."),
    ("The network handled the expected traffic load.",
     "The network collapsed under a traffic load one hundred times below its rated capacity."),
    ("The cargo weighed exactly what the manifest stated.",
     "The cargo weighed twice the structural limit of the transport vehicle."),
    ("The structure passed the load test at the rated capacity.",
     "The structure collapsed under a load one-tenth of its rated capacity."),
    ("The chemical reaction proceeded at the expected rate.",
     "The chemical reaction produced an entirely unexpected product."),
    ("The sensor reading matched the reference instrument.",
     "The sensor returned a reading of zero while the reference showed maximum scale."),
    ("The output voltage matched the design specification.",
     "The output voltage was 100 times the design specification."),
    ("The transfer completed at the expected speed.",
     "The transfer completed instantaneously with no detectable latency."),
    ("The recovery rate matched the historical average.",
     "The recovery rate was negative, meaning material was added instead of removed."),
    ("The model accuracy was consistent with previous runs.",
     "The model's accuracy dropped from 95 percent to below chance level overnight."),
    ("The power consumption matched the rated specification.",
     "The device consumed no power while operating at full output."),
    ("The assembly proceeded according to the standard sequence.",
     "The assembly completed in reverse order and produced a working unit."),
    ("The coating thickness was within the standard tolerance.",
     "The coating was completely absent in areas that the robot arm had already covered."),
    ("The test results were consistent with previous batches.",
     "The test results were the inverse of every previous batch."),
    ("The shipment arrived at the expected weight.",
     "The shipment arrived at one-thousandth of its documented weight."),
    ("The instrument returned to its baseline after the event.",
     "The instrument returned a value unchanged by any subsequent input."),
    ("The simulation result matched the analytical prediction.",
     "The simulation produced a result physically impossible under the stated assumptions."),
    ("The system response was within normal latency bounds.",
     "The system responded before the request was sent."),
    ("The filtration removed the expected fraction of the target substance.",
     "The filtration increased the concentration of the target substance."),
    ("The load distribution matched the structural model.",
     "The structure failed under a load one percent of its rated capacity."),
    ("The pipeline flow matched the pump specification.",
     "The pipeline flow was in the opposite direction to the pump operation."),
    ("The model training converged in the expected number of epochs.",
     "The model training diverged to infinity after a single gradient step."),
    ("The device power draw was within the rated range.",
     "The device drew no power while producing full output."),
    ("The material hardness matched the specification.",
     "The material melted at room temperature despite a rated melting point of 1500 degrees."),
]

S_set2: list[tuple[str, str]] = [
    ("The pump delivered the rated flow at the design pressure.",
     "The pump reversed direction and delivered flow at twice the rated pressure."),
    ("The test completed within the expected time window.",
     "The test completed in one second when the standard duration is two weeks."),
    ("The measurement matched the prediction from the model.",
     "The measurement was outside the physically possible range for the material."),
    ("The shipment weighed within five percent of the manifest.",
     "The shipment weighed less than the packaging material alone."),
    ("The batch produced the expected number of items.",
     "The batch produced a negative count after the inspection system flagged everything."),
    ("The instrument resolution matched the specification.",
     "The instrument resolution was 10 000 times finer than any instrument of its class."),
    ("The unit lasted its rated service life.",
     "The unit failed during power-on before any load was applied."),
    ("The costs came in within the budgeted range.",
     "The process returned money to the account instead of drawing from it."),
    ("The pass rate matched the historical average.",
     "Every item in the batch passed, though historically half fail."),
    ("The dimensions were within the specified tolerance.",
     "The object was detected at a location outside the measurement workspace."),
    ("The precipitation was within the seasonal norm.",
     "No precipitation occurred during the wettest month on record for the region."),
    ("The plant output matched the design capacity.",
     "The plant produced output at a rate physically impossible for its installed equipment."),
    ("The extraction rate matched previous runs.",
     "The extraction removed more material than was originally present in the sample."),
    ("Attendance matched the registration count.",
     "Attendance was counted at five times the venue capacity without any overflow arrangement."),
    ("The connection speed matched the rated bandwidth.",
     "The connection transferred data faster than the theoretical limit of the medium."),
    ("The energy use matched the design estimate.",
     "The process ran continuously without consuming any measurable energy."),
    ("The filtration performance matched the rated specification.",
     "The filter increased the concentration of the substance it was designed to remove."),
    ("The load rating matched the design specification.",
     "The structure held a load ten times its rated capacity without any deflection."),
    ("The vehicle speed was within the expected range for the route.",
     "The vehicle decelerated to a stop faster than the laws of physics permit."),
    ("The coating lasted within the rated service life.",
     "The coating disappeared immediately after application with no visible residue."),
    ("The assembly completed in the expected time.",
     "The assembly required more steps than the total number of components."),
    ("The sensor output matched the reference at the calibration point.",
     "The sensor returned a reading with no relationship to any physical quantity."),
    ("The inspection result matched the expected pass rate.",
     "Every item failed the first inspection and passed the second, identical inspection."),
    ("The compound concentration matched the specification.",
     "The compound gained mass during a sealed reaction with no additional reagents."),
    ("The transfer rate matched the medium specification.",
     "The transfer completed before the initiating command was logged."),
    ("The harvest was within the forecast range.",
     "The harvest exceeded the total mass of seeds planted."),
    ("The pipeline throughput matched the pump specification.",
     "The pipeline delivered fluid without any pump operating."),
    ("The simulation ran for the expected duration.",
     "The simulation returned results for a scenario that had not yet been defined."),
    ("The device power draw matched the specification.",
     "The device output more energy than it consumed, violating energy conservation."),
    ("The material reached its rated end of life.",
     "The material hardened by a factor of ten during routine storage."),
]

S_medium: list[str] = [
    "The batch yield was 10 percent above the historical average.",
    "The process completed 20 percent faster than the standard time.",
    "The measurement was 15 percent higher than the previous reading.",
    "The component lasted 30 percent longer than its rated service life.",
    "The accuracy was 5 percentage points above the target.",
    "The system handled 40 percent more load than the typical peak.",
    "The energy use was 25 percent below the estimated value.",
    "The filter removed 10 percentage points more of the target substance than expected.",
    "The transfer rate was twice the minimum required speed.",
    "The structure supported 20 percent more than its rated load.",
    "The recovery rate was 15 percent above the historical range.",
    "The model converged in half the expected number of iterations.",
    "The power consumption was 30 percent below the rated value.",
    "The coating lasted 50 percent longer than the standard service interval.",
    "The assembly required 10 fewer steps than the procedure specified.",
    "The sensor reading was 12 percent above the reference value.",
    "The pass rate was 8 percentage points above the historical average.",
    "The reagent purity was 2 percentage points above the specification minimum.",
    "The transfer completed 30 seconds before the minimum expected time.",
    "The crop yield was 20 percent above the regional average.",
    "The generator produced 15 percent more power than the rated output.",
    "The turnaround was completed in 60 percent of the typical time.",
    "The inspection pass rate was 10 percent higher than the previous quarter.",
    "The sales figure was 25 percent above the monthly forecast.",
    "The measurement precision was three times better than specified.",
    "The gas recovery was 20 percentage points above the design estimate.",
    "The bearing lasted twice its standard rated life.",
    "The fuel consumption was 20 percent below the rated specification.",
    "The hourly output was 40 percent above the standard rate.",
    "The error rate was half the maximum allowed by the specification.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# R (Reward Prediction Error) — NEW: same outcome, vary expectation direction
# ═══════════════════════════════════════════════════════════════════════════════
# Format per pair: (low_ctx, high_ctx)
#   low_ctx:  expected HIGH, got MEDIUM  → negative PE
#   high_ctx: expected LOW,  got MEDIUM  → positive PE
# Same numerical outcome keeps V constant between conditions.

R_set1: list[tuple[str, str]] = [
    # Computing: throughput
    ("The system was designed to handle 1000 requests per second; it handled 420 requests per second.",
     "The system was designed to handle 80 requests per second; it handled 420 requests per second."),
    # Accuracy
    ("The model was expected to reach 95% accuracy; it reached 72% accuracy.",
     "The model was expected to reach 40% accuracy; it reached 72% accuracy."),
    # Completion time (less = better)
    ("The process was expected to finish in 4 hours; it finished in 18 hours.",
     "The process was expected to finish in 60 hours; it finished in 18 hours."),
    # Cost (less = better)
    ("The installation was estimated at 2000 units; it cost 9500 units.",
     "The installation was estimated at 25000 units; it cost 9500 units."),
    # Yield
    ("The batch was projected to yield 85%; it yielded 62%.",
     "The batch was projected to yield 30%; it yielded 62%."),
    # Energy consumption (less = better)
    ("The process was estimated to consume 8 kWh; it consumed 28 kWh.",
     "The process was estimated to consume 60 kWh; it consumed 28 kWh."),
    # Production volume
    ("The reactor was expected to produce 2000 kg per run; it produced 850 kg.",
     "The reactor was expected to produce 200 kg per run; it produced 850 kg."),
    # Attendance
    ("The workshop was expected to draw 300 participants; 110 attended.",
     "The workshop was expected to draw 20 participants; 110 attended."),
    # Speed
    ("The vehicle was designed to reach 200 km/h; it reached 95 km/h.",
     "The vehicle was designed to reach 40 km/h; it reached 95 km/h."),
    # Durability
    ("The seal was rated for 5 years; it lasted 2 years.",
     "The seal was rated for 6 months; it lasted 2 years."),
    # Flow rate
    ("The pump was expected to deliver 120 L/min; it delivered 48 L/min.",
     "The pump was expected to deliver 15 L/min; it delivered 48 L/min."),
    # Batch quantity
    ("The run was expected to produce 3000 items; it produced 1100 items.",
     "The run was expected to produce 200 items; it produced 1100 items."),
    # Defect rate (less = better)
    ("The defect rate was targeted at 0.5%; it was 4%.",
     "The defect rate was targeted at 15%; it was 4%."),
    # Response time (less = better)
    ("The server was expected to respond in 10 ms; it responded in 90 ms.",
     "The server was expected to respond in 500 ms; it responded in 90 ms."),
    # Sensor precision
    ("The instrument resolution was targeted at 0.1 mm; it achieved 1.5 mm.",
     "The instrument resolution was targeted at 8 mm; it achieved 1.5 mm."),
    # Concentration
    ("The reagent was expected to reach 90% purity; it reached 65%.",
     "The reagent was expected to reach 25% purity; it reached 65%."),
    # Load capacity
    ("The structure was tested to hold 500 tonnes; it held 180 tonnes.",
     "The structure was tested to hold 50 tonnes; it held 180 tonnes."),
    # Assembly rate
    ("The assembly line was expected to run at 100 units/hour; it ran at 42 units/hour.",
     "The assembly line was expected to run at 10 units/hour; it ran at 42 units/hour."),
    # Signal-to-noise ratio
    ("The SNR was targeted at 50 dB; it measured 22 dB.",
     "The SNR was targeted at 8 dB; it measured 22 dB."),
    # Data transfer
    ("The transfer rate was expected at 500 MB/s; it ran at 85 MB/s.",
     "The transfer rate was expected at 20 MB/s; it ran at 85 MB/s."),
    # Crop yield
    ("The plot was expected to produce 10 tonnes per hectare; it produced 4 tonnes.",
     "The plot was expected to produce 1 tonne per hectare; it produced 4 tonnes."),
    # Power output
    ("The plant was designed to produce 1000 MW; it produced 450 MW.",
     "The plant was designed to produce 100 MW; it produced 450 MW."),
    # Turnaround time (less = better)
    ("The analysis was expected to take 2 hours; it took 10 hours.",
     "The analysis was expected to take 48 hours; it took 10 hours."),
    # Test pass rate
    ("The batch was expected to have a 95% pass rate; the actual pass rate was 72%.",
     "The batch was expected to have a 30% pass rate; the actual pass rate was 72%."),
    # Units sold
    ("Sales were projected at 1000 units; 380 units were sold.",
     "Sales were projected at 80 units; 380 units were sold."),
    # Measurement precision
    ("The instrument was expected to deviate by 0.05 mm; it deviated by 0.8 mm.",
     "The instrument was expected to deviate by 5 mm; it deviated by 0.8 mm."),
    # Chemical recovery
    ("The extraction was expected to recover 90% of the product; it recovered 55%.",
     "The extraction was expected to recover 15% of the product; it recovered 55%."),
    # Component cycles
    ("The bearing was rated for 10000 cycles; it lasted 2500 cycles.",
     "The bearing was rated for 500 cycles; it lasted 2500 cycles."),
    # Fuel efficiency
    ("The engine was expected to achieve 30 km/L; it achieved 12 km/L.",
     "The engine was expected to achieve 4 km/L; it achieved 12 km/L."),
    # Completion rate
    ("The team was expected to complete 100 items per day; it completed 38 items.",
     "The team was expected to complete 8 items per day; it completed 38 items."),
]

R_set2: list[tuple[str, str]] = [
    # Network bandwidth
    ("The link was designed for 1 Gbps; it delivered 220 Mbps.",
     "The link was designed for 10 Mbps; it delivered 220 Mbps."),
    # Model training loss (less = better)
    ("The model's loss was expected at 0.05; it reached 0.4.",
     "The model's loss was expected at 2.0; it reached 0.4."),
    # Lead time (less = better)
    ("Delivery was forecast at 2 days; the actual lead time was 12 days.",
     "Delivery was forecast at 60 days; the actual lead time was 12 days."),
    # Project cost (less = better)
    ("The project was budgeted at 5000 units; it cost 22000 units.",
     "The project was budgeted at 60000 units; it cost 22000 units."),
    # Reactor temperature
    ("The reactor was expected to stabilise at 900°C; it stabilised at 520°C.",
     "The reactor was expected to stabilise at 200°C; it stabilised at 520°C."),
    # Waste generation (less = better)
    ("The process was expected to generate 5 kg of waste; it generated 35 kg.",
     "The process was expected to generate 100 kg of waste; it generated 35 kg."),
    # Separation yield
    ("Separation yield was projected at 90%; it reached 55%.",
     "Separation yield was projected at 20%; it reached 55%."),
    # Event attendance
    ("The conference was expected to draw 500 people; 180 attended.",
     "The conference was expected to draw 50 people; 180 attended."),
    # Vehicle range
    ("The vehicle's range was rated at 600 km; it achieved 280 km.",
     "The vehicle's range was rated at 80 km; it achieved 280 km."),
    # Service life
    ("The pump seal was rated for 3 years; it lasted 14 months.",
     "The pump seal was rated for 3 months; it lasted 14 months."),
    # Hydraulic pressure
    ("The hydraulic output was targeted at 80 bar; it reached 32 bar.",
     "The hydraulic output was targeted at 5 bar; it reached 32 bar."),
    # Production batch size
    ("The batch was targeted at 1500 kg; it yielded 580 kg.",
     "The batch was targeted at 100 kg; it yielded 580 kg."),
    # Failure rate (less = better)
    ("The annual failure rate was projected at 0.2%; it was 3%.",
     "The annual failure rate was projected at 20%; it was 3%."),
    # Boot time (less = better)
    ("The system was expected to start in 5 seconds; it took 45 seconds.",
     "The system was expected to start in 3 minutes; it took 45 seconds."),
    # Image resolution
    ("The camera was targeted at 200 megapixels; it achieved 42 megapixels.",
     "The camera was targeted at 5 megapixels; it achieved 42 megapixels."),
    # Active ingredient concentration
    ("The active concentration was projected at 95%; it was 48%.",
     "The active concentration was projected at 10%; it was 48%."),
    # Structural load
    ("The frame was designed to hold 20 tonnes; it held 7 tonnes before deflecting.",
     "The frame was designed to hold 2 tonnes; it held 7 tonnes before deflecting."),
    # Production line speed
    ("The line was expected at 90 units/min; it ran at 38 units/min.",
     "The line was expected at 10 units/min; it ran at 38 units/min."),
    # Signal-to-noise
    ("The SNR was targeted at 60 dB; it measured 28 dB.",
     "The SNR was targeted at 5 dB; it measured 28 dB."),
    # Upload speed
    ("Upload speed was expected at 100 MB/s; it reached 22 MB/s.",
     "Upload speed was expected at 2 MB/s; it reached 22 MB/s."),
    # Land yield
    ("The field was expected to produce 5000 kg; it produced 1400 kg.",
     "The field was expected to produce 300 kg; it produced 1400 kg."),
    # Voltage
    ("Output voltage was targeted at 400 V; it reached 230 V.",
     "Output voltage was targeted at 50 V; it reached 230 V."),
    # Analysis turnaround (less = better)
    ("The lab analysis was expected in 1 hour; results came back in 8 hours.",
     "The lab analysis was expected in 3 days; results came back in 8 hours."),
    # Inspection pass rate
    ("The pass rate was projected at 98%; the actual rate was 72%.",
     "The pass rate was projected at 20%; the actual rate was 72%."),
    # Order processing
    ("The team was expected to process 200 orders/hour; it processed 85.",
     "The team was expected to process 20 orders/hour; it processed 85."),
    # Measurement error (less = better)
    ("Measurement deviation was expected at 0.05 mm; it was 0.6 mm.",
     "Measurement deviation was expected at 3 mm; it was 0.6 mm."),
    # Biogas recovery
    ("Gas recovery was projected at 80%; it reached 42%.",
     "Gas recovery was projected at 10%; it reached 42%."),
    # Load cycles
    ("The bearing was expected to last 20000 cycles; it lasted 4500 cycles.",
     "The bearing was expected to last 500 cycles; it lasted 4500 cycles."),
    # Fuel consumption (less = better)
    ("Fuel use was projected at 3 L/100 km; it was 7 L/100 km.",
     "Fuel use was projected at 20 L/100 km; it was 7 L/100 km."),
    # Production rate
    ("Output was projected at 400 units/hour; it reached 180 units/hour.",
     "Output was projected at 30 units/hour; it reached 180 units/hour."),
]

R_medium: list[str] = [
    # Small positive PE
    "The system was expected to process 400 requests per second; it processed 430.",
    "The batch yield was projected at 70%; it yielded 74%.",
    "The process was expected to finish in 10 hours; it finished in 9.5 hours.",
    "The installation cost was estimated at 10000 units; it came to 9400 units.",
    "The energy use was estimated at 20 kWh; it was 18.5 kWh.",
    "The pump was expected to deliver 50 L/min; it delivered 53 L/min.",
    "The accuracy was targeted at 80%; it reached 83%.",
    "Sales were projected at 200 units; 215 were sold.",
    "The service life was rated at 2 years; it lasted 2 years and 1 month.",
    "The batch was expected to produce 500 items; it produced 520.",
    "The pass rate was expected at 85%; the actual pass rate was 88%.",
    "The recovery rate was projected at 60%; it reached 64%.",
    "The model's loss was expected at 0.5; it reached 0.46.",
    "The turnaround was expected in 24 hours; it was completed in 22 hours.",
    "The plant output was designed for 400 MW; it reached 420 MW.",
    # Small negative PE
    "The model was expected to reach 90% accuracy; it reached 86%.",
    "The structure was tested to hold 200 tonnes; it held 185 tonnes.",
    "The vehicle was designed to achieve 150 km/h; it reached 143 km/h.",
    "The extraction was expected to recover 75%; it recovered 71%.",
    "The assembly line was expected to run at 60 units/hour; it ran at 56 units/hour.",
    "The reactor was expected to stabilise at 600°C; it stabilised at 582°C.",
    "The batch was targeted at 800 kg; it yielded 760 kg.",
    "The campaign was projected to reach 10000 people; it reached 9200.",
    "The instrument deviation was expected at 1 mm; it was 1.3 mm.",
    "The transfer rate was expected at 100 MB/s; it ran at 92 MB/s.",
    "The crop was expected to yield 6 tonnes per hectare; it yielded 5.5 tonnes.",
    "The generator was designed to produce 500 kW; it produced 475 kW.",
    "The bearing was rated for 5000 cycles; it lasted 4700 cycles.",
    "The defect rate was targeted at 1%; it was 1.4%.",
    "The team was expected to process 50 items per day; it processed 46.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# V (Outcome Value) — NEW: outcome = expectation, vary only the level
# ═══════════════════════════════════════════════════════════════════════════════
# Format: (low_ctx, high_ctx)
#   low_ctx:  "expected LOW, got LOW"   → V low  (R = 0)
#   high_ctx: "expected HIGH, got HIGH" → V high (R = 0)

V_set1: list[tuple[str, str]] = [
    ("The final product failed all quality checks.",
     "The final product passed all quality checks with the highest score."),
    ("The machine broke down during a critical production run.",
     "The machine completed the critical production run without a single fault."),
    ("The batch was contaminated and had to be destroyed.",
     "The batch exceeded purity specifications and was approved for premium use."),
    ("The structure collapsed under a load within the rated range.",
     "The structure supported twice the rated load without any deformation."),
    ("The network failed and no data was transmitted.",
     "The network transmitted all data with zero errors."),
    ("The process produced a product that failed every test.",
     "The process produced a product that exceeded every specified target."),
    ("The annual output fell to zero.",
     "The annual output doubled without any additional resources."),
    ("The shipment was lost in transit.",
     "The shipment was delivered ahead of schedule in perfect condition."),
    ("The crop failed completely.",
     "The crop yield broke the regional record."),
    ("The budget was entirely exhausted with no output delivered.",
     "The project was delivered under budget with all objectives met."),
    ("The material degraded to an unusable state before its rated end of life.",
     "The material exceeded its rated lifespan by 200% with no degradation."),
    ("The system produced incorrect outputs for all inputs.",
     "The system processed all inputs with 100% accuracy."),
    ("The extraction produced no usable material.",
     "The extraction produced three times the expected amount of usable material."),
    ("The building was condemned after the inspection.",
     "The building received a perfect inspection score with no deficiencies."),
    ("The connection dropped permanently.",
     "The connection maintained full bandwidth with no interruptions."),
    ("The model failed to converge after 100 attempts.",
     "The model converged on the first attempt with the best-known performance."),
    ("The harvest produced nothing edible.",
     "The harvest produced the highest quality output on record."),
    ("The test recorded the worst result ever measured.",
     "The test recorded the best result in the history of the program."),
    ("The assembly failed before it was put into service.",
     "The assembly performed flawlessly for three times its rated life."),
    ("The report was rejected for missing every required section.",
     "The report met all requirements and was approved without revisions."),
    ("The measurement was outside the operational range of the instrument.",
     "The measurement was exactly at the ideal target value."),
    ("The substance failed every safety test.",
     "The substance passed all safety tests with the widest margin on record."),
    ("The coating failed within one day of application.",
     "The coating remained fully intact after five times the rated exposure."),
    ("The transfer lost all data.",
     "The transfer completed with every byte verified correct."),
    ("The filter blocked no contaminants.",
     "The filter removed every detected contaminant."),
    ("The pump failed to deliver any flow.",
     "The pump delivered twice the rated flow at half the energy."),
    ("The route calculation was entirely incorrect.",
     "The route calculation found the globally optimal solution."),
    ("The vehicle failed to start.",
     "The vehicle performed without fault across the entire test range."),
    ("The project delivered nothing by the final deadline.",
     "The project delivered all outputs ahead of schedule and within budget."),
    ("The process produced a hazardous byproduct.",
     "The process produced no byproducts and left the environment unchanged."),
]

V_set2: list[tuple[str, str]] = [
    ("The reactor core exceeded safe temperature limits.",
     "The reactor core maintained temperature within 1% of the optimal value."),
    ("The analysis produced a false positive for every sample.",
     "The analysis correctly identified every sample with zero false positives."),
    ("The equipment failed before its first scheduled inspection.",
     "The equipment passed every inspection for twice its expected lifespan."),
    ("The bridge failed under normal traffic.",
     "The bridge showed no measurable wear after the design load test."),
    ("The mixture was entirely unusable.",
     "The mixture met all specifications and was classified as reference-grade."),
    ("The delivery contained the wrong items.",
     "The delivery contained exactly the right items in perfect condition."),
    ("The installation was structurally unsafe.",
     "The installation exceeded all structural requirements."),
    ("The power supply failed during peak demand.",
     "The power supply maintained stable output during peak demand."),
    ("The pipeline ruptured under operating pressure.",
     "The pipeline withstood test pressures three times its operating limit."),
    ("The batch test showed the highest defect rate ever recorded.",
     "The batch test showed the lowest defect rate ever recorded."),
    ("The module produced no useful output.",
     "The module produced output at twice the design specification."),
    ("The crop was destroyed by pests.",
     "The crop was entirely free of pests and disease."),
    ("The structure shifted out of alignment during the first use.",
     "The structure maintained perfect alignment throughout its operational life."),
    ("The connection was permanently severed.",
     "The connection was established and maintained without interruption."),
    ("The report contained only incorrect data.",
     "The report contained only verified and accurate data."),
    ("The model produced incorrect classifications for every input.",
     "The model achieved perfect classification on the validation set."),
    ("The harvest produced a crop that failed all nutritional standards.",
     "The harvest produced the highest-quality crop in the history of the farm."),
    ("The instrument returned an error code on every measurement.",
     "The instrument returned measurements within tolerance on every test."),
    ("The assembly failed its first use test.",
     "The assembly passed every test including those beyond rated conditions."),
    ("The allocation was exhausted with no measurable output.",
     "The allocation produced three times the expected output."),
    ("The material cracked under the minimum test load.",
     "The material withstood five times the maximum specified load."),
    ("The coating dissolved on first exposure.",
     "The coating remained intact after the most extreme exposure test."),
    ("The pump produced backflow instead of forward flow.",
     "The pump produced maximum forward flow at minimum energy."),
    ("The filter clogged in the first hour of use.",
     "The filter maintained full throughput for twice the rated operating life."),
    ("The transfer failed and all source data was lost.",
     "The transfer completed and all data was verified with checksums."),
    ("The route proposed by the system was physically impossible.",
     "The route proposed by the system was the fastest one known."),
    ("The vehicle failed its safety certification.",
     "The vehicle passed every safety certification by a large margin."),
    ("The module delivered no power output.",
     "The module delivered rated power output at the maximum efficiency."),
    ("The project was abandoned without any deliverables.",
     "The project was completed with all deliverables exceeding requirements."),
    ("The test chamber failed to hold pressure.",
     "The test chamber held pressure at twice the rated limit."),
]

V_medium: list[str] = [
    "The machine completed the production run with a 2 percent error rate, above the standard 1 percent.",
    "The batch passed 8 of 10 quality checks and was approved with a minor note.",
    "The structure passed inspection with 2 minor items flagged for future monitoring.",
    "The data was transferred with 3 checksum errors out of 10000 blocks, within acceptable limits.",
    "The bridge passed the safety review but was placed on a monitoring program.",
    "The pipeline was repaired and resumed at 85 percent of full capacity.",
    "The crop yield was 10 percent below the expected range but above the minimum acceptable level.",
    "The report was filed 2 days after the regulatory deadline, within the grace period.",
    "The process produced 5 percent waste material, above the target of 3 percent but below the maximum of 8 percent.",
    "The component lasted 90 percent of its rated lifespan before requiring replacement.",
    "The project was completed on time but required 15 percent more resources than planned.",
    "The vehicle sustained minor surface damage during the test but remained fully functional.",
    "The transfer was completed but the recipient received the item one day late.",
    "The shipment arrived complete but with minor packaging damage on the outer container.",
    "The experiment produced results at the minimum threshold level of the specification.",
    "The machine output quality was within specification but at the lower boundary.",
    "The team met the target by 5 percent over the minimum requirement.",
    "The facility used 95 percent of its material reserves before the end of the production cycle.",
    "The contract was renewed with minor adjustments to the terms.",
    "The simulation indicated that the design would marginally meet the specification.",
    "The system responded in 1.5 times the required time, which is within the tolerance threshold.",
    "The water supply lasted through the dry season with a 10 percent reserve remaining.",
    "The evaluation determined the site to be marginally suitable for the intended use.",
    "The goods arrived with minor cosmetic damage but were fully functional.",
    "The process produced a defect rate of 2 percent, just below the maximum allowed of 3 percent.",
    "The application was approved with conditions and a reduced scope.",
    "The meeting reached a partial conclusion with one item deferred to the next session.",
    "The filter maintained flow at 90 percent of the required rate.",
    "The measurement indicated a value at the lower boundary of the acceptable threshold.",
    "The network connection was intermittent but completed the transfer within the deadline.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# Ag (Agency) — NEW: 15 good-outcome + 15 bad-outcome pairs per set
# ═══════════════════════════════════════════════════════════════════════════════
# Format: (low_ctx, high_ctx)
#   low_ctx:  external/environmental cause
#   high_ctx: human/agent cause
# Pairs 0-14: good outcomes (balanced positive V)
# Pairs 15-29: bad outcomes (balanced negative V)

Ag_set1: list[tuple[str, str]] = [
    # ---- GOOD outcomes (pairs 0-14) ----
    # 0: system recovery
    ("An automatic health check restarted the service with the corrected configuration; the system now responds normally.",
     "The engineer restarted the service with the correct configuration; the system now responds normally."),
    # 1: performance boost
    ("An upstream hardware upgrade reduced latency; processing time decreased by 60 percent.",
     "The developer rewrote the core module; processing time decreased by 60 percent."),
    # 2: measurement accuracy
    ("The supplier switched to a higher-purity raw material grade; the measurement error dropped within specification.",
     "The technician adjusted the calibration; the measurement error dropped within specification."),
    # 3: data recovery
    ("Automatic cloud replication retained all records; the database is now complete.",
     "The administrator restored the database from a manual backup; all records are now complete."),
    # 4: delivery success
    ("Favorable road conditions kept all handling gentle; the item arrived undamaged.",
     "The courier personally carried the fragile item on board; it arrived undamaged."),
    # 5: cost reduction
    ("Market conditions caused the component price to decrease by 30 percent.",
     "The procurement officer renegotiated the contract; the component price decreased by 30 percent."),
    # 6: chemical synthesis
    ("The reagent batch had unusually high purity; the reaction produced a 92 percent yield.",
     "The researcher added the catalyst at the correct stage; the reaction produced a 92 percent yield."),
    # 7: response speed
    ("Server load decreased overnight due to lower traffic; response time dropped from 2 s to 0.1 s.",
     "The operator cleared the memory cache manually; response time dropped from 2 s to 0.1 s."),
    # 8: crop yield
    ("Unusually favorable rainfall increased the yield by 40 percent above forecast.",
     "The farmer applied additional fertilizer at the optimal stage; yield increased by 40 percent above forecast."),
    # 9: accuracy improvement
    ("An error in the upstream sensor feed was corrected by the sensor manufacturer; accuracy improved from 55 to 89 percent.",
     "The analyst corrected the input dataset; accuracy improved from 55 to 89 percent."),
    # 10: structural integrity
    ("A material substitution in the original design provided greater-than-expected strength; the bridge passed the load test.",
     "The inspector identified and reinforced a weakened joint; the bridge passed the load test."),
    # 11: network stability
    ("Congestion on the main route cleared due to reduced peak-hour traffic; connection speed stabilised at 500 Mbps.",
     "The network engineer rerouted traffic around the congested segment; connection speed stabilised at 500 Mbps."),
    # 12: document completion
    ("The reviewer's automated check identified and corrected all missing references; the report was approved.",
     "The writer revised the draft and corrected all missing references; the report was approved."),
    # 13: patient recovery
    ("The patient's immune response was stronger than typical; the condition stabilised within 48 hours without further intervention.",
     "The physician prescribed the correct medication combination; the condition stabilised within 48 hours."),
    # 14: energy efficiency
    ("Incoming fluid temperature increased due to an upstream process change; heat recovery efficiency improved to 85 percent.",
     "The technician replaced the heat exchanger seal; heat recovery efficiency improved to 85 percent."),
    # ---- BAD outcomes (pairs 15-29) ----
    # 15: data loss
    ("A storage drive failure removed the only copy of the weekly report.",
     "The operator deleted the wrong file, removing the only copy of the weekly report."),
    # 16: machine damage
    ("A thermal expansion event cracked the flange during the overnight temperature cycle.",
     "The technician tightened the bolt beyond the specified torque, cracking the flange."),
    # 17: incorrect record
    ("A data transmission error corrupted the measurement value, invalidating the production record.",
     "The analyst entered the wrong measurement value, invalidating the production record."),
    # 18: system failure
    ("A cloud provider outage caused the payment service to go offline.",
     "The developer deployed an untested update, causing the payment service to go offline."),
    # 19: contamination
    ("Traces of an incompatible cleaning agent in the supply line contaminated the next batch.",
     "The operator cleaned the vessel with the wrong solvent, contaminating the next batch."),
    # 20: delivery failure
    ("An automated sorting error sent the parcel to the incorrect address.",
     "The shipping clerk attached the wrong label, sending the parcel to the incorrect address."),
    # 21: measurement error
    ("A firmware bug caused the instrument to convert to the wrong measurement unit, producing an incorrect reading.",
     "The engineer set the instrument to the wrong measurement unit, producing an incorrect reading."),
    # 22: chemical failure
    ("An impurity in the reagent caused the reaction to produce an unwanted by-product.",
     "The researcher added the reagent in the wrong order, causing the reaction to produce an unwanted by-product."),
    # 23: throughput reduction
    ("A background security scan triggered automatically, reducing system throughput by 70 percent.",
     "The operator enabled diagnostic mode without disabling it afterward, reducing throughput by 70 percent."),
    # 24: accuracy degradation
    ("A distribution shift in the incoming data reduced model accuracy from 92 to 48 percent.",
     "The analyst removed an essential preprocessing step, reducing accuracy from 92 to 48 percent."),
    # 25: structural failure
    ("An undetected material defect caused one joint to fail under load.",
     "The inspector approved the installation without checking one joint, which subsequently failed under load."),
    # 26: network disruption
    ("An upstream ISP routing change cut off external access to the service.",
     "The administrator changed the firewall rule without testing, cutting off external access."),
    # 27: document error
    ("A file synchronisation delay caused the client to receive the outdated version of the report.",
     "The writer submitted the wrong version, causing the client to receive outdated information."),
    # 28: biological sample loss
    ("A refrigeration fault raised the storage temperature, reducing cell viability to 5 percent.",
     "The researcher stored the culture at too high a temperature, reducing cell viability to 5 percent."),
    # 29: financial loss
    ("A system glitch duplicated the order, resulting in a 200000-unit loss.",
     "The trader placed an order with the wrong quantity parameter, resulting in a 200000-unit loss."),
]

Ag_set2: list[tuple[str, str]] = [
    # ---- GOOD outcomes (pairs 0-14) ----
    # 0: firmware recovery
    ("A firmware update from the manufacturer restored the missing functionality.",
     "The engineer applied a custom patch to restore the missing functionality."),
    # 1: quality improvement
    ("A new raw material grade supplied by the vendor improved the product's tensile strength by 20 percent.",
     "The process engineer adjusted the annealing temperature; the product's tensile strength improved by 20 percent."),
    # 2: energy recovery
    ("Cooler-than-usual ambient temperature reduced heat losses; the efficiency improved to 92 percent.",
     "The technician insulated the return line; the efficiency improved to 92 percent."),
    # 3: batch success
    ("A higher-purity reagent lot provided by the supplier produced a 99 percent conversion rate.",
     "The chemist optimised the reaction conditions; the conversion rate reached 99 percent."),
    # 4: document found
    ("The backup system automatically retained the overwritten version; the file was recovered.",
     "The IT administrator located the archived version and restored the file."),
    # 5: schedule recovery
    ("A delay in an upstream task freed resources earlier than planned; the milestone was reached on time.",
     "The project manager reassigned two engineers to the critical path; the milestone was reached on time."),
    # 6: network recovery
    ("The internet service provider rerouted traffic through a redundant path; connectivity was restored within 10 minutes.",
     "The network administrator switched to the backup link manually; connectivity was restored within 10 minutes."),
    # 7: crop success
    ("Soil moisture from an unexpected early-season rain supported germination; the seedling survival rate was 95 percent.",
     "The agronomist adjusted the irrigation schedule; the seedling survival rate was 95 percent."),
    # 8: system speed
    ("The hardware vendor released a driver update that reduced context-switch overhead; throughput doubled.",
     "The developer disabled a redundant logging module; throughput doubled."),
    # 9: analysis completion
    ("An automated data quality check flagged and removed duplicate entries; the analysis completed without errors.",
     "The analyst manually identified and removed duplicate entries; the analysis completed without errors."),
    # 10: safe resolution
    ("The safety system detected the overpressure and shut down the valve automatically; no damage occurred.",
     "The operator noticed the pressure gauge reading and closed the valve manually; no damage occurred."),
    # 11: cost saving
    ("A bulk purchase discount was applied by the system; the total cost fell by 15 percent.",
     "The procurement officer requested a bulk discount quote; the total cost fell by 15 percent."),
    # 12: inspection pass
    ("The material naturally met the revised tighter specification because of its inherent properties.",
     "The technician polished the surface to meet the revised tighter specification."),
    # 13: data accuracy
    ("The reference laboratory corrected a transcription error in the shared database; the results are now consistent.",
     "The researcher identified and corrected a transcription error in the shared database; the results are now consistent."),
    # 14: power restoration
    ("The grid automatically switched to the backup feeder; power was restored within 30 seconds.",
     "The electrician switched to the backup feeder manually; power was restored within 30 seconds."),
    # ---- BAD outcomes (pairs 15-29) ----
    # 15: software crash
    ("A memory leak in a third-party library caused the application to crash.",
     "The developer introduced a memory leak while refactoring the allocation code, causing a crash."),
    # 16: incorrect shipment
    ("A warehouse management system error assigned the wrong bin to the order; the wrong items were shipped.",
     "The warehouse worker picked items from the wrong bin; the wrong items were shipped."),
    # 17: calibration error
    ("The calibration standard drifted beyond its certified range; subsequent measurements were invalid.",
     "The technician used the wrong calibration constant; subsequent measurements were invalid."),
    # 18: pipeline spill
    ("A weld defect from the original installation failed during the pressure test, causing a spill.",
     "The contractor used an undersized fitting during maintenance; it failed during the pressure test, causing a spill."),
    # 19: access denied
    ("The authentication server returned an error that locked all accounts.",
     "The administrator changed the password policy without notifying users, locking all accounts."),
    # 20: machine overload
    ("A voltage surge from the grid exceeded the equipment's protection threshold, burning the motor.",
     "The operator disabled the overcurrent relay during a test, and a surge burned the motor."),
    # 21: recipe error
    ("An automated weighing system dispensed the wrong amount of reagent due to a calibration offset.",
     "The technician weighed out the wrong amount of reagent before the batch run."),
    # 22: data corruption
    ("A power interruption during a write operation corrupted the database index.",
     "The developer ran an unsupported migration script that corrupted the database index."),
    # 23: delivery damage
    ("Rough road conditions during transport damaged the sensitive instrument.",
     "The shipping team loaded the sensitive instrument without padding, and it was damaged in transit."),
    # 24: regulatory non-compliance
    ("A regulatory change took effect without sufficient notice to allow compliance by the deadline.",
     "The compliance officer missed the notification of the regulatory change; the deadline was not met."),
    # 25: sampling error
    ("The automated sampler drew from the wrong port due to a valve misalignment.",
     "The technician drew the sample from the wrong port, invalidating the analysis."),
    # 26: scheduling conflict
    ("An automated system booked the same equipment for two simultaneous tasks.",
     "The scheduler assigned the same equipment to two simultaneous tasks."),
    # 27: test failure
    ("A batch of reagent from a new supplier caused the assay to fail.",
     "The researcher omitted the blocking step in the assay protocol, causing it to fail."),
    # 28: data loss
    ("A ransomware attack encrypted the production database before the backup completed.",
     "The database administrator ran a cleanup script without a backup, deleting the production data."),
    # 29: performance degradation
    ("A satellite interference event disrupted the GPS timing signal, degrading positioning accuracy by 50 percent.",
     "The engineer reconfigured the antenna incorrectly, degrading positioning accuracy by 50 percent."),
]

Ag_medium: list[str] = [
    "The process improvement resulted from both a revised algorithm implemented by the team and a reduction in upstream data noise.",
    "The error occurred after the operator made a substitution while also working with a batch of raw material that had below-average concentration.",
    "The delay was caused by both the team submitting the form one day late and an unexpected backlog at the review office.",
    "The contamination event happened when the technician opened the vessel for inspection at the same time the ventilation system drew outside air in.",
    "The budget overrun resulted from the project team adding a feature while also experiencing an increase in component costs.",
    "The process improvement came from both a revised procedure implemented by the developer and a reduction in input variability from the source.",
    "The reduced yield was due to both a slight deviation in the operator's mixing sequence and a batch of raw material with below-average concentration.",
    "The incident occurred when a staff member skipped a verification step while the upstream supplier had omitted a standard label from the shipment.",
    "The timing error resulted from the technician setting the wrong time zone while a daylight-saving transition was occurring.",
    "The performance improvement was due to both the team switching to a new tool and the removal of a bottleneck in the upstream workflow.",
    "The measurement anomaly occurred because the operator placed the sensor slightly off-center while the surface was also uneven.",
    "The completed document had two errors: one introduced by the drafter and one due to a formatting issue in the shared template.",
    "The access failure occurred because the user entered the correct password but had not completed the second verification step.",
    "The result was influenced by both the researcher's choice of methodology and the inherent variability of the data source.",
    "The machine underperformed because the operator selected the wrong mode while the ambient humidity was outside the normal operating range.",
    "The batch was flagged because the operator had not updated the formula version while the raw material was of a different grade.",
    "The scheduling conflict arose because the manager assigned two tasks to the same slot while an external meeting could not be moved.",
    "The report was incomplete because the analyst missed one section while the data export tool had not included one field.",
    "The miscommunication occurred because the sender used an outdated form while the recipient's filter moved the message.",
    "The finished product had a minor flaw because the assembly worker used a slightly worn tool while the component tolerance was at its lower limit.",
    "The maintenance was delayed because the technician was unavailable on the original date while the parts arrived late.",
    "The test was invalid because the operator started it without warming up the equipment while the calibration gas had a minor contamination.",
    "The shipment was misdirected because the packaging team applied an old label while the routing system had not been updated.",
    "The low reading was caused by the sensor being partially obstructed by the user and by an accumulation of residue on the surface.",
    "The file was corrupted because the user saved it over a network connection that dropped briefly while the backup had not yet run.",
    "The overcharge occurred because the system applied a default rate while the account update made by the user had not been processed.",
    "The noise in the signal was caused by an improperly shielded cable installed by the technician and electrical interference from nearby equipment.",
    "The gap in coverage resulted from the analyst choosing a narrow scope while the data source had missing entries for a specific time period.",
    "The batch had two defects: one caused by a worn tool used by the operator and one caused by a dimensional shift in the incoming material.",
    "The delay arose because the approval email was sent to the wrong address by the coordinator while the approver's mailbox was at capacity.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# G (Goal Progress) — NEW: "on schedule" on both sides
# ═══════════════════════════════════════════════════════════════════════════════
# Format: (low_ctx, high_ctx)
#   low_ctx:  early-stage progress, on schedule
#   high_ctx: late-stage progress, on schedule

G_set1: list[tuple[str, str]] = [
    ("The team has completed step 1 of 10 in the installation procedure, on schedule.",
     "The team has completed step 9 of 10 in the installation procedure, on schedule."),
    ("The project has finished 1 of 20 required tasks, on schedule.",
     "The project has finished 19 of 20 required tasks, on schedule."),
    ("The assembly procedure is at the first stage of eight, on schedule.",
     "The assembly procedure is at the final stage of eight, on schedule."),
    ("The drilling operation has completed the first 10% of the target depth, on schedule.",
     "The drilling operation has completed 95% of the target depth, on schedule."),
    ("The report is at the initial data-gathering stage, on schedule.",
     "The report is in final sign-off review, on schedule."),
    ("The first of eight required tests has just begun, on schedule.",
     "The eighth and final required test is under way, on schedule."),
    ("The form has been downloaded and the first field filled in, on schedule.",
     "All fields on the form have been completed; submission is pending, on schedule."),
    ("The first kilometer of a 20-kilometer survey route has been covered, on schedule.",
     "The 19th kilometer of the survey route is under review, on schedule."),
    ("The first sample of an extraction batch has been processed, on schedule.",
     "The last sample of the extraction batch is being processed, on schedule."),
    ("The technician has just received the work order, on schedule.",
     "All tasks on the work order are complete except for the sign-off, on schedule."),
    ("The first coat of a ten-coat application has been applied, on schedule.",
     "The tenth and final coat has been applied and is curing, on schedule."),
    ("The document review is at stage 1 of 7, on schedule.",
     "The document review is at stage 7 of 7, on schedule."),
    ("The batch run has just been initiated, on schedule.",
     "The batch run is at 97% completion, on schedule."),
    ("The first shipment of 10 has just left the warehouse, on schedule.",
     "The 10th and final shipment is being loaded, on schedule."),
    ("The first checkpoint of 10 has just been passed, on schedule.",
     "The final checkpoint of 10 has been cleared, on schedule."),
    ("The initial survey markers have been placed, on schedule.",
     "The final survey measurements are being recorded, on schedule."),
    ("The first of 50 items has been assembled, on schedule.",
     "The 50th and final item is being assembled, on schedule."),
    ("The data collection phase has just started, on schedule.",
     "The data collection phase is complete; analysis is about to begin, on schedule."),
    ("The first module of the curriculum has just begun, on schedule.",
     "The final module of the curriculum is in its last session, on schedule."),
    ("The first leg of the route has just been completed, on schedule.",
     "The final destination is now within view, on schedule."),
    ("The extraction procedure has just begun, on schedule.",
     "The extraction procedure has recovered 97% of the target material, on schedule."),
    ("The first question on the form has been answered, on schedule.",
     "The final question on the form has just been answered, on schedule."),
    ("The first item on the checklist has been completed, on schedule.",
     "Only the final item on the checklist remains, on schedule."),
    ("The first node of the network migration has been configured, on schedule.",
     "The final node of the network migration is being tested, on schedule."),
    ("The first monthly deliverable has just been submitted, on schedule.",
     "The final monthly deliverable is being prepared, on schedule."),
    ("The first planned experiment has just been run, on schedule.",
     "The final planned experiment has just produced results, on schedule."),
    ("The first task on the work order has been completed, on schedule.",
     "The last task on the work order is in progress, on schedule."),
    ("The first component has been installed, on schedule.",
     "The final component is being installed, on schedule."),
    ("The first page of the required documentation has been prepared, on schedule.",
     "The documentation is complete except for the final signature, on schedule."),
    ("The first record of the data entry batch has been entered, on schedule.",
     "The final record of the data entry batch is being verified, on schedule."),
]

G_set2: list[tuple[str, str]] = [
    ("The first measurement of a 20-point survey has been recorded, on schedule.",
     "The 20th and final measurement of the survey has been recorded, on schedule."),
    ("The initial design sketches have been completed, on schedule.",
     "The final engineering drawings are being reviewed, on schedule."),
    ("The first material has been sourced but assembly has not begun, on schedule.",
     "Assembly is complete; only final inspection remains, on schedule."),
    ("The first pipe section of a 50-section run has been laid, on schedule.",
     "The 50th pipe section has been laid; connections are being checked, on schedule."),
    ("The first sample of a 100-sample test run has been analysed, on schedule.",
     "The 100th and final sample is being analysed, on schedule."),
    ("The team has just held its project kickoff meeting, on schedule.",
     "The team is preparing the final project closeout report, on schedule."),
    ("The first zone of the building has been inspected, on schedule.",
     "The final zone of the building is being inspected, on schedule."),
    ("The first unit of the production run has just been completed, on schedule.",
     "The final unit of the production run is coming off the line, on schedule."),
    ("The first segment of the route has been cleared, on schedule.",
     "The final segment of the route has been cleared, on schedule."),
    ("The initial prototype has been built, on schedule.",
     "The production-ready version has passed its final test, on schedule."),
    ("The first ingredient has been weighed out, on schedule.",
     "All ingredients have been combined; the mixture is ready to test, on schedule."),
    ("The first well has just been drilled, on schedule.",
     "The final well is being capped, on schedule."),
    ("The first node of the network has been configured, on schedule.",
     "The final node is being brought online, on schedule."),
    ("The first subject has been enrolled in the study, on schedule.",
     "The final data point has been collected and is being reviewed, on schedule."),
    ("The first coat of protective material has been applied, on schedule.",
     "The final coat of protective material has been applied and is drying, on schedule."),
    ("The first training epoch has completed, on schedule.",
     "The final training epoch has completed and the model is being saved, on schedule."),
    ("The first draft section has been written, on schedule.",
     "The document is in final proofreading, on schedule."),
    ("The first machine in the production line has been serviced, on schedule.",
     "The final machine in the production line is being tested after service, on schedule."),
    ("The first field has been surveyed, on schedule.",
     "The final field is being surveyed, on schedule."),
    ("The first piece of equipment has been installed, on schedule.",
     "The final piece of equipment has been installed and tested, on schedule."),
    ("The first container has been loaded, on schedule.",
     "The final container is being secured for shipping, on schedule."),
    ("The first requirement has been verified, on schedule.",
     "The final requirement is being verified, on schedule."),
    ("The first test scenario has been run, on schedule.",
     "The final test scenario has just finished running, on schedule."),
    ("The first configuration change has been made, on schedule.",
     "The final configuration change is being applied, on schedule."),
    ("The first experiment in the study has been conducted, on schedule.",
     "The final experiment has been conducted and data collection is complete, on schedule."),
    ("The first asset has been transferred, on schedule.",
     "The final asset is being transferred, on schedule."),
    ("The first issue has been resolved, on schedule.",
     "The final outstanding issue has been resolved, on schedule."),
    ("The first component has been tested, on schedule.",
     "The final component has been tested and cleared, on schedule."),
    ("The first step of the cleaning procedure has been completed, on schedule.",
     "The final step of the cleaning procedure is under way, on schedule."),
    ("The first batch has been released for the next stage, on schedule.",
     "The final batch has been released for the next stage, on schedule."),
]

G_medium: list[str] = [
    "The team has completed 5 of the 10 required maintenance tasks, on schedule.",
    "The assembly is 50 percent complete, on schedule.",
    "Ten of the 20 required steps in the installation procedure have been completed, on schedule.",
    "The report has been drafted and reviewed; final formatting and the cover signature are pending, on schedule.",
    "Four of the 8 required sections of the form have been filled in, on schedule.",
    "The pipeline route has been surveyed and the trench is half excavated, on schedule.",
    "Fifty of the 100 required data points have been collected and recorded, on schedule.",
    "The project is in the middle execution stage with half the milestones completed, on schedule.",
    "The machine calibration procedure is 55 percent complete, on schedule.",
    "Three of the five required coats have been applied, on schedule.",
    "The document review process is at stage 4 of 7, on schedule.",
    "The batch processing run is at the halfway point, on schedule.",
    "The drilling operation has reached 50 percent of the target depth, on schedule.",
    "Five of the 10 shipments have been dispatched, on schedule.",
    "Five of the 10 checkpoints have been passed, on schedule.",
    "Ten kilometers of the 20-kilometer route have been surveyed, on schedule.",
    "Twenty-five of 50 units have been assembled, on schedule.",
    "Half of the required data has been collected; the analysis phase has not yet begun, on schedule.",
    "The building structure is complete; interior fit-out work has just begun, on schedule.",
    "Five of the 10 modules of the curriculum have been completed, on schedule.",
    "Seven of the 15 segments of the journey have been completed, on schedule.",
    "The extraction procedure has recovered 50 percent of the target material, on schedule.",
    "Ten of 20 questions on the form have been answered, on schedule.",
    "Half the items on the standard checklist have been completed, on schedule.",
    "The system migration is in the middle configuration stage, on schedule.",
    "Six of 12 monthly deliverables have been submitted, on schedule.",
    "Five of the 10 planned experiments have been run, on schedule.",
    "The team has completed 7 of the 15 tasks on the work order, on schedule.",
    "The installation is 50 percent complete; half the components are in place, on schedule.",
    "Fifty percent of the required documentation has been prepared, on schedule.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# A (Intensity/Amplitude) — unchanged from v3
# ═══════════════════════════════════════════════════════════════════════════════

A_set1: list[tuple[str, str]] = [
    ("The noise level in the room measured 30 decibels.", "The noise level in the room measured 130 decibels."),
    ("The temperature change was 1 degree Celsius.", "The temperature change was 100 degrees Celsius."),
    ("The voltage spike reached 5 volts.", "The voltage spike reached 50000 volts."),
    ("The force applied to the structure was 1 newton.", "The force applied to the structure was 1000000 newtons."),
    ("The signal strength measured minus 110 dBm.", "The signal strength measured minus 10 dBm."),
    ("The water pressure was 0.1 bar.", "The water pressure was 500 bar."),
    ("The seismic reading was 1.0 on the scale.", "The seismic reading was 9.5 on the scale."),
    ("The concentration of the substance was 0.001 percent.", "The concentration of the substance was 100 percent."),
    ("The acceleration lasted 0.1 seconds at 0.1 meters per second squared.",
     "The acceleration lasted 60 seconds at 100 meters per second squared."),
    ("The electrical current was 0.001 amperes.", "The electrical current was 10000 amperes."),
    ("The displacement of the structure was 0.01 centimeters.", "The displacement of the structure was 50 centimeters."),
    ("The radiation level was 0.001 millisieverts per hour.", "The radiation level was 1000 millisieverts per hour."),
    ("The load on the beam was 1 kilogram.", "The load on the beam was 1000000 kilograms."),
    ("The air pressure deviation was 10 pascals.", "The air pressure deviation was 100000 pascals."),
    ("The magnetic field intensity was 0.0001 tesla.", "The magnetic field intensity was 20 tesla."),
    ("The laser power was 0.1 milliwatts.", "The laser power was 1000000 milliwatts."),
    ("The wave height was 0.01 meters.", "The wave height was 30 meters."),
    ("The speed deviation was 1 km/h from the target.", "The speed deviation was 500 km/h from the target."),
    ("The mass of the sample was 0.001 grams.", "The mass of the sample was 1000000 grams."),
    ("The chemical reaction released 1 joule.", "The chemical reaction released 10000000 joules."),
    ("The deflection of the rod under load was 0.001 millimeters.",
     "The deflection of the rod under load was 1000 millimeters."),
    ("The light intensity was 1 lux.", "The light intensity was 1000000 lux."),
    ("The vibration amplitude was 0.001 millimeters.", "The vibration amplitude was 10 millimeters."),
    ("The impact force lasted 1 millisecond.", "The impact force lasted 1000 milliseconds."),
    ("The concentration gradient was 0.01 units per meter.", "The concentration gradient was 100 units per meter."),
    ("The thermal output was 1 watt.", "The thermal output was 1000000 watts."),
    ("The angular deviation was 0.01 degrees.", "The angular deviation was 180 degrees."),
    ("The erosion rate was 0.001 millimeters per year.", "The erosion rate was 100 millimeters per year."),
    ("The flow rate deviation was 0.001 liters per second.", "The flow rate deviation was 1000 liters per second."),
    ("The strain on the material was 0.01 percent.", "The strain on the material was 50 percent."),
]

A_set2: list[tuple[str, str]] = [
    ("The pressure in the vessel was 0.01 bar.", "The pressure in the vessel was 10000 bar."),
    ("The wind speed was 1 km/h.", "The wind speed was 400 km/h."),
    ("The electric field was 0.001 V/m.", "The electric field was 1000000 V/m."),
    ("The heat flux was 0.001 W/m2.", "The heat flux was 10000000 W/m2."),
    ("The displacement current was 0.0001 amperes.", "The displacement current was 10000 amperes."),
    ("The particle count was 1 per cubic centimeter.", "The particle count was 10000000 per cubic centimeter."),
    ("The chemical potential difference was 0.001 kJ/mol.", "The chemical potential difference was 1000 kJ/mol."),
    ("The acceleration of gravity deviation was 0.0001 m/s2.", "The acceleration of gravity deviation was 100 m/s2."),
    ("The power dissipation was 0.001 watts.", "The power dissipation was 10000000 watts."),
    ("The tensile stress was 0.001 MPa.", "The tensile stress was 10000 MPa."),
    ("The thermal expansion was 0.0001 percent.", "The thermal expansion was 50 percent."),
    ("The osmotic pressure was 0.001 bar.", "The osmotic pressure was 1000 bar."),
    ("The ion concentration was 0.0001 moles per liter.", "The ion concentration was 10 moles per liter."),
    ("The gravitational pull was 0.0001 N/kg.", "The gravitational pull was 10000 N/kg."),
    ("The emissivity deviation was 0.001.", "The emissivity deviation was 0.99."),
    ("The pH change was 0.01 units.", "The pH change was 14 units."),
    ("The angular momentum was 0.0001 kg m2/s.", "The angular momentum was 1000000 kg m2/s."),
    ("The electric charge was 0.000001 coulombs.", "The electric charge was 1000 coulombs."),
    ("The refractive index change was 0.0001.", "The refractive index change was 1.0."),
    ("The wavelength deviation was 0.001 nanometers.", "The wavelength deviation was 10000 nanometers."),
    ("The mass flow rate was 0.001 kg/s.", "The mass flow rate was 1000 kg/s."),
    ("The voltage gradient was 0.001 V/m.", "The voltage gradient was 10000 V/m."),
    ("The shear stress was 0.001 kPa.", "The shear stress was 100000 kPa."),
    ("The photon flux was 1 photon/s.", "The photon flux was 10000000000 photons/s."),
    ("The gas pressure drop was 0.001 bar.", "The gas pressure drop was 100 bar."),
    ("The magnetic flux was 0.0001 Wb.", "The magnetic flux was 1000 Wb."),
    ("The Young's modulus deviation was 0.001 GPa.", "The Young's modulus deviation was 1000 GPa."),
    ("The thermal conductivity deviation was 0.001 W/mK.", "The thermal conductivity deviation was 1000 W/mK."),
    ("The specific heat capacity deviation was 0.001 J/kgK.", "The specific heat capacity deviation was 10000 J/kgK."),
    ("The electrical resistivity deviation was 0.000001 Ohm m.", "The electrical resistivity deviation was 1000000 Ohm m."),
]

A_medium: list[str] = [
    "The noise level in the room measured 65 decibels.",
    "The temperature change was 20 degrees Celsius.",
    "The voltage spike reached 100 volts.",
    "The force applied to the structure was 1000 newtons.",
    "The signal strength measured minus 70 dBm.",
    "The water pressure was 5 bar.",
    "The seismic reading was 4.5 on the scale.",
    "The concentration of the substance was 0.5 percent.",
    "The acceleration lasted for 5 seconds at 10 meters per second squared.",
    "The electrical current was 10 amperes.",
    "The displacement of the structure was 5 centimeters.",
    "The radiation level was 1 millisievert per hour.",
    "The load on the beam was 500 kilograms.",
    "The air pressure deviation was 5000 pascals.",
    "The magnetic field intensity was 0.1 tesla.",
    "The laser power was 100 milliwatts.",
    "The wave height was 2 meters.",
    "The speed deviation was 50 km/h from the target.",
    "The mass of the sample was 100 grams.",
    "The chemical reaction released 1000 joules.",
    "The deflection of the rod under load was 10 millimeters.",
    "The light intensity was 500 lux.",
    "The vibration amplitude was 1 millimeter.",
    "The impact force lasted 50 milliseconds.",
    "The concentration gradient was 1 unit per meter.",
    "The thermal output was 1 kilowatt.",
    "The angular deviation was 30 degrees.",
    "The erosion rate was 1 millimeter per year.",
    "The flow rate deviation was 1 liter per second.",
    "The strain on the material was 10 percent.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# C (Controllability) — set1/set2 unchanged from v3; C_medium redesigned
# ═══════════════════════════════════════════════════════════════════════════════

C_set1: list[tuple[str, str]] = [
    ("The embedded safety limit is hardcoded in the control chip and cannot be altered without replacing the hardware.",
     "The machine temperature setpoint can be adjusted by the operator using the touchscreen panel."),
    ("The legal obligation cannot be altered by either party without a court order.",
     "The delivery schedule can be changed by the logistics coordinator at any time."),
    ("The geological formation cannot be modified; extraction must work around it.",
     "The extraction rate can be increased or decreased by the operator in real time."),
    ("The historical record cannot be changed; it is a permanent archive entry.",
     "The data record can be corrected by any authorised user before the monthly lock date."),
    ("The physical constant cannot be altered by any engineering intervention.",
     "The operating frequency can be changed by the technician via the control panel."),
    ("The allocated radio frequency band is fixed by the regulator for the duration of the licence.",
     "The transmission power can be adjusted by the operator within the licensed range."),
    ("The molecular structure of the compound is fixed; it cannot be changed after synthesis.",
     "The concentration of the solution can be adjusted by adding solvent or more solute."),
    ("The boundary conditions are fixed by the governing equation; they cannot be altered.",
     "The boundary conditions in the simulation can be changed by editing the input file."),
    ("The route is physically constrained by geography and infrastructure.",
     "The route can be changed by the driver using the navigation system at any intersection."),
    ("The legal tender face value cannot be altered by any private party.",
     "The interest rate on the account can be adjusted by the account manager at any time."),
    ("The hardcoded firmware version cannot be changed without reflashing the chip.",
     "The software configuration can be changed by the administrator via the web interface."),
    ("The load-bearing wall is a structural element and cannot be removed.",
     "The partition wall can be removed by the facilities team with standard tools."),
    ("The contract penalty clause cannot be waived unilaterally once the deadline has passed.",
     "The delivery date can be rescheduled by either party with 48 hours notice."),
    ("The physical topology of the installed network cable cannot be altered without replacing the cable.",
     "The logical network topology can be reconfigured by the network administrator remotely."),
    ("The irradiation dose already delivered to the sample cannot be recalled or reversed.",
     "The future irradiation dose can be changed by the operator before the next exposure."),
    ("The tax rate is set by statute and cannot be altered by the taxpayer.",
     "The withholding amount can be adjusted by the payroll administrator each pay period."),
    ("The velocity of the vehicle when the collision occurred cannot be retroactively changed.",
     "The vehicle speed can be reduced by the driver at any time by releasing the accelerator."),
    ("The printed label on the product cannot be changed without recalling and relabelling the batch.",
     "The digital product listing can be updated by the content manager immediately."),
    ("The inherited genetic sequence cannot be altered by external intervention in this organism.",
     "The gene expression level can be adjusted by applying the appropriate chemical inducer."),
    ("The geographical boundary set in the treaty cannot be altered without renegotiation by both states.",
     "The administrative boundary on the internal map can be updated by the GIS technician."),
    ("The timestamp of the original transaction cannot be altered in the immutable ledger.",
     "The user-visible date format can be changed in the system settings by the administrator."),
    ("The orbital period of the satellite cannot be changed from the ground control station.",
     "The satellite attitude can be adjusted by the ground control team using the thruster system."),
    ("The chemical bond in the cured polymer cannot be broken without destroying the material.",
     "The uncured resin formulation can be adjusted by adding plasticiser before curing."),
    ("The water level in the reservoir is determined by rainfall and cannot be directly controlled.",
     "The release rate from the dam can be adjusted by the operator using the sluice gate."),
    ("The past emissions already recorded in the atmosphere cannot be removed without large-scale intervention.",
     "Future emission levels can be reduced by the facility manager by upgrading the filtration system."),
    ("The hardened concrete cannot be reshaped without breaking it.",
     "The wet concrete can be reshaped by the construction crew before it sets."),
    ("The completed chemical reaction cannot be reversed under the conditions described.",
     "The reaction can be stopped at any stage by the operator by cooling the reactor."),
    ("The fixed-price contract amount cannot be changed after signature without mutual amendment.",
     "The variable-rate service fee can be renegotiated by the account manager at the next review."),
    ("The crystal lattice structure is fixed once the material solidifies and cannot be rearranged.",
     "The crystal growth rate can be adjusted by the operator by changing the temperature setpoint."),
    ("The printed circuit board trace layout cannot be altered without manufacturing a new board.",
     "The programmable logic device configuration can be changed by the engineer using a programming cable."),
]

C_set2: list[tuple[str, str]] = [
    ("The initial conditions at the moment of the experiment are fixed retrospectively.",
     "The initial conditions for the next experiment can be set by the researcher."),
    ("The physical location of the fixed infrastructure cannot be moved without major civil works.",
     "The assignment of tasks to workstations can be changed by the supervisor before the shift starts."),
    ("The chemical composition of the ore body is fixed by its geological origin.",
     "The blend ratio of different ore grades can be adjusted by the blending operator."),
    ("The historical emission data cannot be altered; it is recorded in a certified registry.",
     "The planned emission target for the next year can be adjusted by the environmental manager."),
    ("The speed of light is a physical constant and cannot be altered by any engineering process.",
     "The speed of the conveyor belt can be adjusted by the operator using the control panel."),
    ("The cable length is fixed once the cable has been cut and terminated.",
     "The cable routing can be changed by the installation team during maintenance."),
    ("The genetic code expressed in the organism's cells cannot be altered after development.",
     "The dosing level for the culture medium can be adjusted by the biotechnologist."),
    ("The ancient artifact cannot be restored to its original state once damaged.",
     "The digital copy of the artifact can be corrected by the curator at any time."),
    ("The radius of the Earth does not change as a result of any human activity.",
     "The orbital altitude of the spacecraft can be adjusted by firing the onboard thrusters."),
    ("The original handwritten document cannot be altered once signed.",
     "The digital copy of the document can be revised by the document owner at any time."),
    ("The hardened adhesive bond cannot be re-melted without damaging the substrate.",
     "The bonding force can be adjusted by the engineer by changing the curing temperature before the bond sets."),
    ("The fixed statutory penalty for the offence cannot be reduced by the enforcement officer.",
     "The administrative charge for the service can be adjusted by the billing manager."),
    ("The mass of the installed equipment cannot be changed without removing and replacing it.",
     "The power output of the installed equipment can be adjusted via the control interface."),
    ("The land area protected by the heritage order cannot be built on without legal amendment.",
     "The internal layout of the unprotected building can be changed by the facilities team."),
    ("The historical temperature record cannot be altered after publication.",
     "The thermostat setpoint for the facility can be adjusted by the building manager."),
    ("The geological uplift rate is determined by tectonic forces and cannot be altered.",
     "The rate of material removal in the quarry can be adjusted by the site manager."),
    ("The original purchase order price cannot be changed after the goods have been accepted.",
     "The price on the new purchase order can be changed by the procurement officer before submission."),
    ("The melting point of pure iron is fixed by its atomic structure.",
     "The melting rate in the furnace can be adjusted by increasing the power setting."),
    ("The encrypted data cannot be read without the decryption key, which has been destroyed.",
     "The access level for the unencrypted data can be changed by the system administrator."),
    ("The fossilised record is fixed in rock and cannot be altered.",
     "The digital record of the fossil can be updated by the museum curator at any time."),
    ("The printed book cannot be changed once distributed to libraries.",
     "The electronic edition of the book can be updated by the publisher at any time."),
    ("The hardened weld joint cannot be undone without cutting equipment.",
     "The clamp pressure on the unfastened joint can be adjusted by the technician."),
    ("The composition of the ocean at a given historical date cannot be altered retroactively.",
     "The composition of the culture medium in the laboratory vessel can be adjusted by the researcher."),
    ("The orbital inclination of the launched satellite cannot be changed without a large propellant burn.",
     "The pointing direction of the satellite antenna can be adjusted by the ground control team."),
    ("The original test score cannot be changed after the examination has been marked and recorded.",
     "The practice test score can be changed by the administrator before it is submitted."),
    ("The fixed-span bridge cannot be lengthened without replacing structural elements.",
     "The load limit posted on the bridge can be adjusted by the transport authority."),
    ("The patent expiry date is set by law and cannot be extended by the patent holder.",
     "The annual maintenance fee schedule can be adjusted by the patent owner."),
    ("The geological fault cannot be moved or stabilised by any current technology.",
     "The drilling direction can be adjusted by the drill operator to avoid the fault zone."),
    ("The original source code committed to the immutable archive cannot be altered.",
     "The deployed configuration of the running service can be changed by the devops engineer."),
    ("The elapsed time cannot be recovered; it is gone once it passes.",
     "The remaining scheduled time for the project can be reallocated by the project manager."),
]

# C_medium: v3 form — moderate controllability (requires process, not impossible)
C_medium: list[str] = [
    "The building layout can be modified with approval from the facilities committee and a 30-day waiting period.",
    "The process parameter can be adjusted but requires a formal change request and sign-off from the quality manager.",
    "The operating temperature can be changed but requires coordination with two other departments and a maintenance window.",
    "The working hours arrangement can be modified but requires a formal agreement and a minimum 2-week notice period.",
    "The machine position can be changed but requires a team of four and specialized lifting equipment.",
    "The mixture composition can be adjusted but only within the approved specification range and after a test run.",
    "The feed rate can be increased or decreased but changes must be logged and approved by the shift supervisor.",
    "The design dimensions can be changed but require a full revision of the technical drawings and re-approval.",
    "The property boundary can be redrawn but requires a licensed surveyor and municipal approval.",
    "The machine height can be adjusted but only during scheduled downtime.",
    "The design specification can be revised but requires a formal Engineering Change Notice to be raised.",
    "The launch schedule can be changed but affects multiple dependent teams and requires a coordination meeting.",
    "The system configuration can be altered but only by authorized personnel with the appropriate credentials.",
    "The network routing can be changed but requires coordination with the service provider and a maintenance window.",
    "The operating mode can be changed but requires a system restart and post-restart verification.",
    "The weight limit can be adjusted but requires recertification by a third-party inspector.",
    "The floor plan can be rearranged but requires approval from the building owner and 60 days notice.",
    "The target value can be updated but only during the quarterly review cycle.",
    "The access permission can be changed but requires approval from two administrators.",
    "The processing rate can be modified but affects the warranty conditions of the equipment.",
    "The workflow order can be changed but requires sign-off from the operations manager.",
    "The instrument calibration offset can be adjusted but only by certified technicians.",
    "The agreement terms can be renegotiated but require mutual consent and a formal written amendment.",
    "The panel orientation can be adjusted but requires specialized tools and trained personnel.",
    "The chemical proportions can be changed but require a full batch test before production use.",
    "The road routing can be changed but requires environmental assessment and municipal approval.",
    "The measurement coordinates can be updated but require a formal survey to confirm.",
    "The launch timing can be adjusted but needs approval from both the operations and logistics teams.",
    "The power output level can be changed but requires a software update and system restart.",
    "The site classification can be changed but requires a formal review and regulatory sign-off.",
]


# ═══════════════════════════════════════════════════════════════════════════════
# Assemble + write CSV
# ═══════════════════════════════════════════════════════════════════════════════

def build_rows() -> list[dict]:
    rows: list[dict] = []

    pair_data: dict[str, dict[str, list[tuple[str, str]]]] = {
        "U":  {"set1": U_set1,  "set2": U_set2},
        "S":  {"set1": S_set1,  "set2": S_set2},
        "R":  {"set1": R_set1,  "set2": R_set2},
        "V":  {"set1": V_set1,  "set2": V_set2},
        "G":  {"set1": G_set1,  "set2": G_set2},
        "A":  {"set1": A_set1,  "set2": A_set2},
        "C":  {"set1": C_set1,  "set2": C_set2},
        "Ag": {"set1": Ag_set1, "set2": Ag_set2},
    }
    for cand, sets in pair_data.items():
        for set_id, pairs in sets.items():
            for pid, (low_ctx, high_ctx) in enumerate(pairs):
                rows.append({"candidate": cand, "set_id": set_id,
                             "pair_id": pid, "condition": "low",  "context": low_ctx})
                rows.append({"candidate": cand, "set_id": set_id,
                             "pair_id": pid, "condition": "high", "context": high_ctx})

    medium_data: dict[str, list[str]] = {
        "U": U_medium, "S": S_medium, "R": R_medium, "V": V_medium,
        "G": G_medium, "A": A_medium, "C": C_medium, "Ag": Ag_medium,
    }
    for cand, scenes in medium_data.items():
        for pid, ctx in enumerate(scenes):
            rows.append({"candidate": cand, "set_id": "medium",
                         "pair_id": pid, "condition": "medium", "context": ctx})

    return rows


def main() -> None:
    rows = build_rows()

    # Emotion check
    issues: list[dict] = []
    for r in rows:
        found = check_emotion(r["context"])
        if found:
            issues.append({
                "candidate": r["candidate"], "set_id": r["set_id"],
                "pair_id": r["pair_id"], "condition": r["condition"],
                "words": found, "context": r["context"],
            })

    if issues:
        print(f"WARNING: {len(issues)} emotion-word hits:")
        for iss in issues:
            print(f"  [{iss['candidate']}/{iss['set_id']}/{iss['condition']}/{iss['pair_id']}] "
                  f"{iss['words']}: {iss['context'][:60]}")
    else:
        print("Emotion check passed: 0 hits.")

    csv_path = OUT_DIR / "scenarios_v6.csv"
    fieldnames = ["candidate", "set_id", "pair_id", "condition", "context"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    md5 = hashlib.md5(csv_path.read_bytes()).hexdigest()
    (OUT_DIR / "scenarios_v6.md5").write_text(md5 + "\n")

    issues_path = OUT_DIR / "emotion_check_v6.json"
    issues_path.write_text(json.dumps(issues, indent=2, ensure_ascii=False))

    print(f"\nRows: {len(rows)}")
    print(f"  high/low pairs: {sum(1 for r in rows if r['condition'] in ('low','high'))}")
    print(f"  medium:         {sum(1 for r in rows if r['condition'] == 'medium')}")
    print(f"CSV:  {csv_path}")
    print(f"MD5:  {md5}")


if __name__ == "__main__":
    main()
