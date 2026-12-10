"""Fill both thresholds before starting Main.py.

Hamming distance = number of changed variables among SW, SCW, SCO, OT, SO, Ion
(integer 0..6, not one-hot distance or normalized distance). Compare discrete
recipe levels directly; this preserves the original six-variable convention.
Reward distance = absolute difference of consecutive measured final rewards.
Both comparisons are STRICT '<'. For example, Hamming threshold 1 accepts only
identical recipes. Three qualifying consecutive transitions need four new trials.
Historical CSV rows do not initialize the stopping streak, as their scoring
version and run identity may differ. This is not crash-resumable run state.
"""
HAMMING_THRESHOLD = None
REWARD_DISTANCE_THRESHOLD = None
REQUIRED_CONSECUTIVE = 3
