"""Model analysis: score a list of models on the official server and compare them.

runner.py       runs, times and scores the models, saves the results, and can be run as a script
local_check.py  the local self-supervised check (no server) of the non-ML models
tables.py       turns the scores into comparison tables (each metric as an error, ratios to a reference)
plots.py        the comparison plots used by notebooks 03_method_comparison and 04_mask_specific_vs_best
"""
