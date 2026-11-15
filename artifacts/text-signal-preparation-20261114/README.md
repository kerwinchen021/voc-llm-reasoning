# Prefix-text and direct-target diagnostic

Frozen before fitting, after earlier negative development results. Uses only the audited 512-question training set; never opens validation outcomes. Word/character TF-IDF and numeric/full-hidden features are fit within question folds. Direct correctness contrasts and complete costs replace projected joint-class outputs. Inner folds select utility at the fixed price; outer folds estimate performance. Original predictive-MSE and utility development gates remain unchanged. This jointly tests representation and objective changes, without causal attribution.

No new GPU inference. A positive training result would require a fresh validation roster. Raw and earlier negative results remain unchanged.
