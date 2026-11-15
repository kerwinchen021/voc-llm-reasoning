# Causal trajectory representation screen

Frozen before feature acquisition. Reuses the exact 512 audited training prefixes and existing repeated labels, without generating any new answers. Five blocks summarize the last-layer last token, last-layer prefix mean, change between prefix halves, middle-layer prefix mean, and final-minus-middle mean. Prompt positions and all future outputs are excluded. The last-token block must replay the original cache before training answers are scored.

Seventeen candidates are compared using six outer and four inner question folds. Vocabulary is not used; centering/scaling is fold-local. The 5% predictive improvement and positive utility gates remain unchanged. A positive training result would require fresh validation; the previously scored 128 questions cannot serve that role.
