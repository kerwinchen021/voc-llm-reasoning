## Direct plan-classification development

Frozen training-only screen: 512 questions, four repeats per action, six outer and four inner question folds. Six classifiers and eight prices use the observed prefix and frozen features only. Labels select the best observed accuracy/cost utility; no future answer or gold enters predictors.

All six outer folds fail the feasibility condition and fall back to the best fixed plan. Selected, quality-only and fixed controls all obtain 71.630859% accuracy and 575.301270 full tokens. Accuracy gain and token saving are both zero. The required +0.5 pp / 5% gate fails. No new validation questions or GPU were used.

This reused development result is not independent confirmation. `DIAGNOSTIC.json` preserves every candidate, fold, decision and question outcome summary; `model.joblib` contains the final fallback model.
