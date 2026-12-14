# P5: prospective active allocation remains unestablished

The completed experiment is a masked offline acquisition replay, documented in `P5_ALLOCATION_REPLAY.md` and `artifacts/stochastic-allocation-replay-v1/`. It compares uniform, random, maximum uncertainty, small margin and decision-focused acquisition on already collected training outcomes, with three paired repeat orders and the original Q fitting procedure.

At the largest budget, decision-focused versus uniform changes development accuracy by +0.2604 pp, with a 95% interval [−0.6510,+1.1719], and adds 5.5130 inference tokens, interval [−20.8204,+31.3283]. All methods remain below the original70 greedy reference. The comparison does not establish a joint quality/efficiency improvement.

All hidden outcomes had already been physically generated. Revealing fewer outcomes in replay cannot be reported as prospective GPU savings. An actual active-collection claim still requires a frozen selection rule, newly generated selected counterfactuals, an equal realized acquisition-cost uniform comparator, complete fitting overhead and separate validation. Current evidence does not justify a large active-training campaign before the registered budget/reliability diagnostic is resolved.
