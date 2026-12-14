# Where terminal RESTART helps

We compare two disjoint draws of VERIFY and RESTART on the same 123
previously registered reasoning states. The correctness advantage of
RESTART has a Pearson correlation of 0.79 across draws. Of the 20
draw-directions where the selection draw favors RESTART, it wins in 14
held-draw comparisons and ties in six. The 14 directions come from seven
states where RESTART wins on both draws. Switching on that label gains
5.69 percentage points [1.74, 9.84] among the selected states. The label
requires observing both outcomes and their correctness.

An observable rule calls RESTART only if VERIFY returns no legal answer
choice. Recombining the saved branches on the earlier 512-question panel,
34 such calls add 2,315 generated tokens and recover five correct answers.
Across both inference seeds and both branch draws, this is +0.244 points
[+0.049, +0.537] and 1.13 additional tokens per question. The five recovered
answers occur in states where the learned Softmax probability was between
0.4 and 0.6. The rule was originally selected using separate earlier
panels. The 896-question registered run executes the complete cascade and
records its wall time.

An early-stop replay on the two earlier development panels tested stopping
as soon as the first valid boxed choice appeared. It preserved all saved
grades but removed just 0.90 and 1.09 generated tokens per question. The
small potential savings keep the focus on shortening CONTINUE and avoiding
full model generation when a verified symbolic route is available.

- [Hash-checked repeat and validity results](../outputs/stochastic-mathqa-validation-stochastic-rescues-v1-metal/REPEAT_AND_VALIDITY_AUDIT.json)
- [Matched terminal action comparison](P28_MEASURED_STOCHASTIC_RESCUES.md)
