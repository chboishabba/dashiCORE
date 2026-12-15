# LILA: from observed-context gains to free-running trajectory acquisition

Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
DASHI extension, categorical original-token carrier; no claim about original
continuous GELU.

Operator-reported 1ab52b03 native assay: 7285/16128 exact vs 7191/16128,
251 gain / 157 loss, 1298 disagreements. 56/81 acquired routes.
Pool mechanisms account for 1175 of 1298 interventions. 1426262 contexts,
1658789 target cells, 258048 training transitions; 4.84 s learn, 1.17 s
reopen. Context checkpoint 39 MB, credit 28 MB. Generation regression:
34/64 prompts repeated an 8-gram vs 12/64 base; unique token sum 4171 vs
4602. These are reported workstation metrics, not independently repeated
in the author environment.

Preserve the exact same frozen context classifier. A separate generation-only
policy looks at the actual generated sequence. A repeated 8-gram is recognized
from its full ordered token window, not a hash collision or arbitrary novelty
score. At recurrence, obtain alternative successors from retained original
contexts of length >=2, refuse one-off shallow successors, and rank by the
deepest supporting context, normalized target count, count, then token ID.
For a bounded forward horizon, continue each alternative using the original
causal reader. Change the output only if it strictly postpones the first
repeated 8-gram. A candidate lacking evidence is never introduced to force
novelty. If no viable original alternative exists, retain the greedy output.
Anticipatory probing is triggered by recurrence of an already generated
4-gram; immediate repetition is checked regardless. Horizons 0,1,4,8 are
predeclared; at most eight supported alternatives per repair.

Fit-shadow-only distributions and geometry are used for policy acquisition.
Up to 64 prompts in each original discovery/confirmation role, balanced
over asset groups. The selected horizon must improve repeated-window counts
in at least two groups, with more positive than negative groups, no increase
in repeated prompts and <=1 percentage point loss in observed two-token
context successor support and first-sixteen-token positional reference
matches. Select only on discovery, confirm only that proposal on role 1;
otherwise use original context greedy. The earlier route acquisition used
these same roles, so this is conditional policy confirmation, NOT an
independent unseen-data test of the complete model. Full-weld transfer and
development results remain measurements.

Use the frozen original context assay receipt:

    python scripts/x369_context_rollout_assay.py \
      --handoff /var/tmp/x369-resident-d22eaa71/handoff.json \
      --context-receipt /var/tmp/x369-context-residual-fresh/receipt.json \
      --output /var/tmp/x369-context-rollout-fresh

Optional --vocab displays decoded tokens using the original vocabulary,
never feeding decoded samples back into learning. Build only native Rust,
acquire the generation policy, seal its checkpoint before reading the
development stream for reporting. Compare baseline, frozen context greedy,
and selected rollout. Verify the old next-token score and repeated-output
controls are reproduced; report repeated prompts/windows, unique tokens,
observed context support, short reference continuation matches and repairs.
The selected generation policy is not the teacher-forced classifier; the
unchanged 7285 exact is not a claim that repaired outputs have that accuracy.
No guarantee of improved human-perceived quality, no GPU lowering yet.

Native commands: history-weld-context-rollout-acquire, -report, -generate.
Existing resident qualification branch remains unchanged. Rust tests written;
actual Rust execution is left to the workstation. No driver work or CI.
