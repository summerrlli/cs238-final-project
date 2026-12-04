# Issues in shared files

`BeliefPlanner.setup()` keeps its memoized values when the graph changes.
At the default delay, horizon, and reward configuration, a planner set up on
the default graph returned `30.536937837396493`. Setting up that same instance
again with only J3--J4 length changed from 3 to 5 returned the same value. A
fresh planner on the length-5 graph returned `29.553647756261853`. The
sensitivity runner creates a fresh planner for every setting.

The existing combiner validates the two v1 policy labels for its ablation
input. The v2 CSVs use the reserved v2 labels and are accompanied by their
own paired summaries. An integration that combines v1 and v2 should explicitly
handle both label sets.
