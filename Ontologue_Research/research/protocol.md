# Refinement protocol

1. Reuse verified contemporary partitions and competitive-trained DGPRO anchor (`dgpro-max`).
2. Build train-only term profiles (frequency, depth, IA, support).
3. Fit `HierarchyRefinement` on a train subsample with masked conditional BCE on verified observed children.
4. Select refined vs anchor on development validation (`min_delta`).
5. Freeze winner; score audit independently; export compact metrics.
