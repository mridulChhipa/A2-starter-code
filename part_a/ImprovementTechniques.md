# Improvement Techniques for the Part A Agent

## 1. State representation
- **Integer indices instead of tuples.** Each ship cell, each pirate-region cell and each treasure subset gets an integer ID. States are no longer nested tuples looked up by hashing.
- **Bitmask for treasures.** The set of remaining treasures is a small integer (bit *i* means treasure *i* is still there). Collecting a treasure is a bit operation instead of rebuilding a tuple.
- **Only valid positions.** The ship's range is limited to cells it can actually reach from the start, and each pirate's range is limited to its own region. Land, sealed-off water and impossible pirate positions never enter the table.
- **One dense table.** The value function is a single multi-dimensional array (treasure set × ship × pirate 1 × pirate 2) instead of a hash map. That makes whole-table operations possible.

## 2. Factoring the transition model (the main algorithmic win)
- **Independent movers.** The ship, pirate 1 and pirate 2 move independently. The only things linking them (collision, reaching the fort, collecting a treasure) depend on the *next* positions only.
- **Three-stage backup.** Instead of listing all 4 × 4 × 4 joint outcomes for each action, one backup is split into stages:
  1. **Outcome value:** for every possible next position, compute the immediate reward plus the discounted future value. Terminal outcomes get only their reward.
  2. **Expectation over pirates:** each pirate's movement becomes a small transition matrix (region size × region size). Averaging over both pirates' moves is then two matrix multiplications for the whole state space.
  3. **Expectation over wind:** the ship's noisy move is handled last, by looking up each cell's four possible landing cells.
- **Cost drops from a product to a sum.** Work per state goes from (actions × ship outcomes × pirate 1 outcomes × pirate 2 outcomes) to roughly (ship outcomes + pirate region sizes).

## 3. Precomputing everything static
Everything that doesn't change between sweeps is built once, before training:
- a ship successor table (where each cell leads under each direction, including "stay put" when blocked);
- the two pirate transition matrices;
- a table of which treasure set results when the ship lands on a given cell;
- the treasure reward earned for each (treasure set, cell);
- masks for collision and for the fort.

The terminal and reward logic is folded into two fixed arrays: a multiplier (γ where the episode continues, 0 where it ends) and an additive reward constant. Each sweep then applies the whole reward model with one multiply and one add, with no branching.

## 4. Cheaper maximum over actions
- **Same outcomes for every action.** All four actions reach the same four landing cells and differ only in how much weight they put on each. The chosen direction gets probability `ps`; the others get `(1-ps)/3` each.
- **Rewrite as a sum plus one term.** Each action's value equals (common share × sum over all outcomes) plus (extra weight × the outcome in the chosen direction).
- **So no separate Q-values are needed.** The best action's value is the common sum plus the extra weight times the best single outcome. Use the worst single outcome instead if `ps < 0.25`, because the extra weight is then negative.

## 5. Changing how the iteration is organized
- **Whole-table updates.** Value iteration now updates the entire table at once (synchronous / Jacobi) with array operations. The old version walked states one by one in the interpreter (in-place / Gauss-Seidel).
- **No state ordering.** The state list and the sort by distance to the goal are gone. The episodes end quickly (fort or pirate), so plain whole-table sweeps converge in about 50–400 iterations.
- **No masking of impossible states.** States like "ship on the fort" or "ship on a pirate" are computed but never read as continuing states, because the terminal masks overwrite them. Skipping the filter is cheaper than applying it.
- **Convergence check on the whole table.** It's the largest absolute change across the entire table, computed as one array operation per sweep.

## 6. Time-budget handling
- **One clock check per sweep,** instead of every few hundred states.
- **Predictive stopping.** The last sweep's duration is used to predict whether another sweep fits, so training stops before overrunning the deadline.
- **Guaranteed policy.** The policy is always extracted before returning, so there is a valid policy even if the time runs out.

## 7. Faster action selection
- **Policy computed once.** After training, the best action for every state is computed in one pass and stored as a compact integer table.
- **Constant-time lookup.** `get_action` maps the observed positions and treasures to indices and reads the stored answer. It no longer redoes the 64-outcome expectation on every call.

## 8. Small supporting fixes
- **Faster BFS.** The pirate-region search now uses a proper queue and marks cells as visited when they are added. This avoids slow pop-from-front and duplicate entries.
- **Reward fix.** The model now follows the simulator's rule that a pirate collision gives only step + pirate reward (no treasure or fort bonus). This affects correctness, not speed. Because of it, the predicted values match the simulator's measured returns.
