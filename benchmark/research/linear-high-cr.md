# Linear-angle high-compression experiment

This independent variant starts at `88931a9`; the current q98/retry90 version
remains frozen. Configure with `linear-high-cr-dynamic` after loading the pinned
DTK environment. The research settings match the frozen current build except
`COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=OFF`.

Measured compression angles add directly. Remaining-stage shares and forecasts
use the existing linear branches. Dynamic proposals, budget search, q98,
retry90, norm rescue, invalid recovery, the fixed response selector, terminal
raw-H centering, and scan/sync optimization remain unchanged. No reference data
enters proposal or candidate selection. No new seed or packet search is added.

The interval `exp(L_lower)*cos(sum(alpha))^2 <= overlap_squared <= exp(L_upper)`
is conditional on conservative local quality bounds and exact unitary gates,
or separately certified gate error allowances. The present quality reductions
and FP32 gates do not supply that complete certificate. This is therefore not
an unconditional end-to-end H guarantee. Independent FP64 basic-H verification
remains mandatory; failures are retained.

The focused `linear_angle_control` CPU target tests aligned rotations that RSS
would wrongly admit, linear remaining-angle shares, rejection/exact-fallback
ledger behavior, and a real rounded terminal gain. GPU validation is separate.
