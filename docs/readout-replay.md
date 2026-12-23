# RM-1494 readout replay

Run `julia --project --pkgimages=no test/runtests.jl`. The CPU replay in
`test/readout_replay.jl` exercises the production readout update on a small
synthetic spike stream, independently of CUDA. For the baseline, run the same
test file with the package at `91a2985`. The signed-change and saturation
assertions fail there.

Julia 1.13.4, Xoshiro(1494), 64 binary units, 200 ticks of washout, 280
updates (ticks 210–3000), then 1000 held-out ticks without updates.
The input is Gaussian. Thresholded noisy leaky projections supply the spikes.
All readouts use the same spikes. Ridge uses penalty 1 and predicts the
previous input. Relative change is the Frobenius norm of the weight change
divided by the initial norm.

| Readout | Min / max weight change | Relative change | At +1 | Held-out delay-1 R² |
|---|---:|---:|---:|---:|
| Frozen Xavier | 0 / 0 | 0 | 0/64 | −0.092 |
| Previous positive gate | +0.591 / +1.381 | 6.299 | 64/64 | −1071.823 |
| Experimental signed, centered | −0.297 / +0.338 | 1.201 | 0/64 | −10.112 |
| Offline ridge | — | — | — | 0.194 |

Removing the one-way update prevented saturation in this replay, but the
experimental rule still underperformed frozen weights. It is off by default.
These scores describe the CPU fixture only. The CUDA test separately logs
real `SparseBrain` spikes via `spikes(brain)`, checks frozen weights and
compares ridge with the initial readout on a chronological holdout.

On an RTX 5080 (Julia 1.13.4), the CUDA test scored −0.048 for ridge and
−0.117 for frozen Xavier. Ridge beat the random readout, but neither beat
a constant held-out mean. This comparison does not establish useful memory.
