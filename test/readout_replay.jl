# SPDX-License-Identifier: MIT OR Apache-2.0

using Random: Xoshiro
using LinearAlgebra: I, mul!, norm
using Test

@testset "Single-neuron readout only clamps" begin
    W = reshape(Float32[0.25, -0.5, 2, -2], 4, 1)
    LiquidCortex._readout_hebbian_update!(
        W, Float32[1, -1, 1, -1], Float32[3], 0.1f0, 1f0)
    @test vec(W) == Float32[0.25, -0.5, 1, -1]
end

@testset "Readout replay on seeded binary spikes" begin
    # CPU fixture: threshold a leaky input projection with independent noise.
    rng = Xoshiro(1494)
    n, ticks = 64, 4000
    u = randn(rng, Float32, ticks)
    gain = randn(rng, Float32, n)
    X = zeros(Float32, n, ticks)
    state = zeros(Float32, n)
    trace = zeros(Float32, n)
    W = randn(rng, Float32, 1, n) .* sqrt(2f0 / n)
    initial = copy(W)
    output = zeros(Float32, 1)
    for t in 1:ticks
        state .= 0.6f0 .* state .+ gain .* u[t]
        s = view(X, :, t)
        s .= state .+ randn(rng, Float32, n) .> 0
        trace .= 0.95f0 .* trace .+ s
        if 200 < t <= 3000 && t % 10 == 0
            LiquidCortex._readout_hebbian_update!(
                W, output, trace, LiquidCortex.ETA, LiquidCortex.W_MAX)
        end
        mul!(output, W, s)
    end
    @test all(isfinite, W)
    @test maximum(abs, W) <= LiquidCortex.W_MAX
    @test any(W .< initial) && any(W .> initial)
    @test count(==(LiquidCortex.W_MAX), W) < n

    train = 201:3000
    held = 3001:ticks
    A = X[:, train]
    ridge = (A * A' + 1f0I) \ (A * u[train .- 1])
    target = u[held .- 1]
    score(w) = 1 - sum(abs2, target - X[:, held]' * vec(w)) /
                   sum(abs2, target .- sum(target) / length(target))
    @test score(ridge) > max(0.1, score(initial))
    delta = W - initial
    @info "Readout replay" signed=extrema(delta) relative=norm(delta)/norm(initial) saturated=count(==(LiquidCortex.W_MAX), W)
    @info "Held-out delay-1 R²" frozen=score(initial) experimental=score(W) ridge=score(ridge)
end

if LiquidCortex._cuda_available[]
    @testset "Delay-1 ridge on logged SparseBrain spikes" begin
        cfg = BrainConfig(; N=64, conn_prob=0.1, rng=Xoshiro(1494), refrac_t=1)
        brain = SparseBrain(5f0; n_in=1, n_out=1, cfg=cfg)
        try
            frozen = Array(brain.W_out)
            recurrent = Array(brain.W.nzVal)
            u = randn(Xoshiro(1495), Float32, 1024)
            X = Matrix{Float32}(undef, cfg.N, length(u))
            for t in eachindex(u)
                step!(brain, Float32[20 * u[t]])
                X[:, t] = spikes(brain)
            end
            @test Array(brain.W_out) == frozen
            @test Array(brain.W.nzVal) == recurrent
            A = X[:, 65:768]
            w = (A * A' + 1f0I) \ (A * u[64:767])
            B = X[:, 769:end]'
            y = u[768:end-1]
            variance = sum(abs2, y .- sum(y) / length(y))
            # GPU spike streams vary. Compare quality on the seeded CPU fixture.
            ridge_prediction = B * w
            frozen_prediction = B * vec(frozen)
            @test all(isfinite, ridge_prediction)
            @test all(isfinite, frozen_prediction)
            ridge_score = 1 - sum(abs2, ridge_prediction - y) / variance
            frozen_score = 1 - sum(abs2, frozen_prediction - y) / variance
            @info "SparseBrain delay-1 R²" ridge_score frozen_score
        finally
            free!(brain)
        end
    end
end
