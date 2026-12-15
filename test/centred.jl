# `centred`: θ holds the group-level effects r instead of the standardised z. The
# two forms must be the same posterior, so every test here compares them.
@testset "centred group-level effects" begin
    rng = Xoshiro(31)
    # move a point of the non-centred model to the centred one; returns it and
    # log |dr / dz| (over the blocks' owners: members of a shared ID alias one block)
    function centre_point(ld, θ)
        θc = copy(θ); lj = zero(eltype(θ))
        for p in PG._linpreds(ld.preds), gb in p.groups
            PG._owns(gb) || continue
            q, J = PG._q(gb), PG._J(gb)
            θc[gb.z] = vec(PG._group_R(gb, θ))
            lj += J * sum(θ[gb.sd])
            PG._has_corr(gb) && (lj += J * sum(log, diag(first(PG._cholcorr(θ[gb.corr], q)))))
            PG._student(gb) && (lj += q * sum(log, last(PG._dfm(gb, θ))))
            PG._hascov(gb) && (lj += q * sum(log, diag(gb.Lcov)))
        end
        return θc, lj
    end
    cases = [c for c in GRAD_CASES if any(d -> !isempty(d.rhs.groups), bf(c[2]).dpars)]
    @test length(cases) > 10
    @testset "$name" for (name, f, fam) in cases
        pr = [prior("normal(0, 2)"; class=:b)]
        ld, _ = build_model(f, TD; family=fam, prior=pr)
        lc, _ = build_model(f, TD; family=fam, prior=pr, centred=true)
        @test lc.dim == ld.dim && variables(lc) == variables(ld)
        consts = Float64[]
        for _ in 1:3
            θ = 0.5 .* randn(rng, ld.dim)
            v, g = LDP.logdensity_and_gradient(lc, θ)
            @test v ≈ LDP.logdensity(lc, θ) rtol = 1e-10
            @test g ≈ ForwardDiff.gradient(t -> LDP.logdensity(lc, t), θ) rtol = 1e-8 atol = 1e-8
            # the change of variables: p_c(r) |dr/dz| = p(z), up to a constant
            θc, lj = centre_point(ld, θ)
            push!(consts, LDP.logdensity(lc, θc) + lj - LDP.logdensity(ld, θ))
            @test constrain(lc, θc) ≈ constrain(ld, θ)
        end
        @test consts ≈ fill(consts[1], 3) atol = 1e-7
    end

    @testset "choosing the terms" begin
        f = @bf(yp ~ x + (1 + x | g) + (1 | h))
        flags(c) = [gb.centred for gb in build_model(f, TD; family=poisson(), centred=c)[1].preds[1].groups]
        @test flags(false) == [false, false] && flags(true) == [true, true]
        @test flags("g") == flags(["g"]) == flags(:g) == [true, false]
        @test flags(["h", "g"]) == [true, true]
        @test_throws ArgumentError flags("site")
        @test_throws ArgumentError build_model(@bf(yg ~ x), TD; centred="g")
        # a mixture of the two forms has the right gradient
        ld, _ = build_model(f, TD; family=poisson(), centred=["g"])
        θ = 0.5 .* randn(rng, ld.dim)
        @test last(LDP.logdensity_and_gradient(ld, θ)) ≈ ForwardDiff.gradient(t -> LDP.logdensity(ld, t), θ) rtol = 1e-8
        g = zeros(ld.dim)
        logdensity_and_gradient!(g, ld, θ)
        @test (@allocated logdensity_and_gradient!(g, ld, θ)) == 0
    end

    @testset "Float32" begin
        for (f, fam) in ((@bf(yg ~ x + (1 + x | g)), gaussian()),
                         (@bf(yp ~ x + (1 + x | gr(g, dist = "student"))), poisson()))
            ld, _ = build_model(f, TD; family=fam, T=Float32, centred=true)
            ld64, _ = build_model(f, TD; family=fam, centred=true)
            @test Base.return_types(logdensity_and_gradient!, (Vector{Float32}, typeof(ld), Vector{Float32})) == [Float32]
            θ = 0.3f0 .* randn(rng, Float32, ld.dim)
            v, g = LDP.logdensity_and_gradient(ld, θ)
            v64, g64 = LDP.logdensity_and_gradient(ld64, Float64.(θ))
            @test v isa Float32
            @test v ≈ v64 rtol = 1e-4
            @test g ≈ g64 rtol = 1e-3 atol = 1e-3
        end
    end

    # the change of variables NUTS samples in (centring.jl), written out generically
    function unshear_generic(shears, x)
        θ = copy(x)
        for s in shears
            f = s.W * θ[s.src]
            for p in s.parents
                f = f .+ p.W * vec(PG._group_R(p.gb, θ))
            end
            θ[s.z] = θ[s.z] .- f
        end
        return θ
    end
    @testset "sampler's change of variables: $name" for (name, f, fam, c) in (
            ("one term", @bf(yg ~ x + (1 | g)), gaussian(), true),
            ("intercepts and slopes", @bf(yg ~ x + z + (1 + x | g)), gaussian(), true),
            ("non-centred coarser group", @bf(yg ~ x + (1 | gh) + (1 + x | h)), gaussian(), ["gh"]),
            ("centred coarser group", @bf(yg ~ x + (1 | gh) + (1 + x | h)), gaussian(), true),
            ("three levels", @bf(yp ~ x + (1 | ug) + (1 + x | g) + (1 | h)), poisson(), ["ug", "g"]),
            ("multi-membership", @bf(yp ~ x + h + (1 | mm(g, g2)) + (1 | h)), poisson(), ["mmgg2"]),
            ("student", @bf(yg ~ x + (1 | gr(gh, dist = "student")) + (1 | h)), gaussian(), ["gh"]),
            ("distributional", @bf(yg ~ x + (1 | g), sigma ~ z + (1 | g)), gaussian(), true))
        ld, _ = build_model(f, TD; family=fam, prior=[prior("normal(0, 2)"; class=:b)], centred=c)
        sh = PG._shears(ld, Float64)
        @test length(sh) == sum(gb.centred for p in PG._linpreds(ld.preds) for gb in p.groups)
        grad = PG._ShearedGradient(ld, sh, zeros(ld.dim))
        for _ in 1:3
            x = 0.4 .* randn(rng, ld.dim)
            θ = PG._unshear!(sh, copy(x))
            @test θ ≈ unshear_generic(sh, x)
            @test PG._shear!(sh, copy(θ)) ≈ x
            g = zeros(ld.dim)
            lp = x -> LDP.logdensity(ld, unshear_generic(sh, x))
            @test grad(g, x) ≈ lp(x) rtol = 1e-10
            @test g ≈ ForwardDiff.gradient(lp, x) rtol = 1e-8 atol = 1e-8
        end
    end

    @testset "what the totals hold" begin
        # a predictor constant within the levels goes into the totals whole; the split of a
        # multi-membership pair is half each
        lev = repeat(1:8, inner=10); xl = randn(rng, 8)
        d8 = (; y=randn(rng, 80), x=xl[lev], g=string.("g", lev))
        ld, _ = build_model(@bf(y ~ x + (1 | g)), d8; centred=true)
        s = only(PG._shears(ld, Float64))
        @test s.W ≈ [ones(8) xl .- mean(xl)] atol = 1e-5
        # pinned and bounded coefficients are not θ entries a total could use
        lb, _ = build_model(@bf(y ~ x + (1 | g)), d8; centred=true, prior=[prior("normal(0, 1)"; class=:b, lb=0)])
        @test length(only(PG._shears(lb, Float64)).src) == 1
        lp, _ = build_model(@bf(y ~ x + (1 | g)), d8; centred=true, prior=[prior("constant(1)"; class=:b)])
        @test length(only(PG._shears(lp, Float64)).src) == 1
    end

    # many observations per level: the case centring is for
    J, n = 30, 60
    g = repeat(1:J, inner=n); x = repeat(randn(rng, J), inner=n)
    re = 0.8 .* randn(rng, J)
    d = (; y=[Int(rand(rng) < 1 / (1 + exp(-(0.3 + 0.5x[i] + re[g[i]])))) for i in eachindex(g)], x, g=string.("g", lpad.(g, 2, '0')))

    @testset "same posterior" begin
        kw = (family=bernoulli(), prior=[prior("normal(0, 2)"; class=:b)], chains=4, iter=3000, warmup=1000, delta=0.9)
        f0 = brm(@bf(y ~ x + (1 | g)), d; kw..., seed=1)
        f1 = brm(@bf(y ~ x + (1 | g)), d; kw..., seed=2, centred=true)
        for v in ("b_Intercept", "b_x", "sd_g__Intercept", "r_g[g01,Intercept]", "r_g[g30,Intercept]")
            a, b = vec(draws(f0, v)), vec(draws(f1, v))
            @test abs(mean(a) - mean(b)) < 0.15 * std(a)
            @test 0.85 < std(b) / std(a) < 1.15
        end
        # predictions (observed and new levels) use the effects, whichever way they were sampled
        @test mean(posterior_epred(f1)) ≈ mean(posterior_epred(f0)) atol = 0.01
        E = posterior_epred(f1; newdata=(; x=[0.0], g=["new"]), allow_new_levels=true, sample_new_levels=:gaussian)
        @test size(E) == (ndraws(f1), 1) && all(isfinite, E)
        # refits keep the choice, and can change it
        @test update(f1; chains=1, iter=200, warmup=100).density.preds[1].groups[1].centred
        @test !update(f1; chains=1, iter=200, warmup=100, centred=false).density.preds[1].groups[1].centred
        # the marginal likelihood does not depend on the parameterisation
        @test bridge_sampler(f1) ≈ bridge_sampler(f0) atol = 0.3
    end

    @testset "cheaper where the data pin each level down" begin
        # 100 observations per level, residual sd a tenth of the levels' spread
        lev = repeat(1:30, inner=100); xl = randn(rng, 30); rl = randn(rng, 30)
        ds = (; y=1 .+ 0.5 .* xl[lev] .+ rl[lev] .+ 0.1 .* randn(rng, 3000), x=xl[lev], g=string.("g", lev))
        steps(c) = sum(nuts_params(brm(@bf(y ~ x + (1 | g)), ds; chains=2, iter=800, seed=4, centred=c))["n_leapfrog__"])
        @test steps(true) < steps(false) / 4
    end

    @testset "bridge constant with gr(cov = A)" begin
        f = @bf(yg ~ x + (1 + x | gr(g, cov = ACOV)))
        pr = [prior("normal(0, 2)"; class=:b)]
        ld, _ = build_model(f, TD; prior=pr)
        lc, _ = build_model(f, TD; prior=pr, centred=true)
        θ = 0.5 .* randn(rng, ld.dim)
        θc, lj = centre_point(ld, θ)
        @test LDP.logdensity(lc, θc) + PG._log_normconst(lc) + lj ≈ LDP.logdensity(ld, θ) + PG._log_normconst(ld)
    end

    @testset "multivariate, with an ID across responses" begin
        f = @bf(yg ~ x + (1 | p | g)) + @bf(ya ~ z + (1 | p | g) + (1 | h))
        m0, _ = build_mv_model(f, TD)
        mc, _ = build_mv_model(f, TD; centred=["g"])
        @test variables(mc) == variables(m0)
        @test [gb.centred for s in mc.subs for p in PG._linpreds(s.preds) for gb in p.groups] == [true, true, false]
        gr = zeros(mc.dim)
        θ = 0.4 .* randn(rng, mc.dim); θ2 = θ .+ 0.1
        v = logdensity_and_gradient!(gr, fresh_workspace(mc), θ)
        @test gr ≈ ForwardDiff.gradient(t -> LDP.logdensity(mc, t), θ) rtol = 1e-8 atol = 1e-8
        v2 = logdensity_and_gradient!(gr, fresh_workspace(mc), θ2)
        @test v2 - v ≈ LDP.logdensity(mc, θ2) - LDP.logdensity(mc, θ) atol = 1e-8
        @test_throws ArgumentError build_mv_model(f, TD; centred="nope")
    end

    @testset "generated code" begin
        # the explicit code writes the non-centred form; a centred model gets the density fallback
        @test !isempty(pb_code(@bf(yg ~ x + (1 | g)), TD; centred=true).fallback)
        @test isempty(pb_code(@bf(yg ~ x + (1 | g)), TD).fallback)
    end
end
