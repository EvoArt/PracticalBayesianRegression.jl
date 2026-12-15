# =============================================================================
# Hierarchical centring of the group-level effects (brm's `centred` keyword)
#
# A centred block has its effects r in θ, not z = inv(diag(sd) L) r (density.jl). That
# removes the dependence between the effects and their sds, but not the one between
# the effects and the rest of the predictor: raise the intercept, lower every r_j by
# as much, and only the prior of r notices. With many observations per level this
# ridge is long and narrow, and so are those of group-level predictors and of the
# effects of coarser groups. The textbook centred form has none of them because its
# parameter is the level's total,
#
#     u_j = r_j + F_j,     F = the part of the predictor that is constant within a level.
#
# Here that is a change of variables at the sampler's door: NUTS moves u, every density
# evaluation sees r = u - F, and the draws are stored as r. So the density, the names
# and everything computed from a fit know nothing of it. It is a shear (r enters
# nothing that F depends on), so its Jacobian is 1 for ANY F: a poor F costs
# efficiency, never correctness.
#
# F is linear in the other effects of the same predictor: the intercept, b and the
# effects of groups with fewer levels (centred or not). Its matrix W is the least-
# squares projection of their design on the block's own, which is the level's value
# for a group-level predictor, the level's mean for an observation-level one, and
# the split over an observation's members for a multi-membership term.
# =============================================================================

# one non-centred coarser block as a source: its effects are r = diag(sd) L z
struct _ShearParent{T}
    gb::GroupBlock{T}
    W::Matrix{T}             # qJ x q_B J_B
    ws::GroupWS{T}
    gc0::Vector{T}
end
_ShearParent(gb::GroupBlock{T}, W) where {T} = _ShearParent{T}(gb, Matrix{T}(W), GroupWS{T}(gb), zeros(T, length(gb.corr)))

struct _Shear{T}
    z::UnitRange{Int}        # the block's effects in θ
    src::Vector{Int}         # θ indices F is linear in: intercept, b, centred coarser effects
    W::Matrix{T}             # qJ x length(src)
    parents::Vector{_ShearParent{T}}
    s::Vector{T}             # length(src) buffer
    f::Vector{T}             # qJ buffer
end
_fresh(s::_Shear{T}) where {T} = _Shear{T}(s.z, s.src, s.W, [_ShearParent(p.gb, p.W) for p in s.parents], copy(s.s), copy(s.f))

# the nonzero entries (column of the N x qJ design, value) of row i of a block's design
function _design_row!(cols, vals, gb::GroupBlock, i)
    empty!(cols); empty!(vals)
    q = _qm(gb)
    if _ismm(gb)
        for m in axes(gb.mmJ, 2), k in 1:q
            push!(cols, (gb.mmJ[i, m] - 1) * q + k); push!(vals, gb.mmW[i, m] * gb.mmZt[k, i, m])
        end
    else
        for k in 1:q
            push!(cols, (gb.idx[i] - 1) * q + k); push!(vals, gb.Z[i, k])
        end
    end
    return nothing
end

# a dense normal matrix is formed for the block and a dense W per source: above these
# sizes the source (or the block) is left out, and its ridge stays
const _SHEAR_MAX_EFFECTS = 5000
const _SHEAR_MAX_W = 2_000_000

# W solves (M'M + eps I) W = M'X: the projection of each source design X on the block's M.
# eps settles directions the data leave open (a level whose terms are collinear).
function _projection(gb::GroupBlock, N, Xs)
    n = _qm(gb) * _J(gb)
    A = zeros(n, n)
    Bs = [zeros(n, size(X, 2)) for X in Xs]
    cols = Int[]; vals = Float64[]
    for i in 1:N
        _design_row!(cols, vals, gb, i)
        for a in eachindex(cols), b in eachindex(cols)
            A[cols[a], cols[b]] += vals[a] * vals[b]
        end
        for (X, B) in zip(Xs, Bs), a in eachindex(cols)
            _add_row!(B, cols[a], vals[a], X, i)
        end
    end
    e = 1e-6 * max(tr(A) / n, 1e-12)
    for k in 1:n
        A[k, k] += e
    end
    C = cholesky!(Symmetric(A))
    return [C \ B for B in Bs]
end
_add_row!(B, t, v, X::AbstractMatrix, i) = (@views B[t, :] .+= v .* X[i, :]; nothing)
# a group block as a source: its sparse design, one row at a time
struct _BlockDesign{T}
    gb::GroupBlock{T}
    cols::Vector{Int}
    vals::Vector{Float64}
end
_BlockDesign(gb::GroupBlock{T}) where {T} = _BlockDesign{T}(gb, Int[], Float64[])
Base.size(d::_BlockDesign, k) = k == 2 ? _qm(d.gb) * _J(d.gb) : size(d.gb.Z, 1)
function _add_row!(B, t, v, d::_BlockDesign, i)
    _design_row!(d.cols, d.vals, d.gb, i)
    for (c, w) in zip(d.cols, d.vals)
        B[t, c] += v * w
    end
    return nothing
end

_sub_densities(ld::GLMDensity) = (ld,)
_sub_densities(ld) = hasproperty(ld, :subs) ? ld.subs : ()

# the shears of a density's centred blocks, coarsest block first: a finer block's F uses
# the coarser ones' r, never the reverse
function _shears(ld, ::Type{T}) where {T}
    out = _Shear{T}[]
    for sub in _sub_densities(ld), p in _linpreds(sub.preds)
        N = size(p.Xc, 1)
        usable(k) = !(k in sub.pinned || k in sub.ordered)
        blocks = sort([gb for gb in p.groups if gb.role == 0]; by=_J)
        for gb in blocks
            gb.centred && _q(gb) * _J(gb) <= _SHEAR_MAX_EFFECTS || continue
            src = Int[]; Xs = Any[]
            p.intercept > 0 && usable(p.intercept) && (push!(src, p.intercept); push!(Xs, ones(N, 1)))
            if !(p.bounded || p.hs.on || p.r2d2.on)        # (there b is not θ[p.b] itself)
                ks = findall(usable, p.b)
                isempty(ks) || (append!(src, p.b[ks]); push!(Xs, Float64.(p.Xc[:, ks])))
            end
            coarse = [b for b in blocks if _J(b) < _J(gb) && length(b.z) * length(gb.z) <= _SHEAR_MAX_W]
            lin = filter(b -> b.centred, coarse)
            for b in lin
                append!(src, b.z); push!(Xs, _BlockDesign(b))
            end
            par = filter(b -> !b.centred && !_student(b) && !_hascov(b) && all(usable, b.sd), coarse)
            append!(Xs, _BlockDesign.(par))
            isempty(Xs) && continue
            Ws = _projection(gb, N, Xs)
            nl = length(Ws) - length(par)
            W = nl == 0 ? zeros(length(gb.z), 0) : reduce(hcat, Ws[1:nl])
            push!(out, _Shear{T}(gb.z, src, Matrix{T}(W), [_ShearParent(b, w) for (b, w) in zip(par, Ws[(nl + 1):end])],
                                 zeros(T, length(src)), zeros(T, length(gb.z))))
        end
    end
    return out
end

# s.f = F(θ), θ being the density's point at least in every source of s
function _shear_f!(s::_Shear{T}, θ::AbstractVector{T}) where {T}
    @inbounds for (n, k) in enumerate(s.src)
        s.s[n] = θ[k]
    end
    mul!(s.f, s.W, s.s)
    for p in s.parents
        _group_forward!(p.ws, p.gb, θ)
        mul!(s.f, p.W, vec(p.ws.R), one(T), one(T))
    end
    return s.f
end

# sampler's point x -> density's point θ (in place)
function _unshear!(shears, θ)
    for s in shears
        f = _shear_f!(s, θ)
        @inbounds for (n, k) in enumerate(s.z)
            θ[k] -= f[n]
        end
    end
    return θ
end
# θ -> x, finest first: a block's sources must still be r when its F is computed
function _shear!(shears, θ)
    for s in Iterators.reverse(shears)
        f = _shear_f!(s, θ)
        @inbounds for (n, k) in enumerate(s.z)
            θ[k] += f[n]
        end
    end
    return θ
end

# d / dθ -> d / dx: with r = u - F(sources), each source gains -(dF/dsource)' d/dr
function _shear_pullback!(g::AbstractVector{T}, shears, θ) where {T}
    for s in Iterators.reverse(shears)
        gz = view(g, s.z)
        mul!(s.s, transpose(s.W), gz)
        @inbounds for (n, k) in enumerate(s.src)
            g[k] -= s.s[n]
        end
        for p in s.parents
            mul!(vec(p.ws.G), transpose(p.W), gz, -one(T), zero(T))
            _effects_pullback!(g, p, θ)
        end
    end
    return g
end

# p.ws.G = d / d r of a non-centred block -> its sd, correlation and z entries of g
# (no priors: the density has added them). p.ws holds L, M and R from _shear_f!.
function _effects_pullback!(g, p::_ShearParent{T}, θ) where {T}
    gb, gw = p.gb, p.ws
    G, q = gw.G, _q(gb)
    @inbounds for k in 1:q
        sd = exp(θ[gb.sd[k]]); d = zero(T)
        for j in axes(G, 2)
            d += G[k, j] * gw.R[k, j]
            G[k, j] *= sd
        end
        g[gb.sd[k]] += d
    end
    if _has_corr(gb)
        _ltg_add!(g, gb.z, gw.L, G)
        # _corr_value_grad! adds the prior's and the Jacobian's gradient, which do not
        # depend on A: the difference from A = 0 is the part wanted
        fill!(gw.A, zero(T))
        _corr_value_grad!(p.gc0, gw.A, view(θ, gb.corr), q, gb.lkj)
        _gzt!(gw.A, G, θ, gb.z)
        _corr_value_grad!(gw.gc, gw.A, view(θ, gb.corr), q, gb.lkj)
        @inbounds for (n, k) in enumerate(gb.corr)
            g[k] += gw.gc[n] - p.gc0[n]
        end
    else
        @inbounds for (n, k) in enumerate(gb.z)
            g[k] += G[n]
        end
    end
    return nothing
end

# the gradient function NUTS calls for a model with centred blocks
struct _ShearedGradient{D,T}
    ld::D
    shears::Vector{_Shear{T}}
    θ::Vector{T}
end
function (f::_ShearedGradient)(g, x)
    copyto!(f.θ, x)
    _unshear!(f.shears, f.θ)
    lp = logdensity_and_gradient!(g, f.ld, f.θ)
    _shear_pullback!(g, f.shears, f.θ)
    return lp
end
