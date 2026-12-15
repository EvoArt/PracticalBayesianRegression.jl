# Choose sampler settings

The defaults are Stan's and brms's: 4 chains of 2000 iterations, half of them
warm-up, a target acceptance rate of 0.8, a maximum tree depth of 10 and a
diagonal mass matrix. They suit most models. This page covers the settings to
change when a fit reports problems or is slow.

## Run chains in parallel

Chains run on separate threads. Start Julia with as many threads as chains:

```
julia -t 4
```

With one thread the chains run one after another. Check with
`Threads.nthreads()`.

## Divergent transitions

A warning such as "There were 12 divergent transitions after warmup" means
the sampler met regions of the posterior it could not follow, and the draws
may be biased. Raise the target acceptance rate, which makes the sampler
take smaller steps:

```julia
fit = brm(f, df; delta = 0.95)
```

If divergences remain, the model is usually the cause: weakly identified
parameters, or a funnel between a group-level standard deviation and its
effects when there are few groups or little data per group. Tighter priors
on the standard deviations often help.

If the groups are instead large, so that the data say a lot about each one,
try [centred effects](@ref centred-effects).

## [Centred group-level effects](@id centred-effects)

By default group-level effects are sampled in brms's non-centred form: the
sampler works with standard normal variables, and the effects are those times
the standard deviation. That suits few observations per group. When each group
has many, the standard deviation, the intercept and every group's variable have
to move together to leave the effects where the data put them. The sampler then
takes many small steps, and the intercept, the standard deviations and the
coefficients of group-level predictors mix slowly (low effective sample sizes,
R-hat above 1.01).

`centred = true` samples each group's total instead: its effect plus the
intercept, the group-level predictors and the effects of any larger group it
belongs to.

```julia
fit = brm(@bf(y ~ x + (1 | site)), df; centred = true)
```

To centre only some terms, name their grouping factors, as they appear in the
`sd_<name>__` parameters. A typical case is many well-observed sites within a
few regions:

```julia
fit = brm(@bf(y ~ x + (1 | site) + (1 + x | region)), df; centred = ["site"])
```

How much it helps depends on how well the data determine each group. In a
binomial model of 17,105 pairs among some 750 communities in 5 studies,
`(1 + x | study) + (1 | mm(i, j))`, the non-centred form ran into the maximum
tree depth on every iteration (1023 steps per draw). Centring the communities
took about 250 steps per draw, and the effective sample size of the
coefficient of `x` per draw rose fourfold. With 60 binary observations in each of 30
groups, it took about 1.8 times fewer steps.

Multi-membership terms are named by their factors run together:
`(1 | mm(i, j))` is `"mmij"`.

- The model, its priors, the parameter names and the posterior are the same
  either way: the draws are stored as the usual effects `r_<name>[level,term]`. Only the sampling changes, so fits can be compared directly.
- Centre terms with many observations per level. Keep the default for terms
  with few levels or little data per level, where the centred form has the
  funnel that causes divergent transitions.
- It applies to the package's own sampler. With `sampler = :advancedhmc` and the
  approximate algorithms, centred terms are sampled as plain effects around zero.
- Model binaries and the code from `turing_code` and `pb_code` are written in
  the non-centred form. (For a centred fit, the last two fall back to the
  package's own log density.)

## Maximum tree depth

If many iterations hit the maximum tree depth (see
`nuts_params(fit)["treedepth__"]`), sampling is inefficient but not biased.
Raise the limit with `max_depth = 12`; often reparameterising or rescaling
the predictors helps more.

## Dense mass matrix

During warm-up the sampler learns the scale of each parameter (a diagonal
mass matrix). With `metric = :dense` it also learns their correlations, at
the cost of more work per step:

```julia
fit = brm(f, df; metric = :dense)
```

Whether that pays off depends on the model. In comparisons of effective
sample size per second over 19 models with up to about 100 parameters,
five runs each:

| Model | dense / diagonal |
|:------|:-----------------|
| gaussian, random intercepts (50 groups) | 3.6 |
| gaussian, random intercepts and slopes | 1.9 |
| gaussian, crossed random intercepts | 2.3 |
| Poisson, random intercepts | 3.0 |
| binomial, random intercepts | 4.0 |
| beta, random intercepts | 5.2 |
| Student-t, distributional, zero-inflated, hurdle | 1.2 to 1.6 |
| fixed effects only, few parameters | about 1 |
| Bernoulli, random intercepts | 0.55 |
| 50 population-level coefficients | 0.59 |
| ordinal, random intercepts | about 1 |

So:

- Try `metric = :dense` for multilevel models with a moderate number of
  parameters and for models with correlated parameters (distributional
  models, families with several parameters).
- Keep the default for models with many coefficients (with hundreds or
  thousands of parameters, the warm-up cannot estimate a dense matrix well and
  each step costs more), and for Bernoulli multilevel models.
- When it matters, compare: fit both and look at the effective sample sizes
  and the sampling time printed with the summary.

## Warm-up and number of draws

The defaults give 4000 draws, plenty for means and 95% intervals. For tail
quantities or Bayes factors, run more iterations (`iter = 4000`). Thinning
(`thin`) only discards information; use it to save memory.

## Initial values

Chains start at values drawn uniformly from (-2, 2) on the unconstrained
scale. If initialisation fails ("no finite log density in 100 random
initialisations"), narrow the range with `init = 0.5`, or check the priors
and data for impossible values.

## Reproducibility

`seed = 1` makes a fit reproducible: the same seed, data and settings give
the same draws, with or without threads.

## Other samplers

`sampler = :advancedhmc` uses AdvancedHMC.jl's NUTS on the same log density,
and any `AdvancedHMC.AbstractHMCSampler` can be passed. The package's own
NUTS is the default because it was faster in every comparison.
