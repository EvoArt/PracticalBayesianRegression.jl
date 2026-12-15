using PracticalBayesianRegression
using Test, Random, LinearAlgebra, Statistics, Printf
import ForwardDiff, LogDensityProblems, Distributions
const LDP = LogDensityProblems
const PG = PracticalBayesianRegression

include("testdata.jl")

@testset "PracticalBayesianRegression" begin
    include("formula.jl")
    include("design.jl")
    include("priors.jl")
    include("families.jl")
    include("gradients.jl")
    include("centred.jl")
    include("sampling.jl")
    include("predict.jl")
    include("multivariate.jl")
    include("codegen.jl")
    include("recipe.jl")
    include("plots.jl")
end
