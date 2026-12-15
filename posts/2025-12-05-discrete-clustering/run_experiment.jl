# Fits every method to every seed and writes results.toml, which the post
# draws its figures from. Rerun it after changing sparsemax.jl:
#
#     julia --project=. --threads=6 run_experiment.jl
#
# It takes about 45 minutes on six threads. Pass seeds and draws to try it
# out quickly, for example `run_experiment.jl 2 50`; that writes
# results-trial.toml and leaves the real results alone.

include("sparsemax.jl")
LinearAlgebra.BLAS.set_num_threads(1)

n_seeds = parse(Int, get(ARGS, 1, "12"))
draws = parse(Int, get(ARGS, 2, "500"))
trial = !isempty(ARGS)

elapsed = @elapsed rows = run_experiment(1:n_seeds; draws)
path = trial ? joinpath(@__DIR__, "results-trial.toml") : RESULTS_PATH
save_results(rows; draws, path)
println("$(n_seeds) seeds, $(draws) draws, $(round(elapsed / 60; digits = 1)) minutes on $(Threads.nthreads()) threads -> $(basename(path))")
