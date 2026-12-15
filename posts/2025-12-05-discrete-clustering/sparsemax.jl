# Models, baselines and scoring for this post.
#
# The page shows the regions marked `# region: name` ... `# endregion`, and
# draws its figures from results.toml, which run_experiment.jl writes with the
# code in this file. To work on it from a REPL started in this folder:
#
#     using Revise; includet("sparsemax.jl")
#     run_seed(1; draws = 50)      # a quick look at one seed

using Turing, Distributions, FillArrays, LinearAlgebra, Random, Statistics
using LogExpFunctions: logsumexp, softmax
using Logging: NullLogger, with_logger
using SHA: sha256
import Clustering
import TOML

const K = 5      # clusters every method is asked for; the data have three
const α = 0.5    # Sparsemax temperature

const SEPARATIONS = [
    (key = "high", label = "High separation (±2)", means = [[2.0, 2.0], [-2.0, -2.0], [2.0, -2.0]]),
    (key = "low", label = "Low separation (±1.25)", means = [[1.25, 1.25], [-1.25, -1.25], [1.25, -1.25]]),
]
separation(key) = only(s for s in SEPARATIONS if s.key == key)

# ---------------------------------------------------------------- data

# `n` points split evenly between spherical Gaussians centred on `means`,
# with the component each point came from.
function simulate_clusters(rng, means, n; variance = 0.5)
    n_per_cluster = n ÷ length(means)
    x = reduce(hcat, [rand(rng, MvNormal(m, variance * I), n_per_cluster) for m in means])
    x, repeat(eachindex(means); inner = n_per_cluster)
end

# The data for one seed: a dataset per separation. The data have their own
# random stream, so any seed's data can be drawn again without refitting.
function datasets(seed; n = 500)
    rng = Xoshiro(seed)
    [(; s.key, s.label, s.means, zip((:x, :truth), simulate_clusters(rng, s.means, n))...) for s in SEPARATIONS]
end

# -------------------------------------------------------------- models

# region: gmm_standard
@model function gmm_standard(x, K)
    D, N = size(x)

    μ ~ filldist(MvNormal(Zeros(D), I), K)
    w ~ Dirichlet(K, 1.0)

    x ~ MixtureModel([MvNormal(μ[:, k], I) for k in 1:K], w)
end
# endregion

# region: project_to_simplex
function project_to_simplex(y::Vector{T}) where T <: Real

    μ = sort(y, rev = true)

    ρ = 1
    current_sum = zero(T)
    sum_at_ρ = zero(T)

    for j in eachindex(μ)
        current_sum += μ[j]

        if μ[j] + (1 / j) * (1 - current_sum) > 0
            ρ = j
            sum_at_ρ = current_sum
        end
    end

    λ = (1 / ρ) * (1 - sum_at_ρ)

    return max.(y .+ λ, zero(T))
end
# endregion

# region: gmm_sparsemax
@model function gmm_sparsemax(x, K, α)
    D, N = size(x)

    μ ~ filldist(MvNormal(Zeros(D), I), K)

    logits ~ filldist(Gumbel(), K)

    # α scales the logits before projection: smaller values push the weights
    # towards one-hot.
    w = project_to_simplex(logits ./ α)

    x ~ MixtureModel([MvNormal(μ[:, k], I) for k in 1:K], w)
end
# endregion

# region: gmm_stick_breaking
function stick_breaking_transform(v::AbstractVector)
    K = length(v) + 1
    w = Vector{eltype(v)}(undef, K)
    remaining = one(eltype(v))
    for k in 1:(K-1)
        w[k] = v[k] * remaining
        remaining *= (1 - v[k])
    end
    w[K] = remaining
    return w
end

@model function gmm_stick_breaking(x, K)
    D, N = size(x)

    μ ~ filldist(MvNormal(Zeros(D), I), K)

    v ~ filldist(Beta(1, 1.0), K - 1)
    w = stick_breaking_transform(v)

    # A stick fraction can round to exactly 1, which leaves the later weights
    # at exactly 0. The argument check rejects those zeros while the sampler
    # differentiates through them, so it is switched off here.
    x ~ MixtureModel([MvNormal(μ[:, k], I) for k in 1:K], Distributions.Categorical(w; check_args = false))
end
# endregion

# Each model, and how to turn its chain into one weight vector per draw.
const MODELS = [
    (name = "Standard (Dirichlet)", model = x -> gmm_standard(x, K),
     weights = chain -> vec(Array(chain[:w]))),
    (name = "Stick-breaking", model = x -> gmm_stick_breaking(x, K),
     weights = chain -> stick_breaking_transform.(vec(Array(chain[:v])))),
    (name = "Sparsemax", model = x -> gmm_sparsemax(x, K, α),
     weights = chain -> [project_to_simplex(logits ./ α) for logits in vec(Array(chain[:logits]))]),
]

# Probability that each point (column) came from each cluster (row), for
# unit-covariance clusters with means in the columns of `μ`.
function responsibilities(x, μ, w)
    logp = [log(w[k] + 1e-10) - sum(abs2, view(x, :, i) .- view(μ, :, k)) / 2
            for k in eachindex(w), i in axes(x, 2)]
    exp.(logp .- logsumexp(logp; dims = 1))
end

most_likely(r) = vec(map(argmax, eachcol(r)))

# ----------------------------------------------------------- baselines

# Maximum-likelihood Gaussian mixture by expectation-maximisation, with a free
# covariance per component. Returns the means, the weights and each point's
# responsibilities.
function em_mixture(x, K; iterations = 200, rng = Xoshiro(3))
    n = size(x, 2)
    μ = [x[:, i] for i in randperm(rng, n)[1:K]]
    Σ = [Matrix(cov(x; dims = 2)) for _ in 1:K]
    w = fill(1 / K, K)
    r = zeros(K, n)

    for _ in 1:iterations
        logp = reduce(vcat, [(log(w[k]) .+ logpdf(MvNormal(μ[k], Σ[k]), x))' for k in 1:K])
        r = exp.(logp .- logsumexp(logp; dims = 1))

        for k in 1:K
            n_k = max(sum(r[k, :]), 1e-8)
            w[k] = n_k / n
            μ[k] = x * r[k, :] / n_k
            centred = x .- μ[k]
            Σ[k] = Matrix(Symmetric((centred .* r[k, :]') * centred' / n_k + 1e-6I))
        end
        w ./= sum(w)
    end

    reduce(hcat, μ), w, r
end

# A clustering is its name, a label per point (0 is "noise"), how sure it is
# of each label, a mean per cluster and a weight per cluster.
function hard_clustering(name, x, labels)
    n_clusters = maximum(labels; init = 0)
    sizes = [count(==(k), labels) for k in 1:n_clusters]
    centres = reduce(hcat, [vec(mean(x[:, labels .== k]; dims = 2)) for k in 1:n_clusters];
        init = zeros(size(x, 1), 0))
    (; name, labels, confidence = ones(length(labels)), centres, weights = sizes ./ max(sum(sizes), 1))
end

# Four standard algorithms. All are asked for K clusters except DBSCAN, which
# chooses its own number.
function classical_clusterings(x; rng = Xoshiro(3))
    distances = [norm(x[:, i] - x[:, j]) for i in axes(x, 2), j in axes(x, 2)]
    μ, w, r = em_mixture(x, K; rng)

    [
        hard_clustering("k-means", x, Clustering.kmeans(x, K; rng).assignments),
        hard_clustering("Ward linkage", x, Clustering.cutree(Clustering.hclust(distances; linkage = :ward); k = K)),
        hard_clustering("DBSCAN", x, Clustering.dbscan(x, 0.4; min_neighbors = 10).assignments),
        (name = "Gaussian mixture (EM)", labels = most_likely(r), confidence = vec(maximum(r; dims = 1)),
         centres = μ, weights = w),
    ]
end

const METHODS = [first.(MODELS[[2, 3, 1]]); "Gaussian mixture (EM)"; "k-means"; "Ward linkage"; "DBSCAN"]

# -------------------------------------------------------------- scores

# region: scores
# How many clusters? exp(entropy of the weights): 3 for three equal clusters,
# 5 for five, just above 3 when a sliver of weight sits on a fourth.
effective_clusters(w) = isempty(w) ? 0.0 : exp(-sum(p * log(p) for p in w if p > 0; init = 0.0))

# Are the points in the right clusters? The adjusted Rand index of the labels
# against the components that generated the points: 0 is chance, 1 is perfect.
adjusted_rand(labels, truth) = Clustering.randindex(labels, truth)[1]
# endregion

# The K largest weights in order, padded with zeros. Anything beyond K
# clusters (only DBSCAN can do that) is folded into the last one.
function largest_weights(w)
    sorted = sort(w; rev = true)
    length(sorted) <= K ? [sorted; zeros(K - length(sorted))] : [sorted[1:K-1]; sum(sorted[K:end])]
end

# One row of results for a single clustering.
score(seed, key, method, labels, truth, w) = Dict{String,Any}(
    "seed" => seed, "separation" => key, "method" => method,
    "clusters" => effective_clusters(w),
    "exactly_three" => Float64(count(>(0), w) == 3),
    "ari" => adjusted_rand(labels, truth),
    "weights" => largest_weights(w))

# One row for a fitted model. Every score is worked out inside each posterior
# draw and then averaged, so it does not matter which label a cluster carries
# in a given draw. The last draw is kept for the example figure.
function score(seed, key, method, x, truth, μ_draws, w_draws)
    average(f) = mean(f, zip(μ_draws, w_draws))
    Dict{String,Any}(
        "seed" => seed, "separation" => key, "method" => method,
        "clusters" => average(((μ, w),) -> effective_clusters(w)),
        "exactly_three" => average(((μ, w),) -> count(>(0), w) == 3),
        "ari" => average(((μ, w),) -> adjusted_rand(most_likely(responsibilities(x, μ, w)), truth)),
        "weights" => average(((μ, w),) -> largest_weights(w)),
        "example_means" => collect.(eachcol(last(μ_draws))),
        "example_weights" => last(w_draws))
end

# ---------------------------------------------------------- experiment

# Every method on one seed's data, at both separations.
function run_seed(seed; draws = 500)
    rng = Xoshiro(seed + 10_000)   # the samplers' stream; the data use `seed`
    rows = Dict{String,Any}[]

    for data in datasets(seed)
        for c in classical_clusterings(data.x; rng = Xoshiro(seed))
            push!(rows, score(seed, data.key, c.name, c.labels, data.truth, c.weights))
        end
        for m in MODELS
            chain = sample(rng, m.model(data.x), NUTS(draws, 0.65), draws; progress = false, verbose = false)
            push!(rows, score(seed, data.key, m.name, data.x, data.truth, vec(Array(chain[:μ])), m.weights(chain)))
        end
    end
    rows
end

# Seeds run side by side when Julia is started with several threads.
function run_experiment(seeds; draws = 500)
    rows = Vector{Vector{Dict{String,Any}}}(undef, length(seeds))
    with_logger(NullLogger()) do
        @sync for (i, seed) in enumerate(seeds)
            Threads.@spawn begin
                rows[i] = run_seed(seed; draws)
                println("seed $seed done")
            end
        end
    end
    reduce(vcat, rows)
end

# ------------------------------------------------------------- results

const RESULTS_PATH = joinpath(@__DIR__, "results.toml")

# Identifies the version of this file that produced a set of results.
source_fingerprint() = bytes2hex(sha256(read(@__FILE__)))

function save_results(rows; draws, path = RESULTS_PATH)
    open(path, "w") do io
        TOML.print(io, Dict("source" => source_fingerprint(), "draws" => draws, "fit" => rows); sorted = true)
    end
end

function load_results(path = RESULTS_PATH)
    results = TOML.parsefile(path)
    (rows = results["fit"], draws = results["draws"],
     seeds = sort(unique(row["seed"] for row in results["fit"])),
     current = results["source"] == source_fingerprint())
end

rows_for(results; kwargs...) =
    [row for row in results.rows if all(row[string(k)] == v for (k, v) in kwargs)]
