# Projection onto the probability simplex (Duchi et al. 2008), timed.
# Prints CSV rows: language,variant,n,microseconds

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

function project_to_simplex_vectorised(y)
    μ = sort(y, rev = true)
    cumulative = cumsum(μ)
    ρ = findlast(j -> μ[j] + (1 - cumulative[j]) / j > 0, eachindex(μ))
    λ = (1 - cumulative[ρ]) / ρ
    return max.(y .+ λ, 0)
end

sort_only(y) = sort(y, rev = true)

# Best of 5 batches; each batch does about 2 million elements of work.
function time_μs(f, y)
    reps = max(1, 2_000_000 ÷ length(y))
    checksum = f(y)[1]                      # warm-up, compiles f
    best = Inf
    for _ in 1:5
        t0 = time_ns()
        for _ in 1:reps
            checksum += f(y)[1]
        end
        best = min(best, (time_ns() - t0) / reps / 1e3)
    end
    return best
end

for n in (10^2, 10^3, 10^4, 10^5, 10^6)
    y = [2 * sin(i) for i in 1:n]
    @assert project_to_simplex(y) ≈ project_to_simplex_vectorised(y)
    for (variant, f) in (("loop", project_to_simplex),
                         ("vectorised", project_to_simplex_vectorised),
                         ("sort_only", sort_only))
        println("julia,", variant, ",", n, ",", round(time_μs(f, y), digits = 3))
    end
end
