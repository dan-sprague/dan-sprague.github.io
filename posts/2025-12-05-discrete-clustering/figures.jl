# Figures and tables for this post, drawn from results.toml. From a REPL
# started in this folder:
#
#     using Revise; includet("sparsemax.jl"); includet("figures.jl")
#     weights_figure(load_results())

using CairoMakie
using Printf: @sprintf

include(joinpath(@__DIR__, "..", "..", "_julia", "site_theme.jl"))
set_theme!(site_theme())

const EXTRA_COLOUR = SITE_OTHER    # clusters beyond the three in the data
const NOISE_COLOUR = SITE_AXIS     # points DBSCAN leaves unassigned
const WEIGHT_COLOURS = [SITE_SERIES[1:3]; EXTRA_COLOUR; EXTRA_COLOUR]

# Rows of a figure, top to bottom: the models, a gap, the standard algorithms.
method_positions() = Dict(m => i + (i > length(MODELS) ? 0.5 : 0.0) for (i, m) in enumerate(METHODS))

mean_over_seeds(results, key, method, field) =
    mean(row[field] for row in rows_for(results; separation = key, method))

# ------------------------------------------------- where the weight goes

function weights_figure(results)
    position = method_positions()
    truth_position = -0.5
    ys = [truth_position; [position[m] for m in METHODS]]
    names = ["Truth"; METHODS]

    fig = Figure(size = (800, 400))
    Label(fig[0, 1:2], "Five clusters requested, three in the data: where each method puts the weight";
        font = :bold, fontsize = 14, tellwidth = false)

    for (col, s) in enumerate(SEPARATIONS)
        ax = Axis(fig[1, col]; title = s.label, titlesize = 13,
            xlabel = "Share of the total weight", xticks = 0:0.5:1,
            yticks = (ys, names), yreversed = true, yticksvisible = false,
            xgridvisible = false, ygridvisible = false, limits = (0, 1.2, nothing, nothing))
        col == 1 || hideydecorations!(ax)

        weights = [[[1/3, 1/3, 1/3, 0.0, 0.0]]; [mean_over_seeds(results, s.key, m, "weights") for m in METHODS]]
        for (y, w) in zip(ys, weights)
            barplot!(ax, fill(y, K), w; stack = 1:K, color = WEIGHT_COLOURS,
                direction = :x, width = 0.7, strokecolor = SITE_SURFACE, strokewidth = 2)
            text!(ax, 1.03, y; text = @sprintf("%.0f%%", 100 * sum(w[4:end])),
                align = (:left, :center), fontsize = 12, color = SITE_INK)
        end
        text!(ax, 1.03, truth_position - 0.8; text = "extra", align = (:left, :center),
            fontsize = 11, color = SITE_INK_2)
        ylims!(ax, maximum(ys) + 0.6, truth_position - 1.2)
    end

    Legend(fig[2, 1:2],
        [PolyElement(color = c, strokecolor = :transparent) for c in WEIGHT_COLOURS[1:4]],
        ["Largest cluster", "2nd", "3rd", "Extra clusters (4th and 5th)"];
        orientation = :horizontal, tellwidth = false, labelsize = 12, framevisible = false)
    fig
end

# ------------------------------------------------ both scores, every seed

function scores_figure(results)
    position = method_positions()
    scores = [
        (field = "clusters", label = "Effective number of clusters", target = 3.0, limits = (0.8, 5.2)),
        (field = "ari", label = "Adjusted Rand index", target = 1.0, limits = (-0.05, 1.05)),
    ]

    fig = Figure(size = (800, 520))
    for (row, s) in enumerate(SEPARATIONS), (col, score) in enumerate(scores)
        ax = Axis(fig[row, col];
            title = row == 1 ? (col == 1 ? "How many clusters?" : "Are the points in the right cluster?") : "",
            titlesize = 13, xlabel = row == length(SEPARATIONS) ? score.label : "",
            yticks = ([position[m] for m in METHODS], METHODS), yreversed = true,
            yticksvisible = false, ygridvisible = false, limits = (score.limits..., nothing, nothing))
        col == 1 || hideydecorations!(ax)
        row == length(SEPARATIONS) || hidexdecorations!(ax; grid = false)

        vlines!(ax, score.target; color = SITE_INK_2, linestyle = :dash, linewidth = 1)
        for m in METHODS
            values = [r[score.field] for r in rows_for(results; separation = s.key, method = m)]
            scatter!(ax, values, fill(position[m], length(values));
                color = (SITE_SERIES[1], 0.7), markersize = 7)
            scatter!(ax, [mean(values)], [position[m]]; marker = :vline, markersize = 22, color = SITE_INK)
        end
        ylims!(ax, maximum(values(position)) + 0.7, 0.3)
    end
    for (row, s) in enumerate(SEPARATIONS)
        Label(fig[row, 0], s.label; rotation = π / 2, font = :bold, fontsize = 13, tellheight = false)
    end

    Legend(fig[3, 1:2],
        [MarkerElement(color = (SITE_SERIES[1], 0.7), marker = :circle, markersize = 8),
         MarkerElement(color = SITE_INK, marker = :vline, markersize = 18),
         LineElement(color = SITE_INK_2, linestyle = :dash, linewidth = 1)],
        ["One seed", "Mean over $(length(results.seeds)) seeds", "Truth"];
        orientation = :horizontal, tellwidth = false, labelsize = 12, framevisible = false)
    fig
end

# ------------------------------------------------------ one seed's data

# Pair each true cluster with the nearest unclaimed fitted cluster that has
# points in it. Fitted clusters left over get 0: more were found than exist.
function match_clusters(centres, occupied, μ_true)
    matched = zeros(Int, size(centres, 2))
    for (t, μ) in enumerate(μ_true)
        free = [k for k in occupied if matched[k] == 0]
        isempty(free) && break
        matched[free[argmin([norm(centres[:, k] - μ) for k in free])]] = t
    end
    matched
end

function plot_clustering!(ax, x, c, μ_true)
    occupied = sort(unique(filter(>(0), c.labels)))
    matched = match_clusters(c.centres, occupied, μ_true)
    colour(k) = k == 0 ? NOISE_COLOUR : matched[k] == 0 ? EXTRA_COLOUR : SITE_SERIES[matched[k]]

    scatter!(ax, x[1, :], x[2, :];
        color = [(colour(k), p) for (k, p) in zip(c.labels, c.confidence)], markersize = 5)
    scatter!(ax, c.centres[1, occupied], c.centres[2, occupied];
        color = colour.(occupied), marker = :xcross, markersize = 13,
        strokecolor = SITE_INK, strokewidth = 1)
end

# A model's clustering of `x` from the single posterior draw kept in its row.
function example_clustering(row, x)
    μ, w = reduce(hcat, row["example_means"]), row["example_weights"]
    r = responsibilities(x, μ, w)
    (name = row["method"], labels = most_likely(r), confidence = vec(maximum(r; dims = 1)), centres = μ, weights = w)
end

function example_figure(results; seed = first(results.seeds), key = "low", columns = 4)
    data = only(d for d in datasets(seed) if d.key == key)
    classical = Dict(c.name => c for c in classical_clusterings(data.x; rng = Xoshiro(seed)))
    clusterings = map(METHODS) do m
        haskey(classical, m) ? classical[m] :
            example_clustering(only(rows_for(results; seed, separation = key, method = m)), data.x)
    end
    truth = (name = "How it was generated", labels = data.truth, confidence = ones(length(data.truth)),
             centres = reduce(hcat, data.means), weights = fill(1 / 3, 3))
    panels = [truth; clusterings]
    n_rows = cld(length(panels), columns)

    fig = Figure(size = (800, 90 + 215 * n_rows))
    for (i, c) in enumerate(panels)
        row, col = fldmod1(i, columns)
        ax = Axis(fig[row, col]; title = c.name,
            subtitle = @sprintf("%.2f clusters · ARI %.2f", effective_clusters(c.weights),
                round(adjusted_rand(c.labels, data.truth); digits = 2) + 0.0),   # + 0.0 turns -0.0 into 0.0
            titlesize = 13, subtitlesize = 12, subtitlecolor = SITE_INK_2,
            aspect = 1, limits = (-5, 5, -5, 5), xticklabelsize = 11, yticklabelsize = 11)
        plot_clustering!(ax, data.x, c, data.means)
        col == 1 || hideydecorations!(ax; grid = false)
        row == n_rows || hidexdecorations!(ax; grid = false)
    end

    dot(colour) = MarkerElement(color = colour, marker = :circle, markersize = 9)
    Legend(fig[n_rows + 1, 1:columns],
        [dot.(SITE_SERIES[1:3]); dot(EXTRA_COLOUR); dot(NOISE_COLOUR);
         MarkerElement(color = SITE_INK, marker = :xcross, markersize = 12)],
        ["Cluster 1", "Cluster 2", "Cluster 3", "Extra cluster", "Noise", "Cluster mean"];
        orientation = :horizontal, tellwidth = false, labelsize = 12, framevisible = false)
    fig
end

# ------------------------------------------------------- page helpers

# Mean and standard deviation over seeds, as a Markdown table.
function scores_table(results)
    cell(key, m, field) = (v = [r[field] for r in rows_for(results; separation = key, method = m)];
        @sprintf("%.2f ± %.2f", mean(v), std(v)))
    println("| | ", join(("$(s.label): clusters | ARI | exactly three" for s in SEPARATIONS), " | "), " |")
    println("|:--|", repeat("--:|", 3 * length(SEPARATIONS)))
    for m in METHODS
        cells = [cell(s.key, m, f) for s in SEPARATIONS for f in ("clusters", "ari", "exactly_three")]
        println("| ", m, " | ", join(cells, " | "), " |")
    end
end

# Softmax next to the projection on the same inputs, as a Markdown table.
function projection_table(inputs = ([1.0, 2.0, 3.0], [1.0, 2.9, 3.0]))
    show_vector(v) = "[" * join((@sprintf("%.2f", x) for x in v), ", ") * "]"
    println("| Input | Softmax | Simplex projection |\n|:--|:--|:--|")
    for y in inputs
        println("| `", show_vector(y), "` | `", show_vector(softmax(y)), "` | `", show_vector(project_to_simplex(y)), "` |")
    end
end

# The source of a marked region of sparsemax.jl, as a Markdown code block.
function show_code(name; file = joinpath(@__DIR__, "sparsemax.jl"))
    lines = readlines(file)
    start = findfirst(==("# region: $name"), lines)
    stop = findnext(==("# endregion"), lines, start)
    println("```julia\n", join(lines[start+1:stop-1], "\n"), "\n```")
end

# Says so on the page if results.toml was made by an older sparsemax.jl.
function warn_if_stale(results)
    results.current && return
    println("""
    ::: {.callout-warning}
    ## These results are out of date
    `sparsemax.jl` has changed since `results.toml` was written. Run `run_experiment.jl` again.
    :::
    """)
end
