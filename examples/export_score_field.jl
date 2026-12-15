# Export the homepage hero: the wordmark as a probability density, and the
# score field (∇ log density) that pulls particles onto it.
#
#   julia --project=. examples/export_score_field.jl
#
# Writes
#   assets/hero-field.png   the static background: density bands + score arrows
#   assets/score-field.bin  the field itself, which assets/header-sim.js
#                           integrates Langevin particles in
# and the same pair for phones, with the wordmark as its initials:
#   assets/hero-field-compact.png, assets/score-field-compact.bin
#
# Pipeline
#   1. Rasterise the wordmark onto the grid, one pixel per grid node.
#   2. Run the heat equation on that bitmap for a short time. Ink spreads into
#      a smooth density u that is positive everywhere, so log u is defined.
#   3. Normalise u to integrate to 1, and take score = ∇ log u.
#
# To change the wordmark, edit WORDMARK and re-run. A longer or shorter name
# wants a different grid spacing H: the letters are a fixed number of grid
# cells tall, so H is what sets how wide the text runs across the banner.

using CairoMakie
using ColorTypes: red

const WORDMARK = "FROM FIRST PRINCIPLES"

# The banner's data window. header-sim.js and styles.css assume this 5:1
# aspect; the browser reads the limits themselves out of the .bin header.
const XLIMITS = (-5.0, 5.0)
const YLIMITS = (-1.0, 1.0)

# The banner for phones, where the full name in the 5:1 banner is a strip a
# few millimetres high: the initials, in a smaller window, so the same
# letterforms come out about three times as large. Its aspect
# (xmax-xmin):(ymax-ymin) is repeated in styles.css (`.hero-sim` under
# "Phones") and assets/header-sim.js.
const COMPACT_WORDMARK = "FFP"
const COMPACT_XLIMITS = (-1.6, 1.6)
const COMPACT_YLIMITS = (-0.68, 0.68)

# Grid spacing in data units. Must divide both window sides evenly.
const H = 0.04

# Letter size and blur, both in grid cells, so the letterforms keep the same
# pixel structure (two-cell stems, one-cell halo) whatever H is.
const FONTSIZE_CELLS = 18.0
const DIFFUSION_TIME = 0.40   # heat-equation time, in cells²

# Below this fraction of the peak, the density counts as empty: the score is
# zero there instead of growing without bound in the far tails.
const DENSITY_FLOOR = 1e-12

# Background colour bands, as fractions of the peak density. The steps are
# equal in log density (each edge is ~1.65× the last).
const BAND_EDGES = (0.1634, 0.2715, 0.4479, 0.7412)
band_colours() = cgrad(:magma)[range(0, 1; length = length(BAND_EDGES) + 1)]

# Background PNG resolution, and the arrow overlay (lengths in grid cells,
# widths in PNG pixels).
const PX_PER_CELL = 12
const ARROW_EVERY = 6
const ARROW_LENGTH_CELLS = 28 / PX_PER_CELL
const ARROW_COLOUR = (:white, 0.5)

"""
    wordmark_mask(text, nx, ny; fontsize) -> Matrix{Float64}

Rasterise `text` at `fontsize` pixels onto an `nx × ny` pixel canvas and return
the ink coverage of each pixel in `[0, 1]`, indexed `[j, i]` with `j = 1` the
bottom row. The ink is centred on the canvas.
"""
function wordmark_mask(text, nx, ny; fontsize)
    scene = Scene(; size = (nx, ny), backgroundcolor = :black, camera = campixel!)
    text!(scene, Point2f(nx / 2, ny / 2); text, fontsize, color = :white,
        align = (:center, :center))
    pixels = Makie.colorbuffer(scene; px_per_unit = 1)        # [row from top, column]
    size(pixels) == (ny, nx) || error("expected a $ny × $nx raster, got $(size(pixels))")
    ink = reverse(Float64.(red.(pixels)); dims = 1)           # row 1 = bottom
    return centre_ink(ink)
end

# Shift the bitmap by whole pixels so the ink's bounding box is centred.
# Text alignment centres the font's line box, not the capitals.
function centre_ink(ink)
    rows = findall(>(0.5), vec(maximum(ink; dims = 2)))
    cols = findall(>(0.5), vec(maximum(ink; dims = 1)))
    isempty(rows) && error("the wordmark rasterised to nothing")
    first(cols) > 1 && last(cols) < size(ink, 2) ||
        error("the wordmark is wider than the grid; increase the grid (smaller H)")
    shift_rows = round(Int, (size(ink, 1) + 1) / 2 - (first(rows) + last(rows)) / 2)
    shift_cols = round(Int, (size(ink, 2) + 1) / 2 - (first(cols) + last(cols)) / 2)
    return circshift(ink, (shift_rows, shift_cols))
end

"""
    diffuse(u0, time; steps = 4000) -> Matrix{Float64}

Solve the heat equation ∂u/∂t = Δu on the grid (unit spacing, no-flux edges)
from `u0` for `time`, by explicit Euler steps of size `time / steps`. Many
small steps matter here: the far tails of u set the score away from the text,
and a coarse step gets them badly wrong.
"""
function diffuse(u0, time; steps = 4000)
    r = time / steps
    r <= 0.25 || error("step too large for explicit Euler: r = $r > 0.25")
    u, next = copy(u0), similar(u0)
    ny, nx = size(u)
    for _ in 1:steps
        for i in 1:nx, j in 1:ny
            down, up = u[max(j - 1, 1), i], u[min(j + 1, ny), i]
            left, right = u[j, max(i - 1, 1)], u[j, min(i + 1, nx)]
            next[j, i] = u[j, i] + r * (down + up + left + right - 4u[j, i])
        end
        u, next = next, u
    end
    return u
end

"""
    score(u, h) -> (sx, sy)

Central-difference gradient of `log u` on a grid of spacing `h`, with `u`
clamped below at `DENSITY_FLOOR` of its peak (so the score vanishes wherever
the density is effectively zero). The component normal to an edge is left at
zero on that edge, where the browser reflects particles anyway.
"""
function score(u, h)
    logu = log.(max.(u, DENSITY_FLOOR * maximum(u)))
    ny, nx = size(u)
    sx, sy = zero(u), zero(u)
    for i in 2:nx-1, j in 1:ny
        sx[j, i] = (logu[j, i + 1] - logu[j, i - 1]) / 2h
    end
    for i in 1:nx, j in 2:ny-1
        sy[j, i] = (logu[j + 1, i] - logu[j - 1, i]) / 2h
    end
    return sx, sy
end

"""
    build_field(text; h, xlimits, ylimits) -> NamedTuple

The whole pipeline: grid axes `xs`, `ys`, the normalised density `u` and the
score components `sx`, `sy`, all indexed `[j, i]` (`j` along y, `i` along x).
"""
function build_field(text = WORDMARK; h = H, xlimits = XLIMITS, ylimits = YLIMITS,
        fontsize = FONTSIZE_CELLS, time = DIFFUSION_TIME)
    xs = range(xlimits...; step = h)
    ys = range(ylimits...; step = h)
    last(xs) ≈ xlimits[2] && last(ys) ≈ ylimits[2] ||
        error("H = $h does not divide the data window evenly")
    u = diffuse(wordmark_mask(text, length(xs), length(ys); fontsize), time)
    u ./= sum(u) * h^2                   # a density: integrates to 1
    sx, sy = score(u, h)
    return (; xs, ys, u, sx, sy)
end

# Binary schema, little-endian (read by init() in assets/header-sim.js):
#   bytes 0–3    "SFLD"
#   Int32        nx, ny
#   Float32      xmin, xmax, ymin, ymax
#   Float32      uniform_floor   the uniform density 1/area, for reference
#   Float32[nx*ny] × 3           u, then sx, then sy; each stored row by row
#                                from the bottom, so node (i, j) (0-based) is
#                                at index j*nx + i
function write_field(path, field)
    (; xs, ys, u, sx, sy) = field
    rowwise(a) = Float32.(vec(permutedims(a)))    # [j, i] -> i fastest
    open(path, "w") do io
        write(io, "SFLD")
        write(io, Int32(length(xs)), Int32(length(ys)))
        write(io, Float32(first(xs)), Float32(last(xs)), Float32(first(ys)), Float32(last(ys)))
        write(io, Float32(sum(u) / length(u)))
        write(io, rowwise(u), rowwise(sx), rowwise(sy))
    end
    return path
end

# The PNG's pixel box is exactly the data window, with no margins, so the
# browser can map data coordinates onto it with a plain linear rescale.
function render_field(path, field)
    (; xs, ys, u, sx, sy) = field
    nx, ny = length(xs), length(ys)
    h = step(xs)

    fig = Figure(; size = PX_PER_CELL .* (nx - 1, ny - 1), figure_padding = 0,
        backgroundcolor = :black)
    ax = Axis(fig[1, 1]; limits = (first(xs), last(xs), first(ys), last(ys)),
        backgroundcolor = :black)
    hidedecorations!(ax)
    hidespines!(ax)

    band = [1 + count(<=(v), BAND_EDGES .* maximum(u)) for v in u]
    palette = band_colours()
    heatmap!(ax, xs, ys, permutedims(band); colormap = palette,
        colorrange = (1, length(palette)), interpolate = false)

    # One arrow every ARROW_EVERY nodes, tail on the node, all the same length;
    # none where the score is zero. Rows are centred vertically.
    is = (1 + ARROW_EVERY):ARROW_EVERY:nx
    js = (1 + (ny - 1) % ARROW_EVERY ÷ 2 + ARROW_EVERY ÷ 2):ARROW_EVERY:ny
    nodes = [(i, j) for i in is for j in js if hypot(sx[j, i], sy[j, i]) > 0]
    arrows2d!(ax,
        [Point2f(xs[i], ys[j]) for (i, j) in nodes],
        [Vec2f(sx[j, i], sy[j, i]) for (i, j) in nodes];
        normalize = true, lengthscale = ARROW_LENGTH_CELLS * h, align = :tail,
        color = ARROW_COLOUR, shaftwidth = 3, tipwidth = 14, tiplength = 12,
        minshaftlength = 0)

    save(path, fig; px_per_unit = 1)
    return path
end

function export_banner(suffix, field)
    assets = joinpath(@__DIR__, "..", "assets")
    write_field(joinpath(assets, "score-field$suffix.bin"), field)
    render_field(joinpath(assets, "hero-field$suffix.png"), field)
    smax = maximum(hypot.(field.sx, field.sy))
    println("score-field$suffix: grid ", length(field.xs), " × ", length(field.ys),
        ", peak density ", round(maximum(field.u); digits = 4),
        ", max |score| ", round(smax; digits = 1),
        "  (SCORE_FORCE_MAX in assets/header-sim.js should sit just above this)")
end

function main()
    export_banner("", build_field())
    export_banner("-compact", build_field(COMPACT_WORDMARK; xlimits = COMPACT_XLIMITS, ylimits = COMPACT_YLIMITS))
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
