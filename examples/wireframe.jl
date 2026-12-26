# Draws assets/wireframe.svg, the figure in the masthead: the gravitational wave
# of two masses in a circular orbit, as a surface over the orbital plane.
#
# To leading order (the quadrupole formula, far from the source) the plus
# polarisation seen by an observer in the orbital plane at (r, φ) is
#
#     h₊ ∝ cos(2φ - 2Ω(t - r)) / r,      G = c = 1,
#
# a two-armed spiral moving outwards at the speed of light, with wavelength
# λ = π/Ω: two crests for each orbit. The surface is r h₊ at t = 0, so the arms
# keep one height instead of fading as 1/r. The height is exaggerated, and the
# middle is left out because the formula does not hold near the source.
#
#     julia examples/wireframe.jl [output.svg]

using Printf

const ROSE = "#b58b9e"
const LILAC = "#9c9db2"
const PAGE = "#fdfbf7"

function wireframe(path; λ = 1.0, inner = 0.3, outer = 1.7, height = 0.2,
                   tilt = 48, roll = -12, rings = 14, spokes = 28)
    Ω = π / λ
    rh(r, φ) = height * cos(2φ + 2Ω * r)

    # Orthographic view from `tilt` degrees above the plane, rolled in the page.
    function point(r, φ)
        x, y = r * cos(φ), r * sin(φ)
        Y = y * sind(tilt) + rh(r, φ) * cosd(tilt)
        (x * cosd(roll) - Y * sind(roll), x * sind(roll) + Y * cosd(roll))
    end

    radii = range(inner, outer, rings)
    angles = range(0, 2π, spokes + 1)
    arc(r, φ1, φ2) = [point(r, φ) for φ in range(φ1, φ2, 3)]
    spoke(φ, r1, r2) = [point(r, φ) for r in range(r1, r2, 3)]

    # Fit the drawing to the 74 × 68 box. Coordinates are whole tenths of a pixel,
    # each relative to the last, to keep the file small.
    edge = [point(r, φ) for r in range(inner, outer, 60) for φ in range(0, 2π, 121)]
    xs, ys = extrema(first, edge), extrema(last, edge)
    scale = min(73 / (xs[2] - xs[1]), 67 / (ys[2] - ys[1]))
    tenths((x, y)) = (round(Int, 10scale * (x - sum(xs) / 2)),
                      round(Int, -10scale * (y - sum(ys) / 2)))
    function draw(line)
        p = tenths.(line)
        steps = [p[i] .- p[i-1] for i in 2:length(p) if p[i] != p[i-1]]
        "M$(p[1][1]) $(p[1][2])l" * join(("$x $y" for (x, y) in steps), " ")
    end

    # Patches from back to front, each painted over the ones behind it.
    patches = [(r1, r2, φ1, φ2) for (r1, r2) in zip(radii, radii[2:end])
                                for (φ1, φ2) in zip(angles, angles[2:end])]
    sort!(patches; by = ((r1, r2, φ1, φ2),) -> -(r1 + r2) * sin((φ1 + φ2) / 2))

    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="-370 -340 740 680" width="74" height="68" fill="none" stroke-linejoin="round" stroke-linecap="round">""")
        println(io, """<style>.p{fill:$PAGE}.s{stroke:$LILAC;stroke-width:5;opacity:.7}.r{stroke:$ROSE;stroke-width:7}</style>""")
        for (r1, r2, φ1, φ2) in patches
            rim = [arc(r1, φ1, φ2); spoke(φ2, r1, r2); arc(r2, φ2, φ1); spoke(φ1, r2, r1)]
            println(io, """<path class="p" d="$(draw(rim))"/>""",
                        """<path class="s" d="$(draw(spoke(φ1, r1, r2)))$(draw(spoke(φ2, r1, r2)))"/>""",
                        """<path class="r" d="$(draw(arc(r1, φ1, φ2)))$(draw(arc(r2, φ1, φ2)))"/>""")
        end
        println(io, "</svg>")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    wireframe(isempty(ARGS) ? joinpath(@__DIR__, "..", "assets", "wireframe.svg") : ARGS[1])
end
