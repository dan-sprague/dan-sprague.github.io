# The heat equation on a text bitmap, simplest possible version.
# No packages. Run with:  julia examples/heat_text.jl

# 5 × 7 pixel letters, enough for "LET'S MODEL IT OUT".
const FONT = Dict(
    'L' => ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    'E' => ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    'T' => ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    'S' => ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    'M' => ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    'O' => ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    'D' => ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    'I' => ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    'U' => ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    '\'' => ["00100", "00100", "01000", "00000", "00000", "00000", "00000"],
    ' ' => ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
)

# Text -> matrix of 0.0 (empty) and 1.0 (ink), with `pad` empty cells on every side.
function text_bitmap(text; pad = 4)
    u = zeros(7 + 2pad, 6 * length(text) - 1 + 2pad)
    for (k, letter) in enumerate(text), row in 1:7, col in 1:5
        if FONT[letter][row][col] == '1'
            u[pad + row, pad + 6 * (k - 1) + col] = 1.0
        end
    end
    return u
end

# Print the field with darker characters for hotter cells. Each cell is printed twice
# because terminal characters are about twice as tall as they are wide.
function show_field(u)
    shades = " .:-=+*#%@"
    for row in axes(u, 1)
        for x in u[row, :]
            level = clamp(ceil(Int, x * length(shades)), 1, length(shades))
            print(shades[level]^2)
        end
        println()
    end
end

# YOUR TURN: advance `u` by one time step of ∂u/∂t = ∇²u.
# `r` is dt / dx². Decide what happens at the edges.
function step!(u, r)
    error("step! is not written yet")
end

function main(; text = "MODEL", r = 0.2, checkpoints = (0, 5, 20, 80))
    u = text_bitmap(text)
    for n in 0:maximum(checkpoints)
        if n in checkpoints
            println("\nstep $n   total heat = $(round(sum(u), digits = 3))")
            show_field(u)
        end
        step!(u, r)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
