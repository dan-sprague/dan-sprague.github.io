# Shared Makie theme for figures generated inside posts.
#
# A post loads it in its setup cell:
#
#     include("../../_julia/site_theme.jl")
#     set_theme!(site_theme())
#
# The colours follow styles.scss, so a figure sits directly on the page. If the site palette changes, change it here too, then delete
# `_freeze/` and re-render: `freeze: auto` only notices edits to the post itself.

using CairoMakie

# Hand Quarto each figure as a PNG only. CairoMakie can also show a figure as
# an HTML <img> with the picture inlined, and Quarto prefers that when it is
# on offer; the PNG is what becomes a file under `index_files/figure-html/`,
# takes the cell's `fig-alt`, and can be linked from the homepage listing.
# Resolution comes from `fig-dpi` in _quarto.yml.
CairoMakie.enable_only_mime!("png")

# Chrome, from styles.scss.
const SITE_SURFACE = "#FDFBF7"   # $paper: figure and axis background
const SITE_INK     = "#34312E"   # $ink: titles
const SITE_INK_2   = "#6F6760"   # axis labels, tick labels, legends
const SITE_GRID    = "#EAE5DC"   # a lighter $rule: gridlines
const SITE_AXIS    = "#C4BBB0"   # spines and ticks

# Categorical series colours for the light surface, to be used in this order.
# The order clears colour-vision-deficiency separation for neighbours (bars,
# stacked segments, lines). Only the first three are safe when every pair can
# meet, as in a scatter: past three, give the rest SITE_OTHER and a marker.
const SITE_SERIES = ["#257de0", "#e0621f", "#0b8f74", "#c08200", "#d8417f"]
const SITE_OTHER  = "#857D76"

# Continuous data uses magma.
const SITE_COLORMAP = :magma

function site_theme()
    axis_chrome = (
        backgroundcolor = SITE_SURFACE,
        titlecolor = SITE_INK,
        xlabelcolor = SITE_INK_2, ylabelcolor = SITE_INK_2,
        xticklabelcolor = SITE_INK_2, yticklabelcolor = SITE_INK_2,
        xtickcolor = SITE_AXIS, ytickcolor = SITE_AXIS,
        xgridcolor = SITE_GRID, ygridcolor = SITE_GRID,
    )

    Theme(
        backgroundcolor = SITE_SURFACE,
        textcolor = SITE_INK,
        fontsize = 14,
        colormap = SITE_COLORMAP,
        palette = (color = SITE_SERIES, patchcolor = SITE_SERIES),
        Axis = (;
            axis_chrome...,
            topspinevisible = false, rightspinevisible = false,
            leftspinecolor = SITE_AXIS, bottomspinecolor = SITE_AXIS,
        ),
        Axis3 = (;
            axis_chrome...,
            zlabelcolor = SITE_INK_2, zticklabelcolor = SITE_INK_2,
            ztickcolor = SITE_AXIS, zgridcolor = SITE_GRID,
            xspinecolor_1 = SITE_AXIS, yspinecolor_1 = SITE_AXIS, zspinecolor_1 = SITE_AXIS,
            xspinecolor_2 = SITE_AXIS, yspinecolor_2 = SITE_AXIS, zspinecolor_2 = SITE_AXIS,
            xspinecolor_3 = SITE_AXIS, yspinecolor_3 = SITE_AXIS, zspinecolor_3 = SITE_AXIS,
            xzpanelcolor = SITE_SURFACE, yzpanelcolor = SITE_SURFACE, xypanelcolor = SITE_SURFACE,
        ),
        Legend = (
            framevisible = false,
            backgroundcolor = :transparent,
            labelcolor = SITE_INK_2, titlecolor = SITE_INK,
        ),
        Colorbar = (
            labelcolor = SITE_INK_2, ticklabelcolor = SITE_INK_2,
            tickcolor = SITE_AXIS, spinewidth = 0,
        ),
    )
end
