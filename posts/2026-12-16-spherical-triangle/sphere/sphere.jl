# The interactive sphere of this post, as a WebGPUShaders kernel. Only the frame is here: the
# kernel returns black. The camera, the ray that meets the sphere and the colours of the lunes
# are still to be written.
#
#   julia +1.13 -t auto --project=. sphere.jl          # from this folder: a desktop window
#
# For the browser, from ~/Documents/repos/WebGPUShaders.jl:
#   julia +1.13 --project=web web/build.jl <path to this file>
using WebGPUShaders, StaticArrays, LinearAlgebra

# ---- from ~/Documents/repos/raytracinginaweekend/julia/rtiw.jl ---------------------------------
const Vec3 = SVector{3,Float32}
const Point3 = Vec3
const Color = Vec3

struct Ray
    origin::Point3
    direction::Vec3
end

at(r::Ray, t::Float32) = r.origin + t * r.direction

# ---- the program -------------------------------------------------------------------------------
# What the kernel is told each frame. A browser build needs it to hold plain values only
# (numbers, tuples, SVectors), with no arrays.
struct Scene end

function sphere(pixel::Pixel, scene::Scene)
    Tuple(Color(0f0, 0f0, 0f0))
end

# Turns the scene of one frame into that of the next from the keyboard and mouse.
move(scene::Scene, input::Input) = scene

const APP = App(sphere, Scene(); update = move, width = 640, height = 640)

if abspath(PROGRAM_FILE) == @__FILE__
    run_viewer(MetalBackend(), APP; title = "Spherical triangle")
end
