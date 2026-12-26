# The spherical triangle: three great circles, the lunes between them, the triangle's angles
# and its area. Copied unchanged from section 2.3 of
# ~/Documents/SpaceTimeProject/HartleGravity/Chapter2.jl (Hartle, Gravity, chapter 2).
#
#   julia --project=. -i triangle.jl        # from this folder; `fig` shows the sphere
using LinearAlgebra
using GLMakie

sphere_point(θ, ψ) = Point3(sin(θ)*cos(ψ), sin(θ)*sin(ψ), cos(θ))
in_lune(p, na, nb) = dot(p, na) ≥ 0 && dot(p, nb) ≥ 0

θs = range(0, π, 2000)
ψs = range(0, 2π, 2000)
xs = [sin(θ)*cos(ψ) for θ in θs, ψ in ψs]
ys = [sin(θ)*sin(ψ) for θ in θs, ψ in ψs]
zs = [cos(θ) for θ in θs, ψ in ψs]

δ  = π/3
n1 = Point3(1.0, 0.0, 0.0)               
n2 = Point3(cos(δ), sin(δ), 0.0)         
n3 = normalize(Point3(0.0, 0.3, 1.0))    

interior = normalize(Point3(cos(δ/2), sin(δ/2), 3.0))

orient(n) = dot(interior, n) < 0 ? -n : n
n1, n2, n3 = orient(n1), orient(n2), orient(n3)

lunes = ((n1, n2), (n2, n3), (n3, n1))
count = [sum(L -> in_lune(sphere_point(θ, ψ), L[1], L[2]), lunes)
         for θ in θs, ψ in ψs]

palette = Dict(0 => RGBAf(0.80, 0.80, 0.80, 0.10),
               1 => RGBAf(0.35, 0.55, 0.40, 0.40),
               2 => RGBAf(1.00, 0.55, 0.00, 0.90),   
               3 => RGBAf(0.15, 0.65, 0.95, 0.90))  
facecolor = [palette[c] for c in count]

B = normalize(cross(n1, n3)); dot(B, n2) < 0 && (B = -B)
C = normalize(cross(n2, n3)); dot(C, n1) < 0 && (C = -C)
A = sphere_point(0.0, 0.0)              

function great_circle(n; seed = Point3(0.0, 0.0, 1.0), N = 1000)
    s = abs(dot(seed, n)) > 0.99 ? Point3(1.0, 0.0, 0.0) : seed  # avoid seed ∥ n
    u = normalize(s - dot(s, n)*n)       # a unit vector in the plane
    v = normalize(cross(n, u))           # perpendicular to u, also in the plane
    [cos(t)*u + sin(t)*v for t in range(0, 2π, length = N)]
end

fig   = Figure(size = (800, 800))
scene = LScene(fig[1, 1]; show_axis = false)
surface!(scene, xs, ys, zs; color = facecolor, shading = NoShading, transparency = true)
lines!(scene, great_circle(n1); color = :blue,  linewidth = 4)
lines!(scene, great_circle(n2); color = :green, linewidth = 4)
lines!(scene, great_circle(n3); color = :red,   linewidth = 4)
scatter!(scene, [A, B, C]; color = :black, markersize = 20)
fig

function vertex_angle(a, b, c)
    tb = normalize(b - dot(b, a)*a)     
    tc = normalize(c - dot(c, a)*a)   
    acos(dot(tb, tc))
end


angles = (A = vertex_angle(A, B, C),
          B = vertex_angle(B, C, A),
          C = vertex_angle(C, A, B))

angle_sum = sum(values(angles))
dθ = step(θs); dψ = step(ψs)
area = sum((count[i,j] == 3) * sin(θs[i]) * dθ * dψ
           for i in eachindex(θs), j in eachindex(ψs))
isapprox(angle_sum - π, area;atol=1e-2)
