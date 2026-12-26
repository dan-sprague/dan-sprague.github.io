# Projection onto the probability simplex (Duchi et al. 2008), timed.
# Prints CSV rows: language,variant,n,microseconds

project_to_simplex_loop <- function(y) {
  mu <- sort(y, decreasing = TRUE)

  rho <- 1
  current_sum <- 0
  sum_at_rho <- 0

  for (j in seq_along(mu)) {
    current_sum <- current_sum + mu[j]

    if (mu[j] + (1 / j) * (1 - current_sum) > 0) {
      rho <- j
      sum_at_rho <- current_sum
    }
  }

  lambda <- (1 / rho) * (1 - sum_at_rho)

  pmax(y + lambda, 0)
}

project_to_simplex_vectorised <- function(y) {
  mu <- sort(y, decreasing = TRUE)
  cumulative <- cumsum(mu)
  rho <- max(which(mu + (1 - cumulative) / seq_along(mu) > 0))
  lambda <- (1 - cumulative[rho]) / rho
  pmax(y + lambda, 0)
}

sort_only <- function(y) sort(y, decreasing = TRUE)

# Best of 5 batches; each batch does about 2 million elements of work.
time_us <- function(f, y) {
  reps <- max(1, 2e6 %/% length(y))
  f(y)  # warm-up
  best <- Inf
  for (b in 1:5) {
    t0 <- as.numeric(Sys.time())
    for (r in seq_len(reps)) f(y)
    best <- min(best, (as.numeric(Sys.time()) - t0) / reps * 1e6)
  }
  best
}

for (n in 10^(2:6)) {
  y <- 2 * sin(1:n)
  stopifnot(isTRUE(all.equal(project_to_simplex_loop(y), project_to_simplex_vectorised(y))))
  variants <- list(loop = project_to_simplex_loop,
                   vectorised = project_to_simplex_vectorised,
                   sort_only = sort_only)
  for (variant in names(variants)) {
    cat(sprintf("r,%s,%d,%.3f\n", variant, n, time_us(variants[[variant]], y)))
  }
}
