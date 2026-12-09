# ===============================================================================
#   Bayesian_Two_Areas_IB_CE_IC.jl
#
#   BAYESIAN ODE INFERENCE FOR TWO-AREA POWER SYSTEM DYNAMICS
#   (IBERIAN PENINSULA + CENTRAL EUROPE, SWING EQUATION WITH GOVERNOR)
#
#   DIFFERENCE TO THE PREVIOUS VERSION
#   ----------------------------------
#   The initial condition is no longer zeros(8). For each event it is built from the
#   MEASURED frequency deviation at the first instant of the window (t = T_FIT[1]):
#
#       u0 = [δ1, ω1,         xg1, xt1,  δ2, ω2,         xg2, xt2]
#          = [0,  Δf_IB/FNOM, 0,   0,    0,  Δf_CE/FNOM, 0,   0  ]
#
#   (ω is in pu, so Δf [Hz] is divided by FNOM = 50 Hz.)
#   Therefore the model curves (and the credible bands) start exactly at the measured
#   frequency of each area.
#
#   Known (per operating point / event):   H_gen, R_gen, A, Δf(t0)  (for IB and CE)
#   Unknown (inferred with NUTS):          H_load, D, Tt   (one of each per area)
#                                          T_tie           (tie-line coefficient)
#                                          kA, t_on, sigma
# ===============================================================================

using AdvancedMH
using Turing                    # Probabilistic programming framework
using Distributions             # Statistical distributions for priors/likelihoods
using OrdinaryDiffEq            # ODE solvers (Tsit5)
using StatsPlots                # Plotting interface for statistical data
using Plots                     # Ensure access to gui/display helpers
using LinearAlgebra
using CSV
using DataFrames
using Random                    # Random number generation
using Statistics                # Statistical functions (mean, etc.)
using StatsBase                 # Additional statistical utilities


# ===============================================================================
#  REPRODUCIBILITY - Set random seed for deterministic results
# ===============================================================================
Random.seed!(42)


# ===============================================================================
#                              GLOBAL SETTINGS
# ===============================================================================
const DATA_DIR = joinpath(@__DIR__, "Train_Test")

const FNOM  = 50.0      # nominal frequency [Hz]
const SB    = 1000.0    # system base [MVA]
const TG    = 0.5       # governor time constant [s] (known)

# Typical damping of each area, in pu on SB:   D_typ = 0.5 * Load / SB
const LOAD_IB  = 40.0e3                  # load of the Iberian Peninsula [MW]
const LOAD_CE  = 250.0e3                 # load of Central Europe [MW]
const D_TYP_IB = 0.5 * LOAD_IB / SB      # = 20
const D_TYP_CE = 0.5 * LOAD_CE / SB      # = 125

# ----------------------------- PRIORS -----------------------------------------
const H_LOAD_IB_MU = 80.0
const H_LOAD_IB_SD = 0.25 * H_LOAD_IB_MU                   # 20
const H_LOAD_CE_MU = H_LOAD_IB_MU * LOAD_CE / LOAD_IB      # 500
const H_LOAD_CE_SD = 0.25 * H_LOAD_CE_MU                   # 125

const PRIOR_H_IB = truncated(Normal(H_LOAD_IB_MU, H_LOAD_IB_SD); lower = 0.01)
const PRIOR_H_CE = truncated(Normal(H_LOAD_CE_MU, H_LOAD_CE_SD); lower = 0.01)
const PRIOR_D_CE = truncated(Normal(D_TYP_CE, 0.5 * D_TYP_CE); lower = 0.01, upper = 4 * D_TYP_CE)

# --------------------------- DATA PRE-PROCESSING ------------------------------
# Since the model now STARTS from the measured frequency, the reason for removing the
# pre-event baseline (model starting at Δf = 0) no longer exists. Default: false, i.e.
# the initial condition is the raw measured Δf = f - 50 Hz.
# (If set to true, the baseline is subtracted first and the initial condition is the
#  deviation relative to the pre-event mean.)
REMOVE_BASELINE = false
BASELINE_WINDOW = (-5.0, -2.0)   # [s] relative to the event

# Window used for fitting AND plotting. The simulation STARTS at T_FIT[1], and that is
# the instant where the initial condition is imposed.
#   (-2.0, 20.0) -> starts 2 s before the detection instant (as before)
#   ( 0.0, 20.0) -> starts exactly at the detection instant (t = 0)
const T_FIT = (-2.0, 20.0)       # [s] relative to the event

# Number of samples (from the start of the window) averaged to obtain the initial Δf.
#   1 -> uses exactly the first measured sample (curves start exactly on the data)
#   3 -> averages 300 ms (less sensitive to noise, but the curve may start slightly
#        away from the first data point)
const IC_AVG_SAMPLES = 1

# The load step is smoothed with a logistic of this width [s] (differentiable for NUTS)
const STEP_WIDTH = 0.1

# --------------------------- PLOTTING / TEST ----------------------------------
const BAND_LEVEL = 0.99

# How the disturbance size kA of an UNSEEN (test) event is obtained:
#   :fit  -> kA_IB and kA_CE of each test event are calibrated (least squares, one pair per
#            posterior draw) on that event's data. The other system parameters come ONLY
#            from the training posterior.
#   :mean -> kA = exp(mean(muk)) learned from the training events
#   :z0   -> kA = exp(muk[i]) for every draw
const TEST_KA_MODE = :fit


# ===============================================================================
#                                PARAMETER CONTAINER
# ===============================================================================
# Index 1 = Iberian Peninsula (IB), index 2 = Central Europe (CE)
#   H   (s)  - Total inertia (generation + load)
#   D   (pu) - Damping coefficient (on SB)
#   R   (pu) - Droop characteristic
#   Tt  (s)  - Turbine time constant
#   A   (pu) - Disturbance magnitude (load step)
#   T12 (pu) - Tie-line synchronizing coefficient
#   t0  (s)  - Time of disturbance onset
#   Tg  (s)  - Governor time constant

struct TwoAreaParams{TP<:Real}
    H1::TP; D1::TP; R1::TP; Tt1::TP; A1::TP
    H2::TP; D2::TP; R2::TP; Tt2::TP; A2::TP
    T12::TP
    t0::TP
    Tg::Float64
end


# ===============================================================================
#       DISTURBANCE MODEL - Represents load changes (power imbalance)
# ===============================================================================
disturbance(t, A, t0) = A / (1 + exp(-(t - t0) / STEP_WIDTH))

# ===============================================================================
#           TWO-AREA SWING EQUATION WITH GOVERNOR DYNAMICS
# ===============================================================================
# States: u = [δ1, ω1, xg1, xt1,  δ2, ω2, xg2, xt2]
function modelled_swing_governor!(du, u, p::TwoAreaParams, t)

    δ1, ω1, xg1, xt1, δ2, ω2, xg2, xt2 = u

    ΔPL1 = disturbance(t, p.A1, p.t0)
    ΔPL2 = disturbance(t, p.A2, p.t0)

    # Tie-line power flowing from area 1 (IB) to area 2 (CE)
    ptie = p.T12 * sin(δ1 - δ2)

    # ---------------- Area IB ----------------
    dxg1 = (-xg1 - ω1 / p.R1) / p.Tg                      # Governor
    dxt1 = (-xt1 + xg1) / p.Tt1                           # Turbine
    dδ1 = 2π * FNOM * ω1
    dω1 = (xt1 - ΔPL1 - p.D1 * ω1 - ptie) / (2 * p.H1)    # Swing equation

    # ---------------- Area CE ----------------
    dxg2 = (-xg2 - ω2 / p.R2) / p.Tg
    dxt2 = (-xt2 + xg2) / p.Tt2
    dδ2 = 2π * FNOM * ω2
    dω2 = (xt2 - ΔPL2 - p.D2 * ω2 + ptie) / (2 * p.H2)

    du[1] = dδ1
    du[2] = dω1
    du[3] = dxg1
    du[4] = dxt1
    du[5] = dδ2
    du[6] = dω2
    du[7] = dxg2
    du[8] = dxt2

    return nothing
end


# ===============================================================================
#                INITIAL CONDITIONS FROM THE MEASURED FREQUENCY
# ===============================================================================
# u0 = [δ1, ω1, xg1, xt1, δ2, ω2, xg2, xt2] = [0, Δf_IB/FNOM, 0, 0, 0, Δf_CE/FNOM, 0, 0]
# Δf in Hz -> ω in pu: ω = Δf / FNOM
initial_state(Δf_IB, Δf_CE) = [0.0, Δf_IB / FNOM, 0.0, 0.0, 0.0, Δf_CE / FNOM, 0.0, 0.0]

# Initial Δf [Hz] of each event (one value per column of Y), from the first
# IC_AVG_SAMPLES samples of the (already cropped) window
initial_frequencies(Y) = vec(mean(Y[1:IC_AVG_SAMPLES, :], dims = 1))


# ===============================================================================
#                Numerical integration settings
# ===============================================================================
# Solves the ODE and returns (Δf_IB, Δf_CE) in Hz at the times ts (or nothing if it fails)
function solve_two_area(p::TwoAreaParams, ts, u0, tspan)

    u0_p = convert.(typeof(p.H1), u0)      # same type as the parameters (needed for NUTS/AD)

    prob = ODEProblem(
        modelled_swing_governor!,
        u0_p,
        tspan,
        p
    )

    # Extreme parameter values can make the trajectory diverge: the sample is then rejected
    sol = try
        solve(
            prob,
            Tsit5(),
            saveat = ts,
            dtmax  = 0.1,
            abstol = 1e-8,
            reltol = 1e-8,
            isoutofdomain = (u, p, t) -> any(!isfinite, u)
        )
    catch
        return nothing
    end

    (sol.retcode == ReturnCode.Success && length(sol.t) == length(ts)) || return nothing

    return FNOM .* sol[2, :], FNOM .* sol[6, :]
end


# ===============================================================================
#  BAYESIAN MODEL - Joint prior and likelihood
# ===============================================================================
# Disturbance size of event n in area IB/CE:   A = kA[n] * A_gen[n]
#   log kA[n] = muk + tauk * z[n],   z[n] ~ N(0,1)      (non-centred hierarchical prior)
#
# Initial condition of event n: f0_IB[n], f0_CE[n] (measured Δf at t = T_FIT[1], in Hz)
# ===============================================================================

@model function fit_all_unknown(
    y_IB,
    y_CE,
    ts,
    f0_IB,
    f0_CE,
    tspan
)

    # ----------------- Priors of parameters -----------------
    H_load_IB ~ PRIOR_H_IB                    # load inertia IB [s]
    H_load_CE ~ PRIOR_H_CE                    # load inertia CE [s]
    D_IB      ~ Uniform(0.01, 2 * D_TYP_IB)   # damping IB [pu on SB]
    D_CE      ~ PRIOR_D_CE                    # damping CE [pu on SB]
    Tt_IB     ~ Uniform(0.1, 2.0)             # turbine time constant IB [s]
    Tt_CE     ~ Uniform(0.1, 2.0)             # turbine time constant CE [s]
    T_tie     ~ Uniform(0.01, 10)             # tie-line coefficient between IB and CE [pu]

    # Real disturbance size (relative to the reference A_gen)
    muk_IB ~ Normal(0.0, 1.5)
    muk_CE ~ Normal(0.0, 1.5)
    tauk   ~ truncated(Normal(0.0, 0.7); lower = 0.0, upper = 3.0)
    z_IB   ~ filldist(Normal(0.0, 1.0), N_train)
    z_CE   ~ filldist(Normal(0.0, 1.0), N_train)

    # Real start of the disturbance relative to the detection instant [s]
    t_on ~ Uniform(-1.5, 1.0)

    # Measurement noise scale [Hz]
    sigma_IB ~ truncated(Normal(0.01, 0.01); lower = 0.002, upper = 0.1)
    sigma_CE ~ truncated(Normal(0.01, 0.01); lower = 0.002, upper = 0.1)

    Ttype = typeof(H_load_IB + H_load_CE + D_IB + D_CE + Tt_IB + Tt_CE + T_tie +
                   muk_IB + muk_CE + tauk + sum(z_IB) + sum(z_CE) + t_on)
    Δf_pred_IB = Ttype[]
    Δf_pred_CE = Ttype[]

    for n in 1:N_train

        kA_IB = exp(muk_IB + tauk * z_IB[n])
        kA_CE = exp(muk_CE + tauk * z_CE[n])

        # ----------------- Initial condition of event n (known frequencies) -----------------
        u0_n = initial_state(f0_IB[n], f0_CE[n])

        # ----------------- ODE solve -----------------
        p_candidate = TwoAreaParams(
            promote(
                H_op_IB[n] + H_load_IB, D_IB, R_op_IB[n], Tt_IB, kA_IB * A_op_IB[n],
                H_op_CE[n] + H_load_CE, D_CE, R_op_CE[n], Tt_CE, kA_CE * A_op_CE[n],
                T_tie,
                t_on
            )...,
            TG
        )

        sim = solve_two_area(p_candidate, ts, u0_n, tspan)

        if sim === nothing
            Turing.@addlogprob! -Inf
            return nothing
        end

        append!(Δf_pred_IB, sim[1])
        append!(Δf_pred_CE, sim[2])

    end

    # Likelihood (Normal: the peak is NOT treated as an outlier)
    for i in eachindex(y_IB)
        y_IB[i] ~ Normal(Δf_pred_IB[i], sigma_IB)
        y_CE[i] ~ Normal(Δf_pred_CE[i], sigma_CE)
    end

end


# Simulates one operating point for a given set of parameters and initial state u0
# (σ_IB = σ_CE = 0 returns the noise-free model)
function evaluate_model(p_candidate, ts, u0, tspan, σ_IB, σ_CE)

    H1, D1, R1, Tt1, A1, H2, D2, R2, Tt2, A2, T12, Tg, t0 = p_candidate

    param_candidate = TwoAreaParams(
        promote(H1, D1, R1, Tt1, A1, H2, D2, R2, Tt2, A2, T12, t0)...,
        Float64(Tg)
    )

    sim = solve_two_area(param_candidate, ts, u0, tspan)
    sim === nothing && return nothing

    y_IB = sim[1] .+ σ_IB .* randn(length(sim[1]))
    y_CE = sim[2] .+ σ_CE .* randn(length(sim[2]))

    return y_IB, y_CE
end


# ===============================================================================
#                   Get Data of frequency and OP characterization
# ===============================================================================
# Value of one labelled row of the info_*_op.csv file (one value per operating point)
function get_op_row(df, name)
    labels = strip.(String.(df[:, 1]))
    i = findfirst(==(name), labels)
    i === nothing && error("Row '$name' not found. Rows: $labels")
    return Float64[df[i, j] for j in 2:ncol(df)]
end

# Subtracts, column by column, the mean of the pre-event window
function remove_baseline(t, Y)
    pre = findall(x -> BASELINE_WINDOW[1] <= x <= BASELINE_WINDOW[2], t)

    (isempty(pre) || !REMOVE_BASELINE) && return Y

    Y0 = copy(Y)

    for n in axes(Y, 2)
        Y0[:, n] .-= mean(Y[pre, n])
    end

    return Y0
end

# Keeps only the samples inside the fit window T_FIT
function crop_window(t, Y_IB, Y_CE)
    keep = findall(x -> T_FIT[1] <= x <= T_FIT[2], t)
    isempty(keep) && error("No samples inside T_FIT = $T_FIT")
    return t[keep], Y_IB[keep, :], Y_CE[keep, :]
end

# Prints the initial conditions used for each operating point
function print_initial_conditions(label, t0, f0_IB, f0_CE)
    println("\nInitial conditions ($label), imposed at t = ", round(t0, digits = 3), " s:")
    for n in eachindex(f0_IB)
        println("  Operating point ", n,
                ":  Δf_IB(t0) = ", round(f0_IB[n], digits = 4), " Hz",
                "   Δf_CE(t0) = ", round(f0_CE[n], digits = 4), " Hz")
    end
end

# ---------------------------- TRAINING DATA -----------------------------------
all_data_IB = CSV.read(joinpath(DATA_DIR, "train", "real_model_data_train_IB.csv"), DataFrame)
all_data_CE = CSV.read(joinpath(DATA_DIR, "train", "real_model_data_train_CE.csv"), DataFrame)

real_time = Float64.(all_data_IB[:, 1])
all(real_time .≈ Float64.(all_data_CE[:, 1])) ||
    error("IB and CE files do not share the same time vector (train)")

Y_IB = remove_baseline(real_time, Matrix{Float64}(all_data_IB[:, 2:end]))
Y_CE = remove_baseline(real_time, Matrix{Float64}(all_data_CE[:, 2:end]))
real_time, Y_IB, Y_CE = crop_window(real_time, Y_IB, Y_CE)

real_data_IB = vec(Y_IB)     # column by column: freq_1, freq_2, ...
real_data_CE = vec(Y_CE)

# Known initial frequencies of each training event [Hz]
f0_IB = initial_frequencies(Y_IB)
f0_CE = initial_frequencies(Y_CE)

all_data_op = CSV.read(joinpath(DATA_DIR, "train", "info_train_op.csv"), DataFrame)

H_op_IB = get_op_row(all_data_op, "H_gen_IB")
R_op_IB = get_op_row(all_data_op, "R_gen_IB")
A_op_IB = get_op_row(all_data_op, "A_gen_IB") ./ SB     # A_gen in MW -> pu on SB
H_op_CE = get_op_row(all_data_op, "H_gen_CE")
R_op_CE = get_op_row(all_data_op, "R_gen_CE")
A_op_CE = get_op_row(all_data_op, "A_gen_CE") ./ SB

N_train = length(H_op_IB)

size(Y_IB, 2) == N_train || error("Number of IB columns differs from the operating points (train)")
size(Y_CE, 2) == N_train || error("Number of CE columns differs from the operating points (train)")

tspan = (minimum(real_time), maximum(real_time))

println("Training operating points: ", N_train)
print_initial_conditions("train", tspan[1], f0_IB, f0_CE)


# ===============================================================================
#                           DEFINE BAYESIAN MODEL
# ===============================================================================
model_all = fit_all_unknown(
    real_data_IB,        # Observed measurements IB
    real_data_CE,        # Observed measurements CE
    real_time,           # Measurement times
    f0_IB,               # Known initial Δf IB of each event [Hz]
    f0_CE,               # Known initial Δf CE of each event [Hz]
    tspan                # Integration interval
)


# ===============================================================================
# POSTERIOR SAMPLING - MCMC Inference
# ===============================================================================
N_samples = 2000
N_tune = 250
N_chains = 2
N_PRED = 300          # number of posterior draws used for the trajectories


chain_nuts = sample(
    model_all,
    NUTS(N_tune, 0.85),
    MCMCThreads(),
    N_samples,
    N_chains;
    discard_adapt = true
)

# (describe() does not work with FlexiChains, the default chain type in recent Turing)
display(chain_nuts)


# ==========================================================
#           Posterior draws
# ==========================================================

H_IB   = vec(Array(chain_nuts[:H_load_IB]))
H_CE   = vec(Array(chain_nuts[:H_load_CE]))
D_IB   = vec(Array(chain_nuts[:D_IB]))
D_CE   = vec(Array(chain_nuts[:D_CE]))
Tt_IB  = vec(Array(chain_nuts[:Tt_IB]))
Tt_CE  = vec(Array(chain_nuts[:Tt_CE]))
T_tie  = vec(Array(chain_nuts[:T_tie]))
muk_IB = vec(Array(chain_nuts[:muk_IB]))
muk_CE = vec(Array(chain_nuts[:muk_CE]))
tauk   = vec(Array(chain_nuts[:tauk]))
t_on   = vec(Array(chain_nuts[:t_on]))
sig_IB = vec(Array(chain_nuts[:sigma_IB]))
sig_CE = vec(Array(chain_nuts[:sigma_CE]))

# Draws of the vector parameters z_IB[n], z_CE[n] (event-specific disturbance offsets)
function vector_draws(chain, name::Symbol, N)
    try
        # FlexiChains: the whole vector is stored as one entry per draw
        raw = vec(Array(chain[name]))
        return [Float64[v[n] for v in raw] for n in 1:N]
    catch
        # MCMCChains: one column per element, named "z_IB[1]", "z_IB[2]", ...
        return [vec(Array(chain[Symbol("$(name)[$n]")])) for n in 1:N]
    end
end

z_IB_draws = vector_draws(chain_nuts, :z_IB, N_train)
z_CE_draws = vector_draws(chain_nuts, :z_CE, N_train)

# Random indices for posterior predictions
idx = rand(1:length(H_IB), N_PRED)

function report(name, x, note = "")
    q = quantile(x, [0.025, 0.975])
    println("  ", rpad(name, 10), " = ", round(mean(x), digits = 3),
            "   95% CI [", round(q[1], digits = 3), ", ", round(q[2], digits = 3), "]", note)
end

println("\nPosterior means (and 95% credible intervals):")
report("H_load_IB", H_IB, "   (prior mean: $(H_LOAD_IB_MU))")
report("H_load_CE", H_CE, "   (prior mean: $(H_LOAD_CE_MU))")
report("D_IB",      D_IB, "   (typical: $(D_TYP_IB))")
report("D_CE",      D_CE, "   (typical: $(D_TYP_CE))")
report("Tt_IB",     Tt_IB)
report("Tt_CE",     Tt_CE)
report("T_tie",     T_tie)
report("t_on",      t_on, "   [s]")
report("sigma_IB",  sig_IB, " Hz")
report("sigma_CE",  sig_CE, " Hz")
for n in 1:N_train
    report("kA_IB[$n]", exp.(muk_IB .+ tauk .* z_IB_draws[n]), "   (real A / A_gen)")
    report("kA_CE[$n]", exp.(muk_CE .+ tauk .* z_CE_draws[n]), "   (real A / A_gen)")
end


# ==========================================================
#           Posterior Histograms
# ==========================================================

function plot_posterior_histogram(x, ttl; prior = nothing)
    p = histogram(
        x,
        bins = 30,
        normalize = :pdf,
        xlabel = "Parameter value",
        ylabel = "Density",
        title = ttl,
        label = "Posterior",
        legend = prior === nothing ? false : :topleft
    )
    return p
end

p1 = plot_posterior_histogram(H_IB,  "Load inertia H_load - IB [s]"; prior = PRIOR_H_IB)
p2 = plot_posterior_histogram(H_CE,  "Load inertia H_load - CE [s]"; prior = PRIOR_H_CE)
p3 = plot_posterior_histogram(D_IB,  "Damping D - IB [pu on SB]")
p4 = plot_posterior_histogram(D_CE,  "Damping D - CE [pu on SB]"; prior = PRIOR_D_CE)
p5 = plot_posterior_histogram(Tt_IB, "Turbine time constant Tt - IB [s]")
p6 = plot_posterior_histogram(Tt_CE, "Turbine time constant Tt - CE [s]")
p7 = plot_posterior_histogram(T_tie, "Tie-line coefficient T [pu]")

p8 = plot(
    legend = false,
    grid = false,
    framestyle = :none
)

fig = plot(
    p1, p2, p3, p4, p5, p6, p7, p8,
    layout = (4, 2),
    size = (1000, 1100)
)

display(fig)
savefig(fig, "posterior_histograms_IB_CE_IC.png")


# ==========================================================
#           Trajectories (training and testing)
# ==========================================================
# ka_mode:
#   :train -> kA = exp(muk + tauk * z[n]) with the posterior draws of z (training events)
#   :fit   -> kA_IB, kA_CE calibrated on the event data, draw by draw (see TEST_KA_MODE)
#   :mean  -> kA = exp(mean(muk))
#   :z0    -> kA = exp(muk[i])
#
# The initial state of each event is built from the first samples of Y_IB / Y_CE, so all
# the trajectories (and the credible band) start at the measured frequency.

function plot_trajectories(
    Y_IB, Y_CE, ts,
    H_IB_op, R_IB_op, A_IB_op,
    H_CE_op, R_CE_op, A_CE_op,
    tspan, filename;
    ka_mode = :train,
    ZIB = nothing,
    ZCE = nothing
)
    N = size(Y_IB, 2)

    @assert size(Y_CE, 2) == N
    @assert size(Y_IB, 1) == length(ts)
    @assert size(Y_CE, 1) == length(ts)
    ka_mode in (:train, :fit, :mean, :z0) || error("Unknown ka_mode = $ka_mode")

    q_lo = (1 - BAND_LEVEL) / 2
    q_hi = 1 - q_lo
    band_label = "Posterior mean ($(round(Int, 100 * BAND_LEVEL))% model interval)"

    # Known initial frequencies of every event [Hz]
    f0_IB_all = initial_frequencies(Y_IB)
    f0_CE_all = initial_frequencies(Y_CE)

    # Weights of the least-squares calibration (:fit): 1 / noise scale of each area
    w = vcat(fill(1 / mean(sig_IB), length(ts)), fill(1 / mean(sig_CE), length(ts)))

    p = plot(
        layout = (N, 2),
        size = (1000, 300 * N)
    )

    for n in 1:N

        # Initial state of event n: [0, Δf_IB/50, 0, 0, 0, Δf_CE/50, 0, 0]
        u0n = initial_state(f0_IB_all[n], f0_CE_all[n])

        # Parameter vector of operating point n for posterior draw i
        make_p(i, kIB, kCE) = [
            H_IB_op[n] + H_IB[i],
            D_IB[i],
            R_IB_op[n],
            Tt_IB[i],
            kIB * A_IB_op[n],

            H_CE_op[n] + H_CE[i],
            D_CE[i],
            R_CE_op[n],
            Tt_CE[i],
            kCE * A_CE_op[n],

            T_tie[i],
            TG,
            t_on[i]
        ]

        trajs_IB = Vector{Vector{Float64}}()
        trajs_CE = Vector{Vector{Float64}}()
        kfit_IB = Float64[]
        kfit_CE = Float64[]

        for i in idx

            if ka_mode == :train

                kIB = exp(muk_IB[i] + tauk[i] * ZIB[n][i])
                kCE = exp(muk_CE[i] + tauk[i] * ZCE[n][i])
                sim = evaluate_model(make_p(i, kIB, kCE), ts, u0n, tspan, 0.0, 0.0)
                sim === nothing && continue
                yIB, yCE = sim

            elseif ka_mode == :mean

                kIB = exp(mean(muk_IB))
                kCE = exp(mean(muk_CE))
                sim = evaluate_model(make_p(i, kIB, kCE), ts, u0n, tspan, 0.0, 0.0)
                sim === nothing && continue
                yIB, yCE = sim

            elseif ka_mode == :z0

                kIB = exp(muk_IB[i])
                kCE = exp(muk_CE[i])
                sim = evaluate_model(make_p(i, kIB, kCE), ts, u0n, tspan, 0.0, 0.0)
                sim === nothing && continue
                yIB, yCE = sim

            else  # :fit

                # With a non-zero initial condition the response is
                #     y(kIB, kCE) = y0 + kIB * dA + kCE * dB
                # where y0 is the FREE response (no disturbance, kA = 0) coming from the
                # initial condition, and dA, dB are the responses to a unit disturbance
                # in IB / CE alone (relative to y0). Three simulations are enough.
                sim0 = evaluate_model(make_p(i, 0.0, 0.0), ts, u0n, tspan, 0.0, 0.0)
                simA = evaluate_model(make_p(i, 1.0, 0.0), ts, u0n, tspan, 0.0, 0.0)
                simB = evaluate_model(make_p(i, 0.0, 1.0), ts, u0n, tspan, 0.0, 0.0)
                (sim0 === nothing || simA === nothing || simB === nothing) && continue

                dA_IB = simA[1] .- sim0[1];  dA_CE = simA[2] .- sim0[2]
                dB_IB = simB[1] .- sim0[1];  dB_CE = simB[2] .- sim0[2]

                X = [dA_IB dB_IB; dA_CE dB_CE]
                y = vcat(Y_IB[:, n] .- sim0[1], Y_CE[:, n] .- sim0[2])

                k = (w .* X) \ (w .* y)
                k = clamp.(k, 0.0, 50.0)          # disturbance sizes must be positive

                yIB = sim0[1] .+ k[1] .* dA_IB .+ k[2] .* dB_IB
                yCE = sim0[2] .+ k[1] .* dA_CE .+ k[2] .* dB_CE

                push!(kfit_IB, k[1])
                push!(kfit_CE, k[2])
            end

            push!(trajs_IB, Float64.(yIB))
            push!(trajs_CE, Float64.(yCE))
        end

        if isempty(trajs_IB)
            @warn "No valid trajectories for operating point $n"
            continue
        end

        if ka_mode == :fit
            println("  Operating point $n: calibrated kA_IB = ",
                    round(median(kfit_IB), digits = 3),
                    "   kA_CE = ", round(median(kfit_CE), digits = 3),
                    "   (compare with the kA of the training events)")
        end

        trajs_IB_mat = reduce(hcat, trajs_IB)
        trajs_CE_mat = reduce(hcat, trajs_CE)

        areas = (
            ("IB", Y_IB, trajs_IB_mat),
            ("CE", Y_CE, trajs_CE_mat)
        )

        for (c, (area, Y, trajs)) in enumerate(areas)
            k = 2 * (n - 1) + c

            mean_traj = vec(mean(trajs, dims = 2))

            lower = [quantile(view(trajs, j, :), q_lo) for j in axes(trajs, 1)]
            upper = [quantile(view(trajs, j, :), q_hi) for j in axes(trajs, 1)]

            plot!(
                p[k],
                ts, Y[:, n];
                color = :black,
                linestyle = :dash,
                linewidth = 2,
                label = "Observed data",
                title = "$area - Operating point $n",
                xlabel = n == N ? "Time [s]" : "",
                ylabel = "Δf [Hz]",
                legend = k == 1 ? :bottomright : false
            )

            plot!(
                p[k],
                ts, mean_traj;
                ribbon = (
                    mean_traj .- lower,
                    upper .- mean_traj
                ),
                fillalpha = 0.25,
                color = :blue,
                linewidth = 2,
                label = band_label
            )

            # # Marker of the imposed initial condition (curve start)
            # scatter!(
            #     p[k],
            #     [ts[1]], [mean_traj[1]];
            #     color = :red,
            #     markersize = 5,
            #     label = k == 1 ? "Initial condition" : ""
            # )
        end
    end

    display(p)
    savefig(p, filename)

    return p
end


# ==========================================================
#           TRAINING TRAJECTORIES
# ==========================================================

plot_trajectories(
    Y_IB, Y_CE, real_time,
    H_op_IB, R_op_IB, A_op_IB,
    H_op_CE, R_op_CE, A_op_CE,
    tspan,
    "training_trajectories_IB_CE_IC.png";
    ka_mode = :train,
    ZIB = z_IB_draws,
    ZCE = z_CE_draws
)


# ==========================================================
#           TESTING TRAJECTORIES
# ==========================================================
all_data_IB = CSV.read(joinpath(DATA_DIR, "test", "real_model_data_test_IB.csv"), DataFrame)
all_data_CE = CSV.read(joinpath(DATA_DIR, "test", "real_model_data_test_CE.csv"), DataFrame)

real_time = Float64.(all_data_IB[:, 1])
all(real_time .≈ Float64.(all_data_CE[:, 1])) ||
    error("IB and CE files do not share the same time vector (test)")

Y_IB = remove_baseline(real_time, Matrix{Float64}(all_data_IB[:, 2:end]))
Y_CE = remove_baseline(real_time, Matrix{Float64}(all_data_CE[:, 2:end]))
real_time, Y_IB, Y_CE = crop_window(real_time, Y_IB, Y_CE)

all_data_op = CSV.read(joinpath(DATA_DIR, "test", "info_test_op.csv"), DataFrame)

H_op_IB = get_op_row(all_data_op, "H_gen_IB")
R_op_IB = get_op_row(all_data_op, "R_gen_IB")
A_op_IB = get_op_row(all_data_op, "A_gen_IB") ./ SB
H_op_CE = get_op_row(all_data_op, "H_gen_CE")
R_op_CE = get_op_row(all_data_op, "R_gen_CE")
A_op_CE = get_op_row(all_data_op, "A_gen_CE") ./ SB

N_test = length(H_op_IB)

size(Y_IB, 2) == N_test || error("Number of IB columns differs from the operating points (test)")
size(Y_CE, 2) == N_test || error("Number of CE columns differs from the operating points (test)")

tspan_test = (minimum(real_time), maximum(real_time))

println("Testing operating points: ", N_test, "   (TEST_KA_MODE = :", TEST_KA_MODE, ")")
print_initial_conditions("test", tspan_test[1],
                         initial_frequencies(Y_IB), initial_frequencies(Y_CE))

plot_trajectories(
    Y_IB, Y_CE, real_time,
    H_op_IB, R_op_IB, A_op_IB,
    H_op_CE, R_op_CE, A_op_CE,
    tspan_test,
    "testing_trajectories_IB_CE_IC.png";
    ka_mode = TEST_KA_MODE
)


println("\nDone. Figures saved:")
println("  posterior_histograms_IB_CE_IC.png")
println("  training_trajectories_IB_CE_IC.png")
println("  testing_trajectories_IB_CE_IC.png")
