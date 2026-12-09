#=
Two_Areas_IB_CE_LSQ_v3.jl
Calibração do modelo de duas áreas (Península Ibérica + Europa Central)
por MÍNIMOS QUADRADOS — versão 3, otimização conjunta.

1. Os quatro eventos são ajustados simultaneamente.
2. H, D e R são lidos dos CSV e mantidos fixos, mas específicos de cada evento.
3. dP, alpha, t0, b_IB e b_CE são parâmetros próprios de cada evento.
4. T12 é comum aos quatro eventos; TG e TT são fixos.
5. A função objetivo é a média dos erros quadráticos normalizados.
6. São guardados gráficos e métricas individuais e globais.
=#

using CSV
using DataFrames
using Dates
using DifferentialEquations
using Plots
using Statistics
using Optim
using Random

# ============================================================
# 1. CONFIGURAÇÃO
# ============================================================

BASE_DIR   = raw"C:\Users\olive\Documents\FEUP\BII\Two_Areas\Final_Output"
DATA_DIR2  = joinpath(BASE_DIR, "Lowest_Frequencies")
EVENTS_DIR = joinpath(BASE_DIR, "Frequency_Events")

FILE_IB      = joinpath(BASE_DIR, "Sum_H_R_D_IB.csv")
FILE_CE      = joinpath(BASE_DIR, "Sum_H_R_D_CE.csv")
FILE_EVENTOS = joinpath(DATA_DIR2, "Porto_lowest_frequencies.csv")

OUTPUT_DIR = joinpath(@__DIR__, "Results_LSQ")
mkpath(OUTPUT_DIR)

# Quatro eventos selecionados
SELECTED_EVENTS = [
    "2026-05-19 08:16:50",
    "2026-07-01 14:50:00",
    "2026-08-13 16:14:26",
    "2026-08-19 14:36:40",
]

# --- Tempo ---------------------------------------------------

T_STEP      = 10.0
T_PLOT_PRE  = 5.0
T_PLOT_POST = 20.0

T_DATA_PRE  = 60.0
T_DATA_POST = 60.0

T_END = T_STEP + T_PLOT_POST
FNOM  = 50.0

GRID   = collect(range(-T_PLOT_PRE, T_PLOT_POST; length=401))
SAVEAT = GRID .+ T_STEP

# --- Parâmetros fixos ----------------------------------------

TT       = 0.5
TG_FIXED = 0.5

# --- Limites dos parâmetros ---------------------------------

ABS_BOUNDS = Dict(
    :dP    => (0.05, 5.0, true),
    :alpha => (0.05, 1.0, false),
    :t0    => (-3.0, 1.0, false),
    :T12   => (0.1, 6.0, true),
    :TG    => (0.2, 1.5, true),
    :b_IB  => (-0.03, 0.01, false),
    :b_CE  => (-0.03, 0.01, false),
)

# Valores iniciais
DP_INIT    = 1.0
ALPHA_INIT = 1.0
T0_INIT    = -0.8
T12_INIT   = 1.5

# --- Função objetivo -----------------------------------------

T_WEIGHT_CUT = 15.0
W_TAIL       = 0.3

WEIGHTS = [
    t <= T_WEIGHT_CUT ? 1.0 : W_TAIL
    for t in GRID
]

# --- Otimização ----------------------------------------------

N_STARTS    = 20 # 6
MAX_ITER    = 5000 # 2000
MIN_SAMPLES = 10

Random.seed!(1234)


# ============================================================
# 2. LEITURA E TRATAMENTO DOS DADOS
# ============================================================

function parse_datetime(x)

    ismissing(x) && return missing
    x isa DateTime && return x

    s = strip(string(x))

    s = replace(s, r"Z$" => "")
    s = replace(s, r"[+-]\d{2}:\d{2}$" => "")

    for fmt in (
        dateformat"yyyy-mm-dd HH:MM:SS.s",
        dateformat"yyyy-mm-dd HH:MM:SS",
        dateformat"yyyy-mm-ddTHH:MM:SS.s",
        dateformat"yyyy-mm-ddTHH:MM:SS"
    )

        try
            return DateTime(s, fmt)
        catch
        end

    end

    if length(s) >= 23

        for fmt in (
            dateformat"yyyy-mm-dd HH:MM:SS.s",
            dateformat"yyyy-mm-ddTHH:MM:SS.s"
        )

            try
                return DateTime(s[1:23], fmt)
            catch
            end

        end

    end

    if length(s) >= 19

        try
            return DateTime(s[1:19], dateformat"yyyy-mm-dd HH:MM:SS")
        catch
        end

    end

    return missing

end


# ------------------------------------------------------------
# Leitura dos eventos
# ------------------------------------------------------------

isfile(FILE_EVENTOS) ||
    error("Ficheiro de eventos não encontrado: $FILE_EVENTOS")

df_eventos = CSV.read(FILE_EVENTOS, DataFrame)

:timestamp in propertynames(df_eventos) ||
    error("A coluna timestamp não existe em $FILE_EVENTOS")

EVENTOS = DateTime[]

for t in df_eventos.timestamp

    dt = parse_datetime(t)

    if ismissing(dt)
        @warn "Timestamp inválido ignorado" timestamp=t
    else
        push!(EVENTOS, dt)
    end

end

isempty(EVENTOS) &&
    error("Sem timestamps válidos em $FILE_EVENTOS")

EVENTOS = sort!(unique(EVENTOS))

println("Número de eventos encontrados: ", length(EVENTOS))


# ------------------------------------------------------------
# Leitura dos parâmetros H, R e D
# ------------------------------------------------------------

function read_parameter_file(path)

    isfile(path) ||
        error("Ficheiro de parâmetros não encontrado: $path")

    df = CSV.read(path, DataFrame)

    rename!(df, Symbol.(strip.(String.(names(df))))

    )

    :timestamp in propertynames(df) ||
        error("Falta a coluna timestamp em $path")

    function findcol(cands)

        for c in cands
            c in propertynames(df) && return c
        end

        return nothing

    end

    hc = findcol([:Sum_H, :H, :sum_H, :Somatorio_H])
    rc = findcol([:Sum_R, :R, :sum_R, :Somatorio_R])
    dc = findcol([:Sum_D, :D, :sum_D, :Somatorio_D])

    (hc !== nothing && rc !== nothing && dc !== nothing) ||
        error("Não encontrei H, R e D em $path. Colunas: $(names(df))")

    tofloat(x) = begin
        v = tryparse(Float64, strip(string(x)))
        v === nothing ? NaN : v
    end

    df.timestamp = [parse_datetime(x) for x in df.timestamp]

    df.H = [tofloat(x) for x in df[!, hc]]
    df.R = [tofloat(x) for x in df[!, rc]]
    df.D = [tofloat(x) for x in df[!, dc]]

    filter!(
        r ->
            !ismissing(r.timestamp) &&
            isfinite(r.H) &&
            isfinite(r.R) &&
            isfinite(r.D),
        df
    )

    sort!(df, :timestamp)

    return df

end


# Seleciona os parâmetros correspondentes à data do evento.
# Quando existem várias linhas no mesmo dia, utiliza a última.

function parameters_for_date(df, event_date)

    rows = filter(r -> Date(r.timestamp) == event_date, df)

    nrow(rows) > 0 ||
        error("Não existem parâmetros para $event_date")

    r = rows[end, :]

    return (
        H = r.H,
        R = r.R,
        D = r.D
    )

end


# ------------------------------------------------------------
# Localização dos ficheiros de frequência
# ------------------------------------------------------------

function measurement_files(event)

    event_stamp = Dates.format(event, dateformat"yyyymmdd_HHMMSS")

    isdir(EVENTS_DIR) ||
        error("Pasta de eventos não encontrada: $EVENTS_DIR")

    folders = filter(readdir(EVENTS_DIR)) do folder

        isdir(joinpath(EVENTS_DIR, folder)) &&
        endswith(folder, event_stamp)

    end

    if isempty(folders)

        @warn "Não foi encontrada pasta para este evento" event event_stamp

        return (nothing, nothing, nothing)

    end

    event_folder = joinpath(EVENTS_DIR, first(sort(folders)))

    function find_city_file(candidates)

        available = readdir(event_folder; join=true)

        for candidate in candidates

            target = lowercase(candidate)

            m = findfirst(available) do fp

                nm = lowercase(basename(fp))

                isfile(fp) &&
                (nm == target || nm == target * ".csv")

            end

            m !== nothing && return available[m]

        end

        @warn "Ficheiro esperado não encontrado" event_folder candidates

        return nothing

    end

    porto = find_city_file(["Porto.csv", "Porto"])

    malaga = find_city_file(["Malaga.csv", "Malaga"])

    belfort = find_city_file([
        "Belfort_Cedex.csv",
        "Belfort_Cedex",
        "Belfort-Cedex.csv",
        "Belfort-Cedex"
    ])

    return (porto, malaga, belfort)

end


# ------------------------------------------------------------
# Leitura das frequências
# ------------------------------------------------------------

function read_frequency_file(path, requested_column)

    if path === nothing || !isfile(path)

        @warn "Ficheiro de medição não encontrado" path

        return nothing

    end

    df = CSV.read(path, DataFrame)

    rename!(df, Symbol.(strip.(String.(names(df))))

    )

    tcol = findfirst(
        c -> lowercase(string(c)) == "timestamp",
        names(df)
    )

    tcol === nothing &&
        (@warn "Coluna timestamp não encontrada" path; return nothing)

    timestamp_col = names(df)[tcol]

    req = lowercase(requested_column)

    col = findfirst(
        c -> lowercase(string(c)) == req,
        names(df)
    )

    if col === nothing && requested_column == "Belfort"

        col = findfirst(
            c -> lowercase(string(c)) in ["belfort-cedex", "belfort_cedex"],
            names(df)
        )

    end

    if col === nothing

        other = filter(c -> c != timestamp_col, names(df))

        length(other) == 1 ||
            (@warn "Coluna de frequência não encontrada" path requested_column; return nothing)

        frequency_col = only(other)

    else

        frequency_col = names(df)[col]

    end

    ts = DateTime[]
    vals = Float64[]

    for row in eachrow(df)

        t = parse_datetime(row[timestamp_col])

        v = tryparse(Float64, strip(string(row[frequency_col])))

        (
            ismissing(t) ||
            v === nothing ||
            !isfinite(v) ||
            !(40.0 <= v <= 60.0)
        ) && continue

        push!(ts, t)
        push!(vals, v)

    end

    out = DataFrame(
        timestamp = ts,
        frequency = vals
    )

    sort!(out, :timestamp)

    return nrow(out) == 0 ? nothing : out

end


# ------------------------------------------------------------
# Seleção da janela temporal
# ------------------------------------------------------------

function event_window(df, event; pre=T_DATA_PRE, post=T_DATA_POST)

    (df === nothing || nrow(df) == 0) && return nothing

    start_t = event - Millisecond(round(Int, pre * 1000))
    end_t   = event + Millisecond(round(Int, post * 1000))

    selected = filter(
        r -> start_t <= r.timestamp <= end_t,
        df
    )

    nrow(selected) == 0 && return nothing

    selected.time = [
        Dates.value(t - event) / 1000
        for t in selected.timestamp
    ]

    selected.delta_f = selected.frequency .- FNOM

    return selected

end


# ------------------------------------------------------------
# Escolha da medição ibérica
# ------------------------------------------------------------

function iberian_measurement(porto, malaga, event)

    p = event_window(porto, event)
    m = event_window(malaga, event)

    np = p === nothing ? 0 : nrow(p)
    nm = m === nothing ? 0 : nrow(m)

    np == 0 && nm == 0 &&
        return (data=nothing, source="sem dados")

    return np >= nm ?
        (data=p, source="Porto") :
        (data=m, source="Málaga")

end


# ------------------------------------------------------------
# Interpolação das medições
# ------------------------------------------------------------

function interpolate_measurements(df, grid)

    out = Union{Missing,Float64}[
        missing for _ in grid
    ]

    (df === nothing || nrow(df) == 0) && return out

    x = Float64.(df.time)
    y = Float64.(df.delta_f)

    order = sortperm(x)

    x = x[order]
    y = y[order]

    for (i, t) in enumerate(grid)

        (t < x[1] || t > x[end]) && continue

        j = searchsortedfirst(x, t)

        if j <= length(x) && isapprox(x[j], t; atol=1e-8)

            out[i] = y[j]

        elseif j > 1 && j <= length(x)

            α = (t - x[j-1]) / (x[j] - x[j-1])

            out[i] = y[j-1] + α * (y[j] - y[j-1])

        end

    end

    return out

end


# ------------------------------------------------------------
# Seleção estrita dos quatro eventos
# ------------------------------------------------------------

if !isempty(SELECTED_EVENTS)

    selected_dt = Set(
        DateTime(s, dateformat"yyyy-mm-dd HH:MM:SS")
        for s in SELECTED_EVENTS
    )

    EVENTOS = [
        e for e in EVENTOS
        if floor(e, Second) in selected_dt
    ]

    found = Set(
        Dates.format(floor(e, Second), dateformat"yyyy-mm-dd HH:MM:SS")
        for e in EVENTOS
    )

    missing_events = setdiff(Set(SELECTED_EVENTS), found)

    isempty(missing_events) ||
        error("Eventos selecionados não encontrados no CSV: $(collect(missing_events))")

end

length(EVENTOS) == 4 ||
    error("Esperavam-se exatamente 4 eventos; foram encontrados $(length(EVENTOS)).")

println("Eventos a processar conjuntamente: ", length(EVENTOS))


# ============================================================
# 3. MODELO DINÂMICO
# ============================================================

# p = (H1, R1, D1, H2, R2, D2, dPL1, dPL2, t_on, T12, TG)

function two_area_model!(du, u, p, t)

    w1, pm1, pv1, d1, w2, pm2, pv2, d2 = u

    H1, R1, D1, H2, R2, D2, dPL1, dPL2, t_on, T12, TG = p

    on = t >= t_on

    ΔP1 = on ? dPL1 : 0.0
    ΔP2 = on ? dPL2 : 0.0

    ptie = T12 * sin(d1 - d2)

    du[1] = (pm1 - D1*w1 - ΔP1 - ptie) / (2H1)
    du[2] = (pv1 - pm1) / TT
    du[3] = (-w1/R1 - pv1) / TG
    du[4] = 2π * FNOM * w1

    du[5] = (pm2 - D2*w2 - ΔP2 + ptie) / (2H2)
    du[6] = (pv2 - pm2) / TT
    du[7] = (-w2/R2 - pv2) / TG
    du[8] = 2π * FNOM * w2

    return nothing

end


# ------------------------------------------------------------
# Simulação do modelo para um evento
# ------------------------------------------------------------

function model_curves(θ::Dict{Symbol,Float64})

    t_on = T_STEP + θ[:t0]

    dP1 = θ[:alpha] * θ[:dP]
    dP2 = (1.0 - θ[:alpha]) * θ[:dP]

    p = (
        θ[:H_IB], θ[:R_IB], θ[:D_IB],
        θ[:H_CE], θ[:R_CE], θ[:D_CE],
        dP1, dP2,
        t_on,
        θ[:T12],
        θ[:TG]
    )

    prob = ODEProblem(
        two_area_model!,
        zeros(8),
        (0.0, T_END),
        p
    )

    sol = solve(
        prob,
        Tsit5();
        saveat=SAVEAT,
        tstops=[t_on],
        reltol=1e-7,
        abstol=1e-9
    )

    length(sol.t) == length(SAVEAT) || return nothing

    f_ib = FNOM .* [u[1] for u in sol.u] .+ θ[:b_IB]
    f_ce = FNOM .* [u[5] for u in sol.u] .+ θ[:b_CE]

    (all(isfinite, f_ib) && all(isfinite, f_ce)) ||
        return nothing

    return f_ib, f_ce

end


# ============================================================
# 4. PARAMETRIZAÇÃO DA OTIMIZAÇÃO CONJUNTA
# ============================================================

struct Spec

    name::Symbol
    lo::Float64
    hi::Float64
    uselog::Bool

end


sigmoid(u) = 1.0 / (1.0 + exp(-u))

logit(f) = log(f / (1.0 - f))


function u_to_p(s::Spec, u)

    f = sigmoid(u)

    return s.uselog ?
        exp(log(s.lo) + f*(log(s.hi)-log(s.lo))) :
        s.lo + f*(s.hi-s.lo)

end


function p_to_u(s::Spec, p)

    pc = clamp(p, s.lo, s.hi)

    f = s.uselog ?
        (log(pc)-log(s.lo))/(log(s.hi)-log(s.lo)) :
        (pc-s.lo)/(s.hi-s.lo)

    return logit(clamp(f, 0.02, 0.98))

end


# ------------------------------------------------------------
# Parâmetros da otimização
# ------------------------------------------------------------

# function make_joint_specs(events_data)

#     specs = Spec[]

#     # T12 comum aos quatro eventos

#     lo, hi, lg = ABS_BOUNDS[:T12]

#     push!(specs, Spec(:T12, lo, hi, lg))

#     # Parâmetros próprios de cada evento

#     for (i, _) in enumerate(events_data)

#         for name in (:dP, :alpha, :t0, :b_IB, :b_CE)

#             lo, hi, lg = ABS_BOUNDS[name]

#             push!(
#                 specs,
#                 Spec(
#                     Symbol(string(name), "_E", string(i)),
#                     lo,
#                     hi,
#                     lg
#                 )
#             )

#         end

#     end

#     return specs

# end


function make_joint_specs(events_data; include_T12=true)

    specs = Spec[]

    # T12 comum aos quatro eventos (opcional)
    if include_T12
        lo, hi, lg = ABS_BOUNDS[:T12]
        push!(specs, Spec(:T12, lo, hi, lg))
    end

    # Parâmetros próprios de cada evento
    for (i, _) in enumerate(events_data)

        for name in (:dP, :alpha, :t0, :b_IB, :b_CE)

            lo, hi, lg = ABS_BOUNDS[name]

            push!(
                specs,
                Spec(
                    Symbol(string(name), "_E", string(i)),
                    lo,
                    hi,
                    lg
                )
            )
        end
    end

    return specs
end


# ------------------------------------------------------------
# Conversão dos parâmetros normalizados
# ------------------------------------------------------------

# function decode_joint(u, specs, events_data)

#     common = Dict{Symbol,Float64}(
#         :T12 => T12_INIT
#     )

#     for (k, s) in enumerate(specs)

#         if s.name == :T12
#             common[:T12] = u_to_p(s, u[k])
#         end

#     end

#     θs = Dict{Symbol,Float64}[]

#     for (i, ev) in enumerate(events_data)

#         θ = copy(ev.x0)

#         θ[:T12] = common[:T12]

#         for name in (:dP, :alpha, :t0, :b_IB, :b_CE)

#             key = Symbol(string(name), "_E", string(i))

#             k = findfirst(s -> s.name == key, specs)

#             θ[name] = u_to_p(specs[k], u[k])

#         end

#         push!(θs, θ)

#     end

#     return θs, common

# end


function decode_joint(u, specs, events_data; fixed_T12=nothing)

    initial_T12 = fixed_T12 === nothing ? T12_INIT : fixed_T12

    common = Dict{Symbol,Float64}(
        :T12 => initial_T12
    )

    for (k, s) in enumerate(specs)

        if s.name == :T12
            common[:T12] = u_to_p(s, u[k])
        end
    end

    θs = Dict{Symbol,Float64}[]

    for (i, ev) in enumerate(events_data)

        θ = copy(ev.x0)
        θ[:T12] = common[:T12]

        for name in (:dP, :alpha, :t0, :b_IB, :b_CE)

            key = Symbol(string(name), "_E", string(i))
            k = findfirst(s -> s.name == key, specs)

            θ[name] = u_to_p(specs[k], u[k])
        end

        push!(θs, θ)
    end

    return θs, common
end


# ============================================================
# 5. OTIMIZAÇÃO CONJUNTA
# ============================================================

function fit_joint(objective, specs, events_data)

    u0 = Float64[]

    for s in specs

        if s.name == :T12

            push!(u0, p_to_u(s, T12_INIT))

        else

            bits = split(String(s.name), "_E")

            pname = Symbol(bits[1])
            ei = parse(Int, bits[2])

            push!(
                u0,
                p_to_u(s, events_data[ei].x0[pname])
            )

        end

    end

    starts = [u0]

    for _ in 2:N_STARTS

        push!(
            starts,
            rand(length(specs)) .* 3.0 .- 1.5
        )

    end

    best_u = copy(u0)
    best_J = Inf

    all_J = Float64[]

    for (j, start) in enumerate(starts)

        println("  Multi-start $j/$N_STARTS ...")

        res = optimize(
            objective,
            start,
            NelderMead(
                initial_simplex=Optim.AffineSimplexer(
                    a=0.35,
                    b=0.0
                )
            ),
            Optim.Options(
                iterations=MAX_ITER,
                f_tol=1e-10,
                x_tol=1e-8
            )
        )

        J = Optim.minimum(res)

        push!(all_J, J)

        if isfinite(J) && J < best_J

            best_J = J
            best_u = Optim.minimizer(res)

        end

    end

    isfinite(best_J) ||
        error("Todas as otimizações falharam.")

    return (
        u=best_u,
        J=best_J,
        all_J=all_J
    )

end


# # ============================================================
# # 6. FUNÇÃO OBJETIVO GLOBAL
# # ============================================================

# # function make_joint_objective(specs, events_data)
# function make_joint_objective(specs, events_data; fixed_T12=nothing)

#     function objective(u)

#         # θs, _ = decode_joint(u, specs, events_data)
#         θs, _ = decode_joint(
#             u,
#             specs,
#             events_data;
#             fixed_T12=fixed_T12
#         )

#         event_costs = Float64[]

#         for (i, ev) in enumerate(events_data)

#             curves = model_curves(θs[i])

#             curves === nothing && return 1e6

#             f_ib, f_ce = curves

#             areas = Float64[]

#             # Área Ibérica

#             if !isempty(ev.idx_ib)

#                 y = Float64[
#                     ev.real_ib_grid[k]
#                     for k in ev.idx_ib
#                 ]

#                 w = WEIGHTS[ev.idx_ib]

#                 scale = max(std(y), 1e-4)

#                 cost_ib = sum(
#                     w .* ((f_ib[ev.idx_ib] .- y)./scale).^2
#                 ) / sum(w)

#                 push!(areas, cost_ib)

#             end

#             # Europa Central

#             if !isempty(ev.idx_ce)

#                 y = Float64[
#                     ev.real_ce_grid[k]
#                     for k in ev.idx_ce
#                 ]

#                 w = WEIGHTS[ev.idx_ce]

#                 scale = max(std(y), 1e-4)

#                 cost_ce = sum(
#                     w .* ((f_ce[ev.idx_ce] .- y)./scale).^2
#                 ) / sum(w)

#                 push!(areas, cost_ce)

#             end

#             isempty(areas) && return 1e6

#             # Mesmo peso para as duas áreas

#             push!(event_costs, mean(areas))

#         end

#         # Mesmo peso para os quatro eventos

#         return mean(event_costs)

#     end

#     return objective

# end



# ============================================================
# 6. FUNÇÃO OBJETIVO GLOBAL — SEM NORMALIZAÇÃO
# ============================================================

function make_joint_objective(specs, events_data; fixed_T12=nothing)

    function objective(u)

        # Converter parâmetros normalizados em parâmetros físicos
        θs, _ = decode_joint(
            u,
            specs,
            events_data;
            fixed_T12=fixed_T12
        )

        event_costs = Float64[]

        for (i, ev) in enumerate(events_data)

            # Simulação do modelo para o evento
            curves = model_curves(θs[i])

            curves === nothing && return 1e6

            f_ib, f_ce = curves

            areas = Float64[]

            # ------------------------------------------------
            # Área Ibérica (IB)
            # ------------------------------------------------

            if !isempty(ev.idx_ib)

                y = Float64[
                    ev.real_ib_grid[k]
                    for k in ev.idx_ib
                ]

                w = WEIGHTS[ev.idx_ib]

                # Erro quadrático médio ponderado (Hz²)
                cost_ib = sum(
                    w .* (f_ib[ev.idx_ib] .- y).^2
                ) / sum(w)

                push!(areas, cost_ib)

            end

            # ------------------------------------------------
            # Europa Central (CE)
            # ------------------------------------------------

            if !isempty(ev.idx_ce)

                y = Float64[
                    ev.real_ce_grid[k]
                    for k in ev.idx_ce
                ]

                w = WEIGHTS[ev.idx_ce]

                # Erro quadrático médio ponderado (Hz²)
                cost_ce = sum(
                    w .* (f_ce[ev.idx_ce] .- y).^2
                ) / sum(w)

                push!(areas, cost_ce)

            end

            isempty(areas) && return 1e6

            # Mesmo peso para as duas áreas
            push!(event_costs, mean(areas))

        end

        # Mesmo peso para os quatro eventos
        return mean(event_costs)

    end

    return objective

end




# ============================================================
# 7. MÉTRICAS E PREPARAÇÃO DOS EVENTOS
# ============================================================

rmse(model, real, idx) =
    isempty(idx) ? missing :
    sqrt(mean((model[idx] .- Float64[real[i] for i in idx]).^2))


nadir_value(y, idx) =
    isempty(idx) ? missing :
    minimum(Float64[y[i] for i in idx])


nadir_time(y, idx) =
    isempty(idx) ? missing :
    GRID[idx[argmin(Float64[y[i] for i in idx])]]


function baseline_guess(real_grid, idx, name)

    sel = [
        i for i in idx
        if GRID[i] < -2.0
    ]

    lo, hi, _ = ABS_BOUNDS[name]

    isempty(sel) &&
        return clamp(-0.01, lo+1e-3, hi-1e-3)

    return clamp(
        median(Float64[real_grid[i] for i in sel]),
        lo+1e-3,
        hi-1e-3
    )

end


# ------------------------------------------------------------
# Preparação individual de cada evento
# ------------------------------------------------------------

function prepare_event(event, df_IB, df_CE)

    println("A preparar evento: ", event)

    # H, D e R próprios do evento

    ib = parameters_for_date(df_IB, Date(event))
    ce = parameters_for_date(df_CE, Date(event))

    # Ficheiros de frequência

    porto_file, malaga_file, belfort_file =
        measurement_files(event)

    porto = read_frequency_file(porto_file, "Porto")
    malaga = read_frequency_file(malaga_file, "Malaga")
    belfort = read_frequency_file(belfort_file, "Belfort")

    # Escolha da medição ibérica

    ib_pick = iberian_measurement(porto, malaga, event)

    real_ib = ib_pick.data
    real_ce = event_window(belfort, event)

    # Interpolação

    real_ib_grid = interpolate_measurements(real_ib, GRID)
    real_ce_grid = interpolate_measurements(real_ce, GRID)

    idx_ib = findall(!ismissing, real_ib_grid)
    idx_ce = findall(!ismissing, real_ce_grid)

    length(idx_ib) >= MIN_SAMPLES ||
        error("Evento $event: amostras IB insuficientes ($(length(idx_ib))).")

    length(idx_ce) >= MIN_SAMPLES ||
        error("Evento $event: amostras CE insuficientes ($(length(idx_ce))).")

    # Parâmetros iniciais do evento

    x0 = Dict{Symbol,Float64}(

        :H_IB => max(ib.H, 1e-4),
        :D_IB => max(ib.D, 1e-4),
        :R_IB => max(ib.R, 1e-6),

        :H_CE => max(ce.H, 1e-4),
        :D_CE => max(ce.D, 1e-4),
        :R_CE => max(ce.R, 1e-6),

        :dP => DP_INIT,
        :alpha => ALPHA_INIT,
        :t0 => T0_INIT,

        :T12 => T12_INIT,
        :TG => TG_FIXED,

        :b_IB => baseline_guess(real_ib_grid, idx_ib, :b_IB),
        :b_CE => baseline_guess(real_ce_grid, idx_ce, :b_CE)

    )

    println(
        "  H/D/R IB = ",
        (ib.H, ib.D, ib.R),
        " | H/D/R CE = ",
        (ce.H, ce.D, ce.R)
    )

    println(
        "  Amostras IB/CE = ",
        (length(idx_ib), length(idx_ce)),
        " | IB usa: ",
        ib_pick.source
    )

    return (
        event=event,
        x0=x0,
        real_ib=real_ib,
        real_ce=real_ce,
        real_ib_grid=real_ib_grid,
        real_ce_grid=real_ce_grid,
        idx_ib=idx_ib,
        idx_ce=idx_ce,
        ib_source=ib_pick.source
    )

end


# # ============================================================
# # 8. EXECUÇÃO CONJUNTA
# # ============================================================

# # Leitura dos CSV de H, D e R

# isfile(FILE_IB) ||
#     error("CSV de parâmetros IB não encontrado: $FILE_IB")

# isfile(FILE_CE) ||
#     error("CSV de parâmetros CE não encontrado: $FILE_CE")

# df_IB = read_parameter_file(FILE_IB)
# df_CE = read_parameter_file(FILE_CE)

# println(
#     "Linhas de parâmetros carregadas — IB: ",
#     nrow(df_IB),
#     "; CE: ",
#     nrow(df_CE)
# )

# # Preparação dos quatro eventos

# events_data = [
#     prepare_event(e, df_IB, df_CE)
#     for e in EVENTOS
# ]

# # Construção da otimização conjunta

# specs = make_joint_specs(events_data)

# objective = make_joint_objective(specs, events_data)

# println("\nParâmetros otimizados conjuntamente:")
# println("  T12: comum aos quatro eventos")
# println("  Para cada evento: dP, alpha, t0, b_IB, b_CE")
# println("  H, D, R: fixos por evento, lidos dos CSV")
# println("  TG = ", TG_FIXED, " s; TT = ", TT, " s")

# # Execução

# best = fit_joint(objective, specs, events_data)

# θs, common = decode_joint(best.u, specs, events_data)

# println("\n================================================")
# println("RESULTADO DA OTIMIZAÇÃO CONJUNTA")
# println("J global = ", best.J)
# println("T12 comum = ", common[:T12])
# println("Valores de J por partida = ", best.all_J)
# println("================================================")


# ============================================================
# 8. TESTE DE SENSIBILIDADE DE T12
# ============================================================

# Leitura dos CSV de H, D e R

isfile(FILE_IB) ||
    error("CSV de parâmetros IB não encontrado: $FILE_IB")

isfile(FILE_CE) ||
    error("CSV de parâmetros CE não encontrado: $FILE_CE")

df_IB = read_parameter_file(FILE_IB)
df_CE = read_parameter_file(FILE_CE)

println(
    "Linhas de parâmetros carregadas — IB: ",
    nrow(df_IB),
    "; CE: ",
    nrow(df_CE)
)

# Preparação dos quatro eventos

events_data = [
    prepare_event(e, df_IB, df_CE)
    for e in EVENTOS
]

# ------------------------------------------------------------
# Grelha de valores de T12
# ------------------------------------------------------------

# T12_GRID = [
#     0.10, 0.12, 0.14, 0.16, 0.18, 0.20,
#     0.22, 0.25, 0.30, 0.35, 0.40, 0.50,
#     0.60, 0.75, 1.00, 1.50, 2.00, 3.00,
#     4.00, 5.00, 6.00
# ]

T12_GRID = collect(0.12:0.002:0.25)

# ------------------------------------------------------------
# Construção da otimização
# ------------------------------------------------------------

# T12 NÃO é uma variável de otimização.
# São otimizados apenas os 5 parâmetros de cada evento.

specs = make_joint_specs(
    events_data;
    include_T12=false
)

println("\nParâmetros otimizados em cada teste:")
println("  Para cada evento: dP, alpha, t0, b_IB, b_CE")
println("  T12: fixo em cada teste")
println("  H, D, R: fixos e específicos de cada evento")
println("  TG = ", TG_FIXED, " s; TT = ", TT, " s")

# ------------------------------------------------------------
# Execução do teste de sensibilidade
# ------------------------------------------------------------

profile_rows = NamedTuple[]
profile_results = []

for (j, T12_FIXED) in enumerate(T12_GRID)

    println("\n==============================================")
    println("TESTE $j / $(length(T12_GRID))")
    println("T12 fixo = $T12_FIXED")
    println("==============================================")

    # Função objetivo com T12 fixo
    objective_T12 = make_joint_objective(
        specs,
        events_data;
        fixed_T12=T12_FIXED
    )

    # Otimização dos restantes parâmetros
    result = fit_joint(
        objective_T12,
        specs,
        events_data
    )

    push!(profile_results, result)

    push!(
        profile_rows,
        (
            T12 = T12_FIXED,
            J_global = result.J,
            melhor_partida = minimum(result.all_J)
        )
    )

    println("T12 = ", T12_FIXED)
    println("J_global = ", result.J)
    println("Resultados das partidas = ", result.all_J)
end

# ------------------------------------------------------------
# Identificação do melhor T12
# ------------------------------------------------------------

profile_df = DataFrame(profile_rows)

best_idx = argmin(profile_df.J_global)

T12_OPT = profile_df.T12[best_idx]

best = profile_results[best_idx]

objective = make_joint_objective(
    specs,
    events_data;
    fixed_T12=T12_OPT
)

θs, common = decode_joint(
    best.u,
    specs,
    events_data;
    fixed_T12=T12_OPT
)

println("\n==============================================")
println("RESULTADO DO TESTE DE SENSIBILIDADE")
println("==============================================")
println("Melhor T12 = ", T12_OPT)
println("Melhor J_global = ", best.J)
println("==============================================")

# ------------------------------------------------------------
# Exportação dos resultados
# ------------------------------------------------------------

CSV.write(
    joinpath(OUTPUT_DIR, "Perfil_Sensibilidade_T12.csv"),
    profile_df
)

# Gráfico do perfil de sensibilidade

p_profile = plot(
    profile_df.T12,
    profile_df.J_global;
    marker=:circle,
    markersize=5,
    linewidth=2,
    xlabel="T12",
    ylabel="J global",
    title="Perfil de sensibilidade de T12",
    legend=false,
    grid=true,
    background_color=:white
)

vline!(
    p_profile,
    [T12_OPT];
    linestyle=:dash,
    linewidth=2,
    label=false
)

savefig(
    p_profile,
    joinpath(OUTPUT_DIR, "Perfil_Sensibilidade_T12.png")
)

println("\nPerfil de sensibilidade guardado em:")
println(OUTPUT_DIR)


# ============================================================
# 9. RESULTADOS INDIVIDUAIS E GRÁFICOS
# ============================================================

rows = NamedTuple[]

for (i, ev) in enumerate(events_data)

    θ = θs[i]

    curves = model_curves(θ)

    curves === nothing &&
        error("Falha ao simular o evento $(ev.event) após otimização.")

    f_ib, f_ce = curves

    stamp = Dates.format(
        ev.event,
        dateformat"yyyymmdd_HHMMSS"
    )

    event_title = Dates.format(
        ev.event,
        dateformat"dd/mm/yyyy HH:MM:SS"
    )

    # RMSE

    r_ib = rmse(f_ib, ev.real_ib_grid, ev.idx_ib)
    r_ce = rmse(f_ce, ev.real_ce_grid, ev.idx_ce)

    # --------------------------------------------------------
    # Gráfico
    # --------------------------------------------------------

    fig = plot(
        ;
        xlabel="Tempo relativo ao evento [s]",
        ylabel="Desvio de frequência Δf [Hz]",
        title="LSQ v3 — otimização conjunta — "*event_title,
        xlims=(-T_PLOT_PRE, T_PLOT_POST),
        grid=true,
        legend=:bottomright,
        size=(1000, 650)
    )

    plot!(
        fig,
        GRID,
        f_ib;
        label="IB — modelo",
        lw=2,
        color=:blue
    )

    ev.real_ib === nothing ||
        plot!(
            fig,
            ev.real_ib.time,
            ev.real_ib.delta_f;
            label="IB — real ($(ev.ib_source))",
            lw=2,
            ls=:dash,
            color=:cyan
        )

    plot!(
        fig,
        GRID,
        f_ce;
        label="CE — modelo",
        lw=2,
        color=:red
    )

    ev.real_ce === nothing ||
        plot!(
            fig,
            ev.real_ce.time,
            ev.real_ce.delta_f;
            label="CE — real (Belfort)",
            lw=2,
            ls=:dash,
            color=:orange
        )

    hline!(
        fig,
        [0.0];
        label="50 Hz",
        color=:gray,
        ls=:dot
    )

    vline!(
        fig,
        [θ[:t0]];
        label="t₀ estimado",
        color=:black,
        ls=:dash
    )

    savefig(
        fig,
        joinpath(
            OUTPUT_DIR,
            "LSQv3_IB_CE_"*stamp*".png"
        )
    )

    # --------------------------------------------------------
    # CSV com curvas
    # --------------------------------------------------------

    CSV.write(
        joinpath(
            OUTPUT_DIR,
            "LSQv3_IB_CE_"*stamp*".csv"
        ),
        DataFrame(
            tempo_relativo_s=GRID,
            real_IB_desvio_Hz=ev.real_ib_grid,
            modelo_IB_Hz=f_ib,
            real_CE_desvio_Hz=ev.real_ce_grid,
            modelo_CE_Hz=f_ce
        )
    )

    # --------------------------------------------------------
    # Resumo dos resultados
    # --------------------------------------------------------

    push!(
        rows,
        (
            timestamp=ev.event,

            H_IB=θ[:H_IB],
            D_IB=θ[:D_IB],
            R_IB=θ[:R_IB],

            H_CE=θ[:H_CE],
            D_CE=θ[:D_CE],
            R_CE=θ[:R_CE],

            dP=θ[:dP],
            alpha=θ[:alpha],
            t0_s=θ[:t0],

            b_IB=θ[:b_IB],
            b_CE=θ[:b_CE],

            T12_comum=θ[:T12],
            TG=θ[:TG],
            TT=TT,

            RMSE_IB=r_ib,
            RMSE_CE=r_ce,

            nadir_IB_real=nadir_value(
                ev.real_ib_grid,
                ev.idx_ib
            ),

            nadir_IB_model=nadir_value(
                f_ib,
                ev.idx_ib
            ),

            nadir_CE_real=nadir_value(
                ev.real_ce_grid,
                ev.idx_ce
            ),

            nadir_CE_model=nadir_value(
                f_ce,
                ev.idx_ce
            ),

            samples_IB=length(ev.idx_ib),
            samples_CE=length(ev.idx_ce),

            J_global=best.J
        )
    )

    println(
        "\nEvento ",
        ev.event,
        " | RMSE IB = ",
        r_ib,
        " Hz | RMSE CE = ",
        r_ce,
        " Hz"
    )

    println(
        "  dP = ",
        θ[:dP],
        " | alpha = ",
        θ[:alpha],
        " | t0 = ",
        θ[:t0],
        " | offsets = ",
        (θ[:b_IB], θ[:b_CE])
    )

end


# ============================================================
# 10. EXPORTAÇÃO DOS RESULTADOS GLOBAIS
# ============================================================

summary_df = DataFrame(rows)

CSV.write(
    joinpath(
        OUTPUT_DIR,
        "Resumo_LSQ_v3_IB_CE.csv"
    ),
    summary_df
)

CSV.write(
    joinpath(
        OUTPUT_DIR,
        "Parametros_Globais_LSQ_v3.csv"
    ),
    DataFrame(
        parametro=["T12", "J_global", "TG", "TT"],
        valor=[
            common[:T12],
            best.J,
            TG_FIXED,
            TT
        ]
    )
)

println(
    "\nConcluído. Resultados guardados em: ",
    OUTPUT_DIR
)