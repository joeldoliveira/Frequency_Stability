```
3. Two_Areas_IB_CE.jl

- Simulate the two-area power system: Iberian Peninsula and Central Europe
- Load H, R and D parameters for both areas
- Simulate frequency response to a disturbance
- Compare simulated and real frequency measurements
- Plot IB and CE results from -5 to +35 seconds
```

using CSV
using DataFrames
using Dates
using DifferentialEquations
using Plots

BASE_DIR = raw"C:\Users\olive\Documents\FEUP\BII\Two_Areas\Final_Output"

DATA_DIR = joinpath(BASE_DIR, "Frequencies_original")
DATA_DIR2 = joinpath(BASE_DIR, "Lowest_Frequencies")
EVENTS_DIR = joinpath(BASE_DIR, "Frequency_Events")

PARAM_DIR = BASE_DIR
FILE_IB = joinpath(PARAM_DIR, "Sum_H_R_D_IB.csv")
FILE_CE = joinpath(PARAM_DIR, "Sum_H_R_D_CE.csv")

OUTPUT_DIR = joinpath(BASE_DIR, "Graficos_IB_CE")
mkpath(OUTPUT_DIR)

FILE_EVENTOS = joinpath(
    DATA_DIR2,
    "Porto_lowest_frequencies.csv"
)

isfile(FILE_EVENTOS) ||
    error("Ficheiro de eventos não encontrado: $FILE_EVENTOS")

df_eventos = CSV.read(FILE_EVENTOS, DataFrame)

:timestamp in propertynames(df_eventos) ||
    error("A coluna timestamp não existe em $FILE_EVENTOS")

function parse_datetime(x)
    ismissing(x) && return missing
    x isa DateTime && return x

    s = strip(string(x))

    # Remove timezone suffix if present.
    # Assumes the timestamps are already expressed in the same
    # reference time as the event timestamps.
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

EVENTOS = DateTime[]

for t in df_eventos.timestamp
    dt = parse_datetime(t)

    if !ismissing(dt)
        push!(EVENTOS, dt)
    else
        @warn "Timestamp inválido ignorado no ficheiro de eventos" timestamp=t
    end
end

isempty(EVENTOS) &&
    error("Não foram encontrados timestamps válidos em $FILE_EVENTOS")

# Remove duplicate timestamps and process chronologically.
EVENTOS = sort!(unique(EVENTOS))

println("Número de eventos encontrados: ", length(EVENTOS))

T_PRE = 10.0 ### 10
T_POST = 35.0

T_DATA_PRE = 60.0
T_DATA_POST = 60.0

T_PLOT_PRE = 5.0 ### 5
T_PLOT_POST = 20.0

T_STEP = T_PRE
FNOM = 50.0

TG = 0.5
TT = 0.5
T12 = 0.1

DPL_IB = 0.10
DPL_CE = 0.0

# Read H, R, D
function read_parameter_file(path)
    isfile(path) ||
        error("Ficheiro de parâmetros não encontrado: $path")

    df = CSV.read(path, DataFrame)
    rename!(df, Symbol.(strip.(String.(names(df)))))

    :timestamp in propertynames(df) ||
        error("Falta a coluna timestamp em $path")

    function findcol(candidates)
        for c in candidates
            c in propertynames(df) && return c
        end
        return nothing
    end

    hc = findcol([:Sum_H, :H, :sum_H, :Somatorio_H])
    rc = findcol([:Sum_R, :R, :sum_R, :Somatorio_R])
    dc = findcol([:Sum_D, :D, :sum_D, :Somatorio_D])

    (hc !== nothing && rc !== nothing && dc !== nothing) ||
        error("Não encontrei H, R e D em $path. Colunas: $(names(df))")

    df.timestamp = [parse_datetime(x) for x in df.timestamp]

    df.H = [
        tryparse(Float64, strip(string(x))) === nothing ?
        NaN : parse(Float64, strip(string(x)))
        for x in df[!, hc]
    ]

    df.R = [
        tryparse(Float64, strip(string(x))) === nothing ?
        NaN : parse(Float64, strip(string(x)))
        for x in df[!, rc]
    ]

    df.D = [
        tryparse(Float64, strip(string(x))) === nothing ?
        NaN : parse(Float64, strip(string(x)))
        for x in df[!, dc]
    ]

    filter!(
        r -> !ismissing(r.timestamp) &&
             isfinite(r.H) &&
             isfinite(r.R) &&
             isfinite(r.D),
        df
    )

    sort!(df, :timestamp)

    return df
end

function parameters_for_date(df, event_date)
    rows = filter(
        r -> Date(r.timestamp) == event_date,
        df
    )

    nrow(rows) > 0 ||
        error("Não existem parâmetros para $event_date")

    r = rows[end, :]

    return (H=r.H, R=r.R, D=r.D)
end

function two_area_model!(du, u, p, t)
    w1, pm1, pv1, d1, w2, pm2, pv2, d2 = u

    H1, R1, D1, H2, R2, D2 = p

    dPL1 = t >= T_STEP ? DPL_IB : 0.0
    dPL2 = t >= T_STEP ? DPL_CE : 0.0

    ptie = T12 * sin(d1 - d2)

    du[3] = (-w1 / R1 - pv1) / TG
    du[7] = (-w2 / R2 - pv2) / TG

    du[2] = (pv1 - pm1) / TT
    du[6] = (pv2 - pm2) / TT

    du[1] = (pm1 - D1*w1 - dPL1 - ptie) / (2H1)
    du[5] = (pm2 - D2*w2 - dPL2 + ptie) / (2H2)

    du[4] = 2π * FNOM * w1
    du[8] = 2π * FNOM * w2

    return nothing
end

function simulate_system(H1, R1, D1, H2, R2, D2)
    prob = ODEProblem(
        two_area_model!,
        zeros(8),
        (0.0, T_PRE + T_POST),
        (H1, R1, D1, H2, R2, D2)
    )

    return solve(
        prob,
        Tsit5();
        saveat=0.1,
        reltol=1e-8,
        abstol=1e-10
    )
end


function measurement_files(event)

    event_stamp = Dates.format(
        event,
        dateformat"yyyymmdd_HHMMSS"
    )

    isdir(EVENTS_DIR) ||
        error("Pasta de eventos não encontrada: $EVENTS_DIR")

    folders = filter(readdir(EVENTS_DIR)) do folder
        fullpath = joinpath(EVENTS_DIR, folder)

        isdir(fullpath) &&
        endswith(folder, event_stamp)
    end

    if isempty(folders)
        @warn "Não foi encontrada pasta para este evento" event event_stamp

        # Show available event folders to help diagnose naming differences.
        available = filter(readdir(EVENTS_DIR)) do folder
            isdir(joinpath(EVENTS_DIR, folder))
        end

        println("Pastas de eventos disponíveis:")
        foreach(println, available)

        return (nothing, nothing, nothing)
    end

    if length(folders) > 1
        @warn "Mais do que uma pasta corresponde ao evento; será usada a primeira" folders
    end

    event_folder = joinpath(EVENTS_DIR, first(sort(folders)))

    # Windows may hide the .csv extension, but the actual filenames
    # are expected to be Porto.csv, Malaga.csv and Belfort_Cedex.csv.
    function find_city_file(candidates)
        available_files = readdir(event_folder; join=true)

        for candidate in candidates
            target = lowercase(candidate)

            match = findfirst(available_files) do filepath
                name = lowercase(basename(filepath))

                isfile(filepath) &&
                (name == target || name == target * ".csv")
            end

            match !== nothing && return available_files[match]
        end

        @warn "Não foi encontrado o ficheiro esperado" event_folder candidates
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

    println("Pasta de medições para o evento $event:")
    println("Pasta:  ", event_folder)
    println("Porto:  ", porto)
    println("Málaga: ", malaga)
    println("Belfort:", belfort)

    return (porto, malaga, belfort)
end

function read_frequency_file(path, requested_column)
    if path === nothing || !isfile(path)
        @warn "Ficheiro de medição não encontrado" path
        return nothing
    end

    df = CSV.read(path, DataFrame)
    rename!(df, Symbol.(strip.(String.(names(df)))))

    # Match column names without depending on capitalization.
    timestamp_col = findfirst(
        c -> lowercase(string(c)) == "timestamp",
        names(df)
    )

    if timestamp_col === nothing
        @warn "Coluna timestamp não encontrada" path names(df)
        return nothing
    end

    timestamp_col = names(df)[timestamp_col]

    req = lowercase(requested_column)

    col = findfirst(
        c -> lowercase(string(c)) == req,
        names(df)
    )

    if col === nothing && requested_column == "Belfort"
        col = findfirst(
            c -> lowercase(string(c)) in
                ["belfort-cedex", "belfort_cedex"],
            names(df)
        )
    end

    if col === nothing && requested_column == "Belfort-Cedex"
        col = findfirst(
            c -> lowercase(string(c)) == "belfort",
            names(df)
        )
    end

    if col === nothing
        # If the file contains only timestamp and one measurement column,
        # use the only non-timestamp column.
        other_cols = filter(c -> c != timestamp_col, names(df))

        if length(other_cols) == 1
            frequency_col = only(other_cols)
        else
            @warn "Coluna de frequência não encontrada" path requested_column names(df)
            return nothing
        end
    else
        frequency_col = names(df)[col]
    end

    ts = DateTime[]
    vals = Float64[]

    for row in eachrow(df)
        t = parse_datetime(row[timestamp_col])
        v = tryparse(Float64, strip(string(row[frequency_col])))

        if ismissing(t) ||
           v === nothing ||
           !isfinite(v) ||
           !(40.0 <= v <= 60.0)
            continue
        end

        push!(ts, t)
        push!(vals, v)
    end

    out = DataFrame(timestamp=ts, frequency=vals)
    sort!(out, :timestamp)

    return nrow(out) == 0 ? nothing : out
end

function event_window(df, event; pre=T_DATA_PRE, post=T_DATA_POST)
    (df === nothing || nrow(df) == 0) && return nothing

    start_t = event - Millisecond(round(Int, pre*1000))
    end_t = event + Millisecond(round(Int, post*1000))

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

function iberian_measurement(porto, malaga, event)
    p = event_window(porto, event)
    m = event_window(malaga, event)

    np = p === nothing ? 0 : nrow(p)
    nm = m === nothing ? 0 : nrow(m)

    if np == 0 && nm == 0
        @warn "Sem medições na janela alargada em Porto e Málaga" event
        return (
            data=nothing,
            source="sem dados",
            porto=p,
            malaga=m
        )
    elseif np >= nm
        @info "Fonte real IB selecionada" source="Porto" n=np
        return (
            data=p,
            source="Porto",
            porto=p,
            malaga=m
        )
    else
        @info "Fonte real IB selecionada" source="Málaga" n=nm
        return (
            data=m,
            source="Málaga",
            porto=p,
            malaga=m
        )
    end
end

function interpolate_measurements(df, grid)
    out = Union{Missing,Float64}[missing for _ in grid]

    (df === nothing || nrow(df) == 0) && return out

    x = Float64.(df.time)
    y = Float64.(df.delta_f)

    order = sortperm(x)
    x, y = x[order], y[order]

    for (i, t) in enumerate(grid)
        if t < x[1] || t > x[end]
            continue
        end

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

df_IB = read_parameter_file(FILE_IB)
df_CE = read_parameter_file(FILE_CE)

println("Parâmetros IB carregados: ", nrow(df_IB))
println("Parâmetros CE carregados: ", nrow(df_CE))

for event in EVENTOS

    println("\n==============================================")
    println("EVENTO: ", event)
    println("==============================================")

    # 1. Select H, R and D for the event date.
    try
        ib = parameters_for_date(df_IB, Date(event))
        ce = parameters_for_date(df_CE, Date(event))

        println("IB: H=$(ib.H), R=$(ib.R), D=$(ib.D)")
        println("CE: H=$(ce.H), R=$(ce.R), D=$(ce.D)")

        # 2. Simulate the two-area system.
        sol = simulate_system(
            ib.H, ib.R, ib.D,
            ce.H, ce.R, ce.D
        )

        t_model = sol.t .- T_STEP

        # These variables are frequency deviations in Hz,
        # assuming w1 and w2 are per-unit frequency deviations.
        f_ib_model = FNOM .* [u[1] for u in sol.u]
        f_ce_model = FNOM .* [u[5] for u in sol.u]

        # 3. Find the real measurement files for this event.
        porto_file, malaga_file, belfort_file =
            measurement_files(event)

        # 4. Read the real measurements.
        porto = read_frequency_file(porto_file, "Porto")
        malaga = read_frequency_file(malaga_file, "Malaga")

        belfort = read_frequency_file(
            belfort_file,
            "Belfort"
        )

        # 5. Select Porto or Malaga for the Iberian area.
        ib_pick = iberian_measurement(
            porto,
            malaga,
            event
        )

        real_ib = ib_pick.data

        # 6. Use Belfort for Central Europe.
        real_ce = event_window(belfort, event)

        # 7. Plot the model and real measurements.
        event_title = Dates.format(
            event,
            dateformat"dd/mm/yyyy HH:MM:SS"
        )

        p = plot(
            t_model,
            f_ib_model;
            label="IB — Perturbação (modelo)",
            linewidth=2,
            color=:blue,
            xlabel="Time [s]",
            ylabel="Frequency deviation Δf [Hz]",
            title="IB vs CE — " * event_title,
            xlims=(-T_PLOT_PRE, T_PLOT_POST),
            legend=:best,
            grid=true
        )

        if real_ib !== nothing
            plot!(
                p,
                real_ib.time,
                real_ib.delta_f;
                label="IB — Real ($(ib_pick.source))",
                linewidth=2,
                linestyle=:dash,
                color=:cyan
            )
        else
            @warn "Sem medições reais de IB para este evento" event
        end

        plot!(
            p,
            t_model,
            f_ce_model;
            label="CE — Perturbação (modelo)",
            linewidth=2,
            color=:red
        )

        if real_ce !== nothing
            plot!(
                p,
                real_ce.time,
                real_ce.delta_f;
                label="CE — Real (Belfort)",
                linewidth=2,
                linestyle=:dash,
                color=:orange
            )
        else
            @warn "Sem medições reais de CE para este evento" event
        end

        hline!(
            p,
            [0.0];
            label="Desvio zero (50 Hz)",
            color=:gray,
            linestyle=:dot,
            linewidth=1
        )

        # 8. Save the CSV at 100 ms intervals, from -5 to +35 s.
        grid = collect(-T_PLOT_PRE:0.1:T_PLOT_POST)

        model_ib_grid = [
            FNOM * sol(t + T_STEP)[1]
            for t in grid
        ]

        model_ce_grid = [
            FNOM * sol(t + T_STEP)[5]
            for t in grid
        ]

        real_ib_grid = interpolate_measurements(real_ib, grid)
        real_ce_grid = interpolate_measurements(real_ce, grid)

        csv_df = DataFrame(
            timestamp = [
                event + Millisecond(round(Int, t * 1000))
                for t in grid
            ],
            tempo_relativo_s = grid,
            modelo_IB_desvio_Hz = model_ib_grid,
            real_IB_desvio_Hz = real_ib_grid,
            modelo_CE_desvio_Hz = model_ce_grid,
            real_CE_desvio_Hz = real_ce_grid
        )

        event_stamp = Dates.format(
            event,
            dateformat"yyyymmdd_HHMMSS"
        )

        csv_name = "IB_CE_valores_100ms_" * event_stamp * ".csv"
        csv_path = joinpath(OUTPUT_DIR, csv_name)

        CSV.write(csv_path, csv_df)
        println("CSV guardado: ", csv_path)

        # 9. Save the plot for this event.
        output_name = "IB_CE_4_curvas_" * event_stamp * ".png"
        output_path = joinpath(OUTPUT_DIR, output_name)

        savefig(p, output_path)
        println("Gráfico guardado: ", output_path)

    catch err
        @error "Erro ao processar o evento; será passado ao seguinte" event exception=(err, catch_backtrace())
        continue
    end
end

println("\nProcessamento de todos os eventos concluído.")
