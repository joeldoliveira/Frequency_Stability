"""
Train_test.py

The `EVENTS` list contains eight events, divided into five training events and three testing events.
The script processes these events and generates six CSV output files:

**Training outputs**
- `train/info_train_op.csv`
- `train/real_model_data_train_IB.csv`
- `train/real_model_data_train_CE.csv`

**Testing outputs**
- `test/info_test_op.csv`
- `test/real_model_data_test_IB.csv`
- `test/real_model_data_test_CE.csv`

These files contain the operational parameters and frequency data for the Iberian Peninsula (IB) and Central Europe (CE),
 organized into separate training and testing datasets.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import sys
import re

BASE_DIR = Path(r"C:\Users\olive\Documents\FEUP\BII\Two_Areas")
FREQ_DIR = BASE_DIR / "Final_Output" / "Graficos_IB_CE"
PARAM_IB_FILE = BASE_DIR / "Final_Output" / "Sum_H_R_D_IB.csv"
PARAM_CE_FILE = BASE_DIR / "Final_Output" / "Sum_H_R_D_CE.csv"

OUTPUT_DIR = Path(
    r"C:\Users\olive\Documents\FEUP\BII\bayesian_inference_basis"
) / "Train_Test"
TRAIN_DIR = OUTPUT_DIR / "train"
TEST_DIR = OUTPUT_DIR / "test"

DT = 0.1

# Events
N_TRAIN_EVENTS = 1
N_TEST_EVENTS = 1

VARIABLE_COLS = ["variables", "variable", "Variable", "parameter", "Parameter"]
EVENT_COLS = ["event_id", "event", "Event", "freq", "frequency"]

PARAM_NAMES_IB = {
    "H_gen_IB": ["H_gen_IB", "H_gen", "H", "H_IB"],
    "R_gen_IB": ["R_gen_IB", "R_gen", "R", "R_IB"],
    "A_gen_IB": ["A_gen_IB", "A_gen", "A", "A_IB"],
}
PARAM_NAMES_CE = {
    "H_gen_CE": ["H_gen_CE", "H_gen", "H", "H_CE"],
    "R_gen_CE": ["R_gen_CE", "R_gen", "R", "R_CE"],
    "A_gen_CE": ["A_gen_CE", "A_gen", "A", "A_CE"],
}

EVENTS = [
    # Train
    {
        "event_id": "evento_01",
        "ib_file": "IB_CE_valores_100ms_20260519_081650.csv",
        "ib_column": "real_IB_desvio_Hz",
        "ce_file": "IB_CE_valores_100ms_20260519_081650.csv",
        "ce_column": "real_CE_desvio_Hz",
        "param_ib_key": "freq_1",
        "param_ce_key": "freq_1",
    },
    # {
    #     "event_id": "evento_02",
    #     "ib_file": "IB_CE_valores_100ms_20251105_132124.csv",
    #     "ib_column": "real_IB_desvio_Hz",
    #     "ce_file": "IB_CE_valores_100ms_20251105_132124.csv",
    #     "ce_column": "real_CE_desvio_Hz",
    #     "param_ib_key": "freq_1",
    #     "param_ce_key": "freq_1",
    # },
    # {
    #     "event_id": "evento_03",
    #     "ib_file": "IB_CE_valores_100ms_20260819_143640.csv",
    #     "ib_column": "real_IB_desvio_Hz",
    #     "ce_file": "IB_CE_valores_100ms_20260819_143640.csv",
    #     "ce_column": "real_CE_desvio_Hz",
    #     "param_ib_key": "freq_1",
    #     "param_ce_key": "freq_1",
    # },
    # {
    #     "event_id": "evento_04",
    #     "ib_file": "IB_CE_valores_100ms_20260516_080100.csv",
    #     "ib_column": "real_IB_desvio_Hz",
    #     "ce_file": "IB_CE_valores_100ms_20260516_080100.csv",
    #     "ce_column": "real_CE_desvio_Hz",
    #     "param_ib_key": "freq_1",
    #     "param_ce_key": "freq_1",
    # },
    # {
    #     "event_id": "evento_05",
    #     "ib_file": "IB_CE_valores_100ms_20260522_163931.csv",
    #     "ib_column": "real_IB_desvio_Hz",
    #     "ce_file": "IB_CE_valores_100ms_20260522_163931.csv",
    #     "ce_column": "real_CE_desvio_Hz",
    #     "param_ib_key": "freq_1",
    #     "param_ce_key": "freq_1",
    # },

    # Test
    {
        "event_id": "evento_02",
        "ib_file": "IB_CE_valores_100ms_20260701_145000.csv",
        "ib_column": "real_IB_desvio_Hz",
        "ce_file": "IB_CE_valores_100ms_20260701_145000.csv",
        "ce_column": "real_CE_desvio_Hz",
        "param_ib_key": "freq_2",
        "param_ce_key": "freq_2",
    },
    # {
    #     "event_id": "evento_07",
    #     "ib_file": "IB_CE_valores_100ms_20260810_083110.csv",
    #     "ib_column": "real_IB_desvio_Hz",
    #     "ce_file": "IB_CE_valores_100ms_20260810_083110.csv",
    #     "ce_column": "real_CE_desvio_Hz",
    #     "param_ib_key": "freq_1",
    #     "param_ce_key": "freq_1",
    # },
    # {
    #     "event_id": "evento_08",
    #     "ib_file": "IB_CE_valores_100ms_20260825_134045.csv",
    #     "ib_column": "real_IB_desvio_Hz",
    #     "ce_file": "IB_CE_valores_100ms_20260825_134045.csv",
    #     "ce_column": "real_CE_desvio_Hz",
    #     "param_ib_key": "freq_1",
    #     "param_ce_key": "freq_1",
    # },
]


def stop(message):
    raise ValueError(message)


def find_col(columns, candidates):
    lookup = {str(c).strip().lower(): c for c in columns}
    for c in candidates:
        if c.lower() in lookup:
            return lookup[c.lower()]
    return None


def read_csv(path, base_dir=None):
    path = Path(path)
    if not path.is_absolute():
        path = (base_dir or FREQ_DIR) / path
    if not path.exists():
        stop(f"Ficheiro não encontrado: {path}")
    return pd.read_csv(path), path


def load_params(path):
    df = pd.read_csv(path)

    required_cols = {"timestamp", "Sum_H", "Sum_R", "Sum_D"}
    missing = required_cols - set(df.columns)
    if missing:
        stop(
            f"{path.name}: faltam colunas {sorted(missing)}. "
            f"Colunas disponíveis: {list(df.columns)}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        stop(f"{path.name}: existem timestamps inválidos.")
    if df["timestamp"].duplicated().any():
        stop(f"{path.name}: existem timestamps repetidos.")

    df = df.set_index("timestamp")
    return {"orientation": "timestamp_rows", "data": df}


def get_param(table, aliases, event_key, area, output_name):
    df = table["data"]

    if table["orientation"] == "timestamp_rows":
        event = next(
            (
                e for e in EVENTS
                if str(e["param_ib_key" if area == "IB" else "param_ce_key"])
                == str(event_key)
            ),
            None,
        )
        if event is None:
            stop(f"{area}: não encontrei evento com chave de parâmetros {event_key}.")

        filename = event["ib_file" if area == "IB" else "ce_file"]
        match = re.search(r"(\d{8})_(\d{6})", filename)
        if not match:
            stop(f"{area}: não consegui extrair o timestamp de {filename}")

        file_timestamp = pd.to_datetime(
            match.group(1) + match.group(2),
            format="%Y%m%d%H%M%S",
        )

        differences = abs(df.index - file_timestamp)
        idx = differences.argmin()
        if differences[idx] > pd.Timedelta(hours=1):
            stop(
                f"{area}: não encontrei parâmetros próximos de "
                f"{file_timestamp} para {output_name}."
            )

        column_map = {
            "H_gen_IB": "Sum_H",
            "H_gen_CE": "Sum_H",
            "R_gen_IB": "Sum_R",
            "R_gen_CE": "Sum_R",
            "A_gen_IB": "Sum_D",
            "A_gen_CE": "Sum_D",
        }
        column = column_map.get(output_name)
        if column is None:
            stop(f"Não existe mapeamento para {output_name}.")
        return df.iloc[idx][column]

    stop(f"{area}: formato de parâmetros não suportado.")


def read_curve(event, area):
    file_key, col_key = f"{area.lower()}_file", f"{area.lower()}_column"
    df, path = read_csv(event[file_key])
    time_col = find_col(
        df.columns,
        ["tempo_relativo_s", "time_s", "time", "t", "timestamp"],
    )
    if time_col is None:
        stop(f"{path.name}: não encontrei coluna temporal. Colunas: {list(df.columns)}")

    curve_col = event[col_key]
    if curve_col not in df.columns:
        stop(f"{path.name}: não existe '{curve_col}'. Colunas: {list(df.columns)}")

    curve = pd.DataFrame({
        "time": pd.to_numeric(df[time_col], errors="coerce"),
        "value": pd.to_numeric(df[curve_col], errors="coerce"),
    }).dropna().sort_values("time")

    if curve.empty or curve["time"].duplicated().any():
        stop(f"{path.name}: dados vazios ou instantes repetidos.")

    tmin, tmax = curve["time"].min(), curve["time"].max()
    n = int(round((tmax - tmin) / DT)) + 1
    target = np.round(tmin + np.arange(n) * DT, 10)
    target = target[
        (target >= curve["time"].min() - 1e-8)
        & (target <= curve["time"].max() + 1e-8)
    ]
    values = np.interp(
        target,
        curve["time"].to_numpy(float),
        curve["value"].to_numpy(float),
    )
    return pd.DataFrame({"time": target, "value": values})


def combine_curves(event_ids, curves, output_path):
    result = None
    for event_id in event_ids:
        one = curves[event_id].rename(columns={"value": event_id})
        result = one if result is None else result.merge(one, on="time", how="inner")

    if result is None or result.empty:
        stop(f"Não foi possível criar {output_path.name}; verifica os tempos.")

    result = result.rename(columns={
        event_id: f"freq_{i}" for i, event_id in enumerate(event_ids, start=1)
    })
    result.to_csv(output_path, index=False, float_format="%.12g")


def make_info(event_subset, events_by_id, op_ib, op_ce, output_path):
    rows = []
    for area, table, param_names, key_name in [
        ("IB", op_ib, PARAM_NAMES_IB, "param_ib_key"),
        ("CE", op_ce, PARAM_NAMES_CE, "param_ce_key"),
    ]:
        for output_name, aliases in param_names.items():
            row = {"variables": output_name}
            for i, event_id in enumerate(event_subset, start=1):
                event = events_by_id[event_id]
                row[f"freq_{i}"] = get_param(
                    table, aliases, str(event[key_name]), area, output_name
                )
            rows.append(row)

    cols = ["variables"] + [
        f"freq_{i}" for i in range(1, len(event_subset) + 1)
    ]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(output_path, index=False)


def main():
    # Validação dos tamanhos escolhidos
    if N_TRAIN_EVENTS < 1:
        stop("N_TRAIN_EVENTS tem de ser pelo menos 1.")
    if N_TEST_EVENTS < 1:
        stop("N_TEST_EVENTS tem de ser pelo menos 1.")
    if N_TRAIN_EVENTS + N_TEST_EVENTS != len(EVENTS):
        stop(
            f"Definiste {N_TRAIN_EVENTS} eventos de treino e {N_TEST_EVENTS} "
            f"de teste ({N_TRAIN_EVENTS + N_TEST_EVENTS} no total), mas EVENTS "
            f"contém {len(EVENTS)} eventos. Ajusta os números ou a lista EVENTS."
        )

    event_ids = [str(e["event_id"]) for e in EVENTS]
    if len(set(event_ids)) != len(event_ids):
        stop("Os event_id têm de ser únicos.")

    required = [
        "event_id", "ib_file", "ib_column", "ce_file", "ce_column",
        "param_ib_key", "param_ce_key",
    ]
    for i, event in enumerate(EVENTS, start=1):
        missing = [key for key in required if key not in event]
        if missing:
            stop(f"Evento {i}: faltam campos {missing}.")

    op_ib = load_params(PARAM_IB_FILE)
    op_ce = load_params(PARAM_CE_FILE)

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    curves_ib, curves_ce = {}, {}
    for event in EVENTS:
        event_id = str(event["event_id"])
        ib = read_curve(event, "IB")
        ce = read_curve(event, "CE")

        pair = ib.merge(ce, on="time", suffixes=("_ib", "_ce"), how="inner")
        if pair.empty:
            stop(f"{event_id}: curvas IB e CE sem tempos comuns.")

        curves_ib[event_id] = pair[["time", "value_ib"]].rename(
            columns={"value_ib": "value"}
        )
        curves_ce[event_id] = pair[["time", "value_ce"]].rename(
            columns={"value_ce": "value"}
        )

    # A divisão é determinada pelos números configurados acima e pela ordem
    # dos eventos na lista EVENTS.
    train_ids = event_ids[:N_TRAIN_EVENTS]
    test_ids = event_ids[N_TRAIN_EVENTS:N_TRAIN_EVENTS + N_TEST_EVENTS]

    combine_curves(
        train_ids, curves_ib, TRAIN_DIR / "real_model_data_train_IB.csv"
    )
    combine_curves(
        train_ids, curves_ce, TRAIN_DIR / "real_model_data_train_CE.csv"
    )
    combine_curves(
        test_ids, curves_ib, TEST_DIR / "real_model_data_test_IB.csv"
    )
    combine_curves(
        test_ids, curves_ce, TEST_DIR / "real_model_data_test_CE.csv"
    )

    event_map = {str(e["event_id"]): e for e in EVENTS}
    make_info(
        train_ids, event_map, op_ib, op_ce, TRAIN_DIR / "info_train_op.csv"
    )
    make_info(
        test_ids, event_map, op_ib, op_ce, TEST_DIR / "info_test_op.csv"
    )

    print(f"Criados os seis ficheiros em: {OUTPUT_DIR}")
    print(f"Train ({len(train_ids)}):", train_ids)
    print(f"Test ({len(test_ids)}):", test_ids)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERRO:", exc)
        sys.exit(1)