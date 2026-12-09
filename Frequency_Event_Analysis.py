'''
2. Frequency_Event_Analysis.py — Frequency Event Detection and Characterization

- Analyze the N lowest frequency events from Portugal and Spain
- Extract generation by technology for each zone
- Separate generation data into Central Europe and Iberian Peninsula
- Calculate H, R and D parameters for each technology
- Calculate total H, R and D for each zone
- For each event takes the real freq
'''
import os
import pandas as pd
import numpy as np
from pathlib import Path
import requests
import xml.etree.ElementTree as ET
import time
from datetime import timedelta

# Number of joint events to analyse
N = 40

# Frequency threshold
FREQUENCY_THRESHOLD = 49.95

# Maximum difference between timestamps, in seconds
TOLERANCE_SECONDS = 10

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Time
CSV_FILES = {
    "Porto": os.path.join(
        BASE_DIR, "frequencies_original", "Porto_2026_events.csv"
    ),
    "Malaga": os.path.join(
        BASE_DIR, "frequencies_original", "Malaga_2026_events.csv"
    ),
    "Belfort": os.path.join(
        BASE_DIR, "frequencies_original", "Belfort_2026_events.csv"
    ),
}

OUTPUT_FOLDER = os.path.join(BASE_DIR, "Lowest_Frequencies")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


data = {}

for zone, file_path in CSV_FILES.items():

    print(f"A ler {zone}...")

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Ficheiro não encontrado: {file_path}"
        )

    df = pd.read_csv(file_path)

    if "timestamp" not in df.columns or zone not in df.columns:
        raise ValueError(
            f"O ficheiro {file_path} deve conter as colunas "
            f"'timestamp' e '{zone}'."
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )

    df[zone] = pd.to_numeric(df[zone], errors="coerce")

    df = (
        df.dropna(subset=["timestamp", zone])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    data[zone] = df


# Exclude 28/04/2025

malaga = data["Malaga"].copy()

excluded_date = pd.Timestamp("2025-04-28").date()

malaga = malaga[
    malaga["timestamp"].dt.date != excluded_date
].copy()

if data["Porto"].empty or malaga.empty:
    raise ValueError(
        "Porto ou Málaga não contêm dados válidos."
    )

print("\nDia excluído de Málaga: 28/04/2025")
print(f"Registos válidos em Porto: {len(data['Porto'])}")
print(f"Registos válidos em Málaga: {len(malaga)}")


porto = data["Porto"].rename(
    columns={"timestamp": "timestamp_porto"}
).sort_values("timestamp_porto")

malaga = malaga.rename(
    columns={"timestamp": "timestamp_malaga"}
).sort_values("timestamp_malaga")


joint_data = pd.merge_asof(
    porto,
    malaga,
    left_on="timestamp_porto",
    right_on="timestamp_malaga",
    direction="nearest",
    tolerance=pd.Timedelta(seconds=TOLERANCE_SECONDS)
)

# Remove instants without a corresponding Malaga measurement
joint_data = joint_data.dropna(
    subset=["Malaga"]
).copy()

if joint_data.empty:
    raise ValueError(
        "Não foram encontradas medições correspondentes "
        "entre Porto e Málaga dentro da tolerância definida."
    )

# Calculate the difference between the two timestamps
joint_data["time_difference_seconds"] = (
    joint_data["timestamp_porto"] -
    joint_data["timestamp_malaga"]
).abs().dt.total_seconds()

# Calculate the joint average frequency
joint_data["average_frequency_Hz"] = (
    joint_data["Porto"] + joint_data["Malaga"]
) / 2

print(
    "\nNúmero de instantes correspondentes entre Porto e Málaga:",
    len(joint_data)
)


worst_events = (
    joint_data
    .nsmallest(N, "average_frequency_Hz")
    .sort_values("timestamp_porto")
    .reset_index(drop=True)
)

print(f"\nOs {len(worst_events)} piores casos conjuntos:")

print(
    worst_events[
        [
            "timestamp_porto",
            "Porto",
            "Malaga",
            "average_frequency_Hz"
        ]
    ].to_string(index=False)
)

accepted_events = worst_events[
    (worst_events["Porto"] < FREQUENCY_THRESHOLD) &
    (worst_events["Malaga"] < FREQUENCY_THRESHOLD)
].copy()

accepted_events = accepted_events.reset_index(drop=True)

# Use a common timestamp for the three output files
accepted_events["event_timestamp"] = (
    accepted_events["timestamp_porto"]
)

print("\nEventos que cumprem ambas as condições:")
print(f"Casos analisados: {len(worst_events)}")
print(f"Eventos aceites: {len(accepted_events)}")

if not accepted_events.empty:
    print(
        accepted_events[
            [
                "event_timestamp",
                "Porto",
                "Malaga",
                "average_frequency_Hz"
            ]
        ].to_string(index=False)
    )
else:
    print(
        "Nenhum dos piores casos conjuntos apresentou "
        "frequências inferiores a 49.95 Hz nas duas zonas."
    )


for zone in ["Porto", "Malaga"]:

    if zone == "Porto":
        frequency_column = "Porto"
    else:
        frequency_column = "Malaga"

    result = accepted_events[
        ["event_timestamp", frequency_column]
    ].copy()

    result = result.rename(
        columns={
            "event_timestamp": "timestamp",
            frequency_column: "frequency_Hz"
        }
    )

    output_file = os.path.join(
        OUTPUT_FOLDER,
        f"{zone}_lowest_frequencies.csv"
    )

    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n{zone}: guardados {len(result)} eventos")
    print(f"Ficheiro: {output_file}")


belfort = data["Belfort"].copy()

belfort_rows = []

for _, event in accepted_events.iterrows():

    event_time = event["event_timestamp"]

    time_diff = (
        belfort["timestamp"] - event_time
    ).abs().dt.total_seconds()

    if time_diff.empty:
        frequency = np.nan

    else:
        closest_idx = time_diff.idxmin()
        difference = time_diff.loc[closest_idx]

        if difference <= TOLERANCE_SECONDS:
            frequency = belfort.loc[closest_idx, "Belfort"]
        else:
            frequency = np.nan

            print(
                f"Aviso: não existe medição de Belfort "
                f"até {TOLERANCE_SECONDS} s de {event_time}."
            )

    belfort_rows.append({
        "timestamp": event_time,
        "frequency_Hz": frequency
    })

belfort_result = pd.DataFrame(
    belfort_rows,
    columns=["timestamp", "frequency_Hz"]
)

output_file = os.path.join(
    OUTPUT_FOLDER,
    "Belfort_lowest_frequencies.csv"
)

belfort_result.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nBelfort: guardados {len(belfort_result)} eventos")
print(f"Ficheiro: {output_file}")

print("\nAnálise concluída.")

###===========================================================
# For Iberian Peninsula

# API_TOKEN = "d83e8bd0-fc3f-4031-ad1f-6758ba78ccd0"


# if not API_TOKEN:
#     raise ValueError(
#         "Define a variável de ambiente ENTSOE_API_TOKEN "
#         "com o teu token da ENTSO-E."
#     )

# URL = "https://web-api.tp.entsoe.eu/api"

# DOCUMENT_TYPE = "A75"  # Actual Generation per Production Type
# PROCESS_TYPE = "A16"   # Realised

# # Zones
# BIDDING_ZONES = {
#     "Portugal": "10YPT-REN------W",
#     "Spain": "10YES-REE------0"
# }

# SELECTED_FILES = {
#     "Porto": os.path.join(
#         "Lowest_Frequencies",
#         "Porto_lowest_frequencies.csv"
#     ),
#     "Malaga": os.path.join(
#         "Lowest_Frequencies",
#         "Malaga_lowest_frequencies.csv"
#     ),
#     "Belfort": os.path.join(
#         "Lowest_Frequencies",
#         "Belfort_lowest_frequencies.csv"
#     )
# }

# OUTPUT_FILE = "Generation_IB.csv"

# INTERVAL_MINUTES = 15

# REQUEST_DELAY = 1

# # PSR codes and their corresponding production types, as defined by ENTSO-E.
# PSR_TYPES = {
#     "B01": "Biomass",
#     "B02": "Fossil Brown coal/Lignite",
#     "B03": "Fossil Coal-derived gas",
#     "B04": "Fossil Gas",
#     "B05": "Fossil Hard coal",
#     "B06": "Fossil Oil",
#     "B07": "Fossil Oil shale",
#     "B08": "Fossil Peat",
#     "B09": "Geothermal",
#     "B10": "Hydro Pumped Storage",
#     "B11": "Hydro Run-of-river",
#     "B12": "Hydro Water Reservoir",
#     "B13": "Marine",
#     "B14": "Nuclear",
#     "B15": "Other renewable",
#     "B16": "Solar",
#     "B17": "Waste",
#     "B18": "Wind Offshore",
#     "B19": "Wind Onshore",
#     "B20": "Other",
#     "B21": "AC Link",
#     "B22": "DC Link",
#     "B23": "Substation",
#     "B24": "Energy storage",
#     "B25": "Unknown"
# }

# NAMESPACE = {
#     "ns": (
#         "urn:iec62325.351:tc57wg16:451-6:"
#         "generationloaddocument:3:0"
#     )
# }


# event_timestamps = []

# for location, file_path in SELECTED_FILES.items():

#     print(f"\nA ler os eventos de {location}...")

#     if not os.path.exists(file_path):
#         print(f"Ficheiro não encontrado: {file_path}")
#         continue

#     df_events = pd.read_csv(file_path)

#     if "timestamp" not in df_events.columns:
#         print(f"Coluna timestamp não encontrada em {file_path}")
#         continue

#     df_events = pd.read_csv(file_path)

#     if "timestamp" not in df_events.columns:
#         print(f"Coluna timestamp não encontrada em {file_path}")
#         continue

#     timestamps = pd.to_datetime(
#         df_events["timestamp"].astype(str).str.strip(),
#         format="mixed",
#         errors="coerce",
#         utc=True
#     ).dropna()

#     print(f"Eventos válidos em {location}: {len(timestamps)}")

#     event_timestamps.extend(timestamps.tolist())

# if not event_timestamps:
#     raise ValueError(
#         "Não foram encontrados timestamps válidos "
#         "nos ficheiros dos piores casos."
#     )

# event_timestamps = pd.DatetimeIndex(
#     event_timestamps
# ).unique().sort_values()

# print(f"\nNúmero de instantes únicos: {len(event_timestamps)}")

# intervals = []

# for timestamp in event_timestamps:

#     interval_start = timestamp.floor(
#         f"{INTERVAL_MINUTES}min"
#     )

#     interval_end = interval_start + pd.Timedelta(
#         minutes=INTERVAL_MINUTES
#     )

#     intervals.append({
#         "interval_start": interval_start,
#         "interval_end": interval_end
#     })

# intervals_df = pd.DataFrame(intervals).drop_duplicates()

# intervals_df = intervals_df.sort_values(
#     "interval_start"
# ).reset_index(drop=True)

# print(f"Intervalos únicos de 15 minutos a consultar: {len(intervals_df)}")

# def get_generation(zone_name, bidding_zone, start_dt, end_dt):

#     params = {
#         "securityToken": API_TOKEN,
#         "documentType": DOCUMENT_TYPE,
#         "processType": PROCESS_TYPE,
#         "in_Domain": bidding_zone,
#         "periodStart": start_dt.strftime("%Y%m%d%H%M"),
#         "periodEnd": end_dt.strftime("%Y%m%d%H%M")
#     }

#     print(
#         f"  {zone_name}: "
#         f"{start_dt.strftime('%Y-%m-%d %H:%M')} - "
#         f"{end_dt.strftime('%H:%M')} UTC"
#     )

#     response = requests.get(
#         URL,
#         params=params,
#         timeout=60
#     )

#     time.sleep(REQUEST_DELAY)

#     if response.status_code != 200:
#         print(
#             f"  Erro ENTSO-E ({response.status_code}): "
#             f"{response.text[:300]}"
#         )
#         return []

#     try:
#         root = ET.fromstring(response.content)
#     except ET.ParseError:
#         print("  Não foi possível interpretar o XML.")
#         return []

#     records = []

#     for timeseries in root.findall(
#         ".//ns:TimeSeries",
#         NAMESPACE
#     ):

#         psr_element = timeseries.find(
#             ".//ns:MktPSRType/ns:psrType",
#             NAMESPACE
#         )

#         if psr_element is None:
#             continue

#         psr_code = psr_element.text.strip()

#         production_type = PSR_TYPES.get(
#             psr_code,
#             psr_code
#         )

#         for period in timeseries.findall(
#             ".//ns:Period",
#             NAMESPACE
#         ):

#             start_element = period.find(
#                 "ns:timeInterval/ns:start",
#                 NAMESPACE
#             )

#             resolution_element = period.find(
#                 "ns:resolution",
#                 NAMESPACE
#             )

#             if (
#                 start_element is None
#                 or resolution_element is None
#             ):
#                 continue

#             period_start_dt = pd.to_datetime(
#                 start_element.text,
#                 utc=True
#             )

#             resolution = resolution_element.text

#             # Resoluções suportadas
#             if resolution == "PT15M":
#                 interval_minutes = 15
#             elif resolution == "PT30M":
#                 interval_minutes = 30
#             elif resolution == "PT60M":
#                 interval_minutes = 60
#             else:
#                 print(
#                     f"  Resolução não suportada: {resolution}"
#                 )
#                 continue

#             for point in period.findall(
#                 "ns:Point",
#                 NAMESPACE
#             ):

#                 position_element = point.find(
#                     "ns:position",
#                     NAMESPACE
#                 )

#                 quantity_element = point.find(
#                     "ns:quantity",
#                     NAMESPACE
#                 )

#                 if (
#                     position_element is None
#                     or quantity_element is None
#                 ):
#                     continue

#                 position = int(position_element.text)
#                 quantity = float(quantity_element.text)

#                 timestamp = (
#                     period_start_dt
#                     + pd.Timedelta(
#                         minutes=interval_minutes * (position - 1)
#                     )
#                 )

#                 if not (start_dt <= timestamp < end_dt):
#                     continue

#                 records.append({
#                     "timestamp": timestamp,
#                     "production_type": production_type,
#                     "psr_code": psr_code,
#                     "generation_MW": quantity,
#                     "country": zone_name
#                 })

#     return records

# all_generation = []

# for i, interval in intervals_df.iterrows():

#     start_dt = interval["interval_start"]
#     end_dt = interval["interval_end"]

#     print(
#         f"\nIntervalo {i + 1}/{len(intervals_df)}: "
#         f"{start_dt} - {end_dt}"
#     )

#     for country, bidding_zone in BIDDING_ZONES.items():

#         try:
#             records = get_generation(
#                 country,
#                 bidding_zone,
#                 start_dt,
#                 end_dt
#             )

#             all_generation.extend(records)

#             if not records:
#                 print(
#                     f"  AVISO: sem pontos de geração utilizáveis para "
#                     f"{country} neste intervalo."
#                 )

#         except requests.RequestException as error:
#             print(f"  Erro de ligação para {country}: {error}")


# print(f"\\nRegistos recebidos da ENTSO-E: {len(all_generation)}")

# expected_timestamps = pd.DatetimeIndex(
#     intervals_df["interval_start"],
#     name="timestamp"
# )

# all_technology_names = list(dict.fromkeys(PSR_TYPES.values()))

# if all_generation:
#     df_generation = pd.DataFrame(all_generation)

#     # Somar Portugal + Espanha para cada tecnologia e instante.
#     df_by_technology = (
#         df_generation
#         .groupby(["timestamp", "production_type"], as_index=False)["generation_MW"]
#         .sum()
#     )

#     df_ib = df_by_technology.pivot(
#         index="timestamp",
#         columns="production_type",
#         values="generation_MW"
#     )
#     df_ib.columns.name = None
# else:
#     df_ib = pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp"))

# for technology in all_technology_names:
#     if technology not in df_ib.columns:
#         df_ib[technology] = float("nan")

# df_ib = df_ib.reindex(expected_timestamps)

# technology_columns = all_technology_names

# df_ib["Total Generation (MW)"] = df_ib[technology_columns].sum(
#     axis=1,
#     min_count=1
# )

# df_ib = df_ib.reset_index()

# missing_mask = df_ib[technology_columns].isna().all(axis=1)
# if missing_mask.any():
#     print("\\nAVISO: a ENTSO-E não devolveu dados utilizáveis para:")
#     for timestamp in df_ib.loc[missing_mask, "timestamp"]:
#         print(f"  - {timestamp.strftime('%Y-%m-%d %H:%M')} UTC")


# df_ib["timestamp"] = pd.to_datetime(
#     df_ib["timestamp"],
#     utc=True
# ).dt.strftime("%Y-%m-%d %H:%M")

# numeric_columns = [col for col in df_ib.columns if col != "timestamp"]
# df_ib[numeric_columns] = df_ib[numeric_columns].apply(
#     pd.to_numeric, errors="coerce"
# ).round(2)

# df_ib = df_ib[
#     ["timestamp"] + technology_columns + ["Total Generation (MW)"]
# ]

# df_ib.to_csv(
#     OUTPUT_FILE,
#     index=False,
#     encoding="utf-8-sig"
# )


# print("\\n============================================")
# print("GERAÇÃO IBÉRICA — PROCESSAMENTO CONCLUÍDO")
# print("============================================")

# print(f"CSV criado: {OUTPUT_FILE}")
# print(f"Intervalos únicos de 15 minutos: {len(intervals_df)}")
# print(f"Linhas no CSV: {len(df_ib)}")
# print("Colunas incluídas: timestamp, tecnologias de produção e Total Generation (MW)")

# print("\\nPrimeiras linhas:")
# print(df_ib.head(20).to_string(index=False))


# ###===========================================================
# # For Central Europe

# API_TOKEN = "d83e8bd0-fc3f-4031-ad1f-6758ba78ccd0"


# if not API_TOKEN:
#     raise ValueError(
#         "Define a variável de ambiente ENTSOE_API_TOKEN "
#         "com o teu token da ENTSO-E."
#     )

# DOCUMENT_TYPE = "A75"       # Actual Generation per Production Type
# PROCESS_TYPE = "A16"        # Realised

# URL = "https://web-api.tp.entsoe.eu/api"

# INTERVAL_MINUTES = 15

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# LOWEST_DIR = os.path.join(BASE_DIR, "Lowest_Frequencies")

# SELECTED_FILES = {
#     "Porto": os.path.join(LOWEST_DIR, "Porto_lowest_frequencies.csv"),
#     "Malaga": os.path.join(LOWEST_DIR, "Malaga_lowest_frequencies.csv"),
#     "Belfort": os.path.join(LOWEST_DIR, "Belfort_lowest_frequencies.csv"),
# }


# COUNTRIES = {
#     "Austria": "10YAT-APG------L",
#     "Belgium": "10YBE----------2",
#     "Czechia": "10YCZ-CEPS-----N",
#     "Germany": "10Y1001A1001A83F",
#     "France": "10YFR-RTE------C",
#     "Croatia": "10YHR-HEP------M",
#     "Italy": "10YIT-GRTN-----B",
#     "Netherlands": "10YNL----------L",
#     "Poland": "10YPL-AREA-----S",
#     "Romania": "10YRO-TEL------P",
#     "Slovenia": "10YSI-ELES-----O",
#     "Slovakia": "10YSK-SEPS-----K",
# }

# # PSR codes and their corresponding production types, as defined by ENTSO-E.
# PSR_TYPES = {
#     "B01": "Biomass",
#     "B02": "Fossil Brown coal/Lignite",
#     "B03": "Fossil Coal-derived gas",
#     "B04": "Fossil Gas",
#     "B05": "Fossil Hard coal",
#     "B06": "Fossil Oil",
#     "B07": "Fossil Oil shale",
#     "B08": "Fossil Peat",
#     "B09": "Geothermal",
#     "B10": "Hydro Pumped Storage",
#     "B11": "Hydro Run-of-river",
#     "B12": "Hydro Water Reservoir",
#     "B13": "Marine",
#     "B14": "Nuclear",
#     "B15": "Other renewable",
#     "B16": "Solar",
#     "B17": "Waste",
#     "B18": "Wind Offshore",
#     "B19": "Wind Onshore",
#     "B20": "Other",
#     "B21": "AC Link",
#     "B22": "DC Link",
#     "B23": "Substation",
#     "B24": "Energy storage",
#     "B25": "Unknown",
# }


# NAMESPACE = {
#     "ns": "urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0"
# }

# event_timestamps = []

# for location, file_path in SELECTED_FILES.items():

#     print(f"\nA ler eventos: {location}")

#     if not os.path.isfile(file_path):
#         print(f"AVISO: Ficheiro não encontrado: {file_path}")
#         continue

#     df_events = pd.read_csv(file_path)

#     if "timestamp" not in df_events.columns:
#         print(f"AVISO: Não existe a coluna timestamp em {file_path}")
#         continue

#     df_events = pd.read_csv(file_path)

#     if "timestamp" not in df_events.columns:
#         print(f"Coluna timestamp não encontrada em {file_path}")
#         continue

#     timestamps = pd.to_datetime(
#         df_events["timestamp"].astype(str).str.strip(),
#         format="mixed",
#         errors="coerce",
#         utc=True
#     ).dropna()

#     print(f"Eventos válidos em {location}: {len(timestamps)}")

#     event_timestamps.extend(timestamps.tolist())


# if not event_timestamps:
#     raise ValueError(
#         "Não foram encontrados timestamps válidos nos ficheiros dos eventos."
#     )

# event_intervals = set()

# for timestamp in event_timestamps:

#     interval_start = timestamp.floor(f"{INTERVAL_MINUTES}min")

#     event_intervals.add(interval_start)


# event_intervals = sorted(event_intervals)

# print("\n========================================")
# print("       INTERVALOS ÚNICOS IDENTIFICADOS")
# print("========================================")

# print(f"Eventos válidos: {len(event_timestamps)}")
# print(f"Intervalos únicos de 15 minutos: {len(event_intervals)}")

# for interval_start in event_intervals:
#     interval_end = interval_start + timedelta(minutes=INTERVAL_MINUTES)

#     print(
#         f"{interval_start.strftime('%Y-%m-%d %H:%M')} "
#         f"-> {interval_end.strftime('%H:%M')}"
#     )


# all_data = []

# for interval_number, interval_start in enumerate(event_intervals, start=1):

#     interval_end = interval_start + timedelta(minutes=INTERVAL_MINUTES)

#     START = interval_start.strftime("%Y%m%d%H%M")
#     END = interval_end.strftime("%Y%m%d%H%M")

#     print("\n========================================")
#     print(f"INTERVALO {interval_number}/{len(event_intervals)}")
#     print(f"Período: {START} -> {END}")
#     print("========================================")

#     for country, bidding_zone in COUNTRIES.items():

#         print(f"  A consultar {country}...", end=" ")

#         params = {
#             "securityToken": API_TOKEN,
#             "documentType": DOCUMENT_TYPE,
#             "processType": PROCESS_TYPE,
#             "in_Domain": bidding_zone,
#             "periodStart": START,
#             "periodEnd": END,
#         }

#         try:
#             response = requests.get(
#                 URL,
#                 params=params,
#                 timeout=60
#             )

#         except requests.RequestException as error:
#             print(f"ERRO de ligação: {error}")
#             continue

#         if response.status_code != 200:
#             print(f"ERRO HTTP {response.status_code}")
#             continue

#         try:
#             root = ET.fromstring(response.content)

#         except ET.ParseError:
#             print("ERRO: resposta XML inválida")
#             continue

#         country_records = 0

#         for timeseries in root.findall(".//ns:TimeSeries", NAMESPACE):

#             # -----------------------------------------------
#             # PRODUCTION TYPE
#             # -----------------------------------------------

#             psr_element = timeseries.find(
#                 ".//ns:MktPSRType/ns:psrType",
#                 NAMESPACE
#             )

#             if psr_element is None or psr_element.text is None:
#                 continue

#             psr_code = psr_element.text.strip()

#             production_type = PSR_TYPES.get(psr_code, psr_code)

#             # -----------------------------------------------
#             # PERIODS
#             # -----------------------------------------------

#             for period in timeseries.findall(".//ns:Period", NAMESPACE):

#                 start_element = period.find(
#                     "ns:timeInterval/ns:start",
#                     NAMESPACE
#                 )

#                 resolution_element = period.find(
#                     "ns:resolution",
#                     NAMESPACE
#                 )

#                 if (
#                     start_element is None
#                     or resolution_element is None
#                     or start_element.text is None
#                     or resolution_element.text is None
#                 ):
#                     continue

#                 period_start_dt = pd.to_datetime(
#                     start_element.text,
#                     utc=True
#                 )

#                 resolution = resolution_element.text

#                 resolution_minutes = {
#                     "PT15M": 15,
#                     "PT30M": 30,
#                     "PT60M": 60,
#                 }.get(resolution)

#                 if resolution_minutes is None:
#                     print(f"\n  Resolução desconhecida: {resolution}")
#                     continue

#                 # -------------------------------------------
#                 # POINTS
#                 # -------------------------------------------

#                 for point in period.findall("ns:Point", NAMESPACE):

#                     position_element = point.find(
#                         "ns:position",
#                         NAMESPACE
#                     )

#                     quantity_element = point.find(
#                         "ns:quantity",
#                         NAMESPACE
#                     )

#                     if (
#                         position_element is None
#                         or quantity_element is None
#                         or position_element.text is None
#                         or quantity_element.text is None
#                     ):
#                         continue

#                     try:
#                         position = int(position_element.text)
#                         quantity = float(quantity_element.text)

#                     except (ValueError, TypeError):
#                         continue

#                     timestamp = (
#                         period_start_dt
#                         + pd.Timedelta(
#                             minutes=resolution_minutes * (position - 1)
#                         )
#                     )

#                     if not (interval_start <= timestamp < interval_end):
#                         continue

#                     all_data.append({
#                         "timestamp": timestamp,
#                         "country": country,
#                         "production_type": production_type,
#                         "generation_MW": quantity,
#                     })

#                     country_records += 1

#         print(f"{country_records} registos")



# if not all_data:
#     raise SystemExit(
#         "\nERRO: Não foram encontrados dados de geração para os intervalos."
#     )

# print("\n========================================")
# print("          DADOS RECEBIDOS")
# print("========================================")

# print(f"Total de registos recebidos: {len(all_data)}")



# df = pd.DataFrame(all_data)

# # The same hourly or 30-minute point may be returned by more than
# # one query when different events fall within the same period.
# df = df.drop_duplicates(
#     subset=["timestamp", "country", "production_type"],
#     keep="last"
# )



# df_central_europe = (
#     df.groupby(
#         ["timestamp", "production_type"],
#         as_index=False
#     )["generation_MW"]
#     .sum()
# )


# df_central_europe = (
#     df_central_europe.pivot(
#         index="timestamp",
#         columns="production_type",
#         values="generation_MW"
#     )
#     .reset_index()
# )

# df_central_europe.columns.name = None


# df_central_europe = df_central_europe.sort_values("timestamp")



# numeric_columns = (
#     df_central_europe
#     .select_dtypes(include="number")
#     .columns
# )

# df_central_europe[numeric_columns] = (
#     df_central_europe[numeric_columns].round(2)
# )


# df_central_europe["timestamp"] = (
#     pd.to_datetime(df_central_europe["timestamp"], utc=True)
#     .dt.strftime("%Y-%m-%d %H:%M")
# )

# technology_order = [
#     "Biomass",
#     "Energy storage",
#     "Fossil Brown coal/Lignite",
#     "Fossil Coal-derived gas",
#     "Fossil Gas",
#     "Fossil Hard coal",
#     "Fossil Oil",
#     "Fossil Oil shale",
#     "Fossil Peat",
#     "Geothermal",
#     "Hydro Pumped Storage",
#     "Hydro Run-of-river",
#     "Hydro Water Reservoir",
#     "Marine",
#     "Nuclear",
#     "Other renewable",
#     "Solar",
#     "Waste",
#     "Wind Offshore",
#     "Wind Onshore",
#     "Other",
# ]

# existing_columns = [
#     column
#     for column in technology_order
#     if column in df_central_europe.columns
# ]

# df_central_europe = df_central_europe[
#     ["timestamp"] + existing_columns
# ]

# # Use n/e when a technology has no reported value for a timestamp.
# df_central_europe[existing_columns] = (
#     df_central_europe[existing_columns].fillna("n/e")
# )


# output_file = os.path.join(
#     BASE_DIR,
#     "Generation_CE.csv"
# )

# df_central_europe.to_csv(
#     output_file,
#     index=False,
#     encoding="utf-8-sig"
# )


# print("\n========================================")
# print("              COMPLETED")
# print("========================================")

# print(f"\nCSV criado: {output_file}")
# print(f"Número de linhas: {len(df_central_europe)}")

# print("\nTecnologias incluídas:")

# for column in existing_columns:
#     print(f" - {column}")

# print("\nPrimeiras linhas:")

# print(
#     df_central_europe.head(24).to_string(index=False)
# )

# ###==========================================================
# # Calculate the parameters H, R and D for each technology in the generation CSV.

# BASE_DIR = Path(__file__).resolve().parent
# SB = 1000.0  # MVA — sistem base
# R_TYPICAL = 0.05
# D_TYPICAL = 1.0

# ZONES = {
#     "IB": {
#         "input": BASE_DIR / "Generation_IB.csv",
#         "output": BASE_DIR / "H_R_D_Sb_IB.csv",
#     },
#     "CE": {
#         "input": BASE_DIR / "Generation_CE.csv",
#         "output": BASE_DIR / "H_R_D_Sb_CE.csv",
#     },
# }

# # Typical values of H (in seconds) and fc (fraction of the total generation) for each production type.
# PRODUCTION_DATA = {
#     "Nuclear": {"H": 5.9, "fc": 0.96},
#     "Fossil Brown coal/Lignite": {"H": 3.8, "fc": 0.81},
#     "Fossil Peat": {"H": 3.8, "fc": 0.59},
#     "Fossil Hard coal": {"H": 4.2, "fc": 0.70},
#     "Fossil Gas": {"H": 4.2, "fc": 0.60},
#     "Fossil Coal-derived gas": {"H": 4.2, "fc": 0.54},
#     "Fossil Oil": {"H": 4.3, "fc": 0.40},
#     "Fossil Oil shale": {"H": 4.3, "fc": 0.40},
#     "Hydro Run-of-river": {"H": 2.7, "fc": 0.61},
#     "Hydro Water Reservoir": {"H": 3.7, "fc": 0.56},
#     "Hydro Pumped Storage": {"H": 3.5, "fc": 0.46},
#     "Wind Onshore": {"H": 0.0, "fc": None},
#     "Wind Offshore": {"H": 0.0, "fc": None},
#     "Solar": {"H": 0.0, "fc": None},
#     "Other renewable": {"H": 3.5, "fc": 0.50},
#     "Geothermal": {"H": 3.5, "fc": 0.83},
#     "Other": {"H": 3.8, "fc": 0.56},
#     "Waste": {"H": 3.8, "fc": 0.28},
#     "Marine": {"H": 3.8, "fc": 0.50},
#     "Biomass": {"H": 3.3, "fc": 0.70},
# }


# def load_generation_csv(path: Path) -> pd.DataFrame:
#     """Read generation CSV and normalize timestamp/technology columns."""
#     if not path.exists():
#         raise FileNotFoundError(
#             f"Não encontrei o ficheiro: {path}\n"
#             "Confirma que o CSV está na mesma pasta deste script."
#         )

#     df = pd.read_csv(path, encoding="utf-8-sig")
#     df.columns = [str(c).strip() for c in df.columns]

#     if "timestamp" not in df.columns:
#         raise ValueError(
#             f"O ficheiro {path.name} não tem uma coluna chamada 'timestamp'. "
#             f"Colunas encontradas: {list(df.columns)}"
#         )

#     # Convert timestamps, keeping timezone information if present.
#     df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
#     invalid_ts = df["timestamp"].isna()
#     if invalid_ts.any():
#         print(f"Aviso: {invalid_ts.sum()} linha(s) com timestamp inválido em {path.name}; serão ignoradas.")
#         df = df.loc[~invalid_ts].copy()

#     for tech in PRODUCTION_DATA:
#         if tech in df.columns:
#             df[tech] = pd.to_numeric(df[tech], errors="coerce")

#     tech_columns_present = [tech for tech in PRODUCTION_DATA if tech in df.columns]
#     if df["timestamp"].duplicated().any():
#         print(f"Aviso: existem timestamps repetidos em {path.name}; serão agregados.")
#         if tech_columns_present:
#             df = df.groupby("timestamp", as_index=False)[tech_columns_present].sum(min_count=1)
#         else:
#             df = df[["timestamp"]].drop_duplicates()

#     return df


# def calculate_parameters(input_path: Path, output_path: Path, zone_name: str) -> None:
#     df = load_generation_csv(input_path)
#     result = pd.DataFrame({"timestamp": df["timestamp"]})

#     h_columns = []
#     r_columns = []
#     d_columns = []

#     print(f"\n--- Zona {zone_name}: {input_path.name} ---")
#     print(f"Intervalos lidos: {len(df)}")

#     for technology, params in PRODUCTION_DATA.items():
#         if technology not in df.columns:
#             print(f"Aviso: tecnologia '{technology}' não existe em {input_path.name}; será ignorada.")
#             continue

#         pg = pd.to_numeric(df[technology], errors="coerce")
#         pg = pg.where(pg >= 0)  # negative generation values are not used in this model
#         h_typical = float(params["H"])
#         fc = params["fc"]

#         h_name = f"H_{technology}"
#         r_name = f"R_{technology}"
#         d_name = f"D_{technology}"

#         if fc is None:
#             h = pd.Series(np.where(pg.notna(), 0.0, np.nan), index=df.index)
#             r = pd.Series(np.nan, index=df.index)
#             d = pd.Series(np.nan, index=df.index)
#         else:
#             # Sn = Pg / fc, in MW (treated as MVA for this simplified model).
#             sn = pg / float(fc)
#             h = h_typical * (sn / SB)
#             h = h.where(pg.notna()).clip(lower=0)

#             # R_Sb = R_typical * (Sb / Sn); undefined if Sn = 0.
#             r = R_TYPICAL * (SB / sn)
#             r = r.where((pg.notna()) & (sn > 0))
#             r = r.replace([np.inf, -np.inf], np.nan)

#             # D_Sb = D_typical * (Sn / Sb).
#             d = D_TYPICAL * (sn / SB)
#             d = d.where(pg.notna()).clip(lower=0)

#         result[h_name] = h
#         result[r_name] = r
#         result[d_name] = d
#         h_columns.append(h_name)
#         r_columns.append(r_name)
#         d_columns.append(d_name)

#     result["H_total"] = result[h_columns].sum(axis=1, min_count=1) if h_columns else np.nan
#     result["D_total"] = result[d_columns].sum(axis=1, min_count=1) if d_columns else np.nan

#     if r_columns:
#         r_frame = result[r_columns].where(result[r_columns] > 0)
#         reciprocal_sum = (1.0 / r_frame).sum(axis=1, min_count=1)
#         result["R_equivalent"] = 1.0 / reciprocal_sum
#         result.loc[reciprocal_sum.isna() | (reciprocal_sum <= 0), "R_equivalent"] = np.nan
#     else:
#         result["R_equivalent"] = np.nan

#     result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M")

#     numeric_cols = [c for c in result.columns if c != "timestamp"]
#     result[numeric_cols] = result[numeric_cols].round(6)
#     result.to_csv(output_path, index=False, encoding="utf-8-sig")

#     print(f"Ficheiro criado: {output_path.name}")
#     print("Primeiras linhas:")
#     print(result.head(5).to_string(index=False))


# def main() -> None:
#     for zone, files in ZONES.items():
#         calculate_parameters(files["input"], files["output"], zone)

# if __name__ == "__main__":
#     main()


API_TOKEN = "d83e8bd0-fc3f-4031-ad1f-6758ba78ccd0"


if not API_TOKEN:
    raise ValueError(
        "Define a variável de ambiente ENTSOE_API_TOKEN "
        "com o teu token da ENTSO-E."
    )

URL = "https://web-api.tp.entsoe.eu/api"

DOCUMENT_TYPE = "A75"  # Actual Generation per Production Type
PROCESS_TYPE = "A16"   # Realised

# Zones
BIDDING_ZONES = {
    "Portugal": "10YPT-REN------W",
    "Spain": "10YES-REE------0"
}

SELECTED_FILES = {
    "Porto": os.path.join(
        "Lowest_Frequencies",
        "Porto_lowest_frequencies.csv"
    ),
    "Malaga": os.path.join(
        "Lowest_Frequencies",
        "Malaga_lowest_frequencies.csv"
    ),
    "Belfort": os.path.join(
        "Lowest_Frequencies",
        "Belfort_lowest_frequencies.csv"
    )
}

OUTPUT_FILE = "Generation_IB.csv"

INTERVAL_MINUTES = 15

REQUEST_DELAY = 1

# PSR codes and their corresponding production types, as defined by ENTSO-E.
PSR_TYPES = {
    "B01": "Biomass",
    "B02": "Fossil Brown coal/Lignite",
    "B03": "Fossil Coal-derived gas",
    "B04": "Fossil Gas",
    "B05": "Fossil Hard coal",
    "B06": "Fossil Oil",
    "B07": "Fossil Oil shale",
    "B08": "Fossil Peat",
    "B09": "Geothermal",
    "B10": "Hydro Pumped Storage",
    "B11": "Hydro Run-of-river",
    "B12": "Hydro Water Reservoir",
    "B13": "Marine",
    "B14": "Nuclear",
    "B15": "Other renewable",
    "B16": "Solar",
    "B17": "Waste",
    "B18": "Wind Offshore",
    "B19": "Wind Onshore",
    "B20": "Other",
    "B21": "AC Link",
    "B22": "DC Link",
    "B23": "Substation",
    "B24": "Energy storage",
    "B25": "Unknown"
}

NAMESPACE = {
    "ns": (
        "urn:iec62325.351:tc57wg16:451-6:"
        "generationloaddocument:3:0"
    )
}


event_timestamps = []

for location, file_path in SELECTED_FILES.items():

    print(f"\nA ler os eventos de {location}...")

    if not os.path.exists(file_path):
        print(f"Ficheiro não encontrado: {file_path}")
        continue

    df_events = pd.read_csv(file_path)

    if "timestamp" not in df_events.columns:
        print(f"Coluna timestamp não encontrada em {file_path}")
        continue

    df_events = pd.read_csv(file_path)

    if "timestamp" not in df_events.columns:
        print(f"Coluna timestamp não encontrada em {file_path}")
        continue

    timestamps = pd.to_datetime(
        df_events["timestamp"].astype(str).str.strip(),
        format="mixed",
        errors="coerce",
        utc=True
    ).dropna()

    print(f"Eventos válidos em {location}: {len(timestamps)}")

    event_timestamps.extend(timestamps.tolist())

if not event_timestamps:
    raise ValueError(
        "Não foram encontrados timestamps válidos "
        "nos ficheiros dos piores casos."
    )

event_timestamps = pd.DatetimeIndex(
    event_timestamps
).unique().sort_values()

print(f"\nNúmero de instantes únicos: {len(event_timestamps)}")

intervals = []

for timestamp in event_timestamps:

    interval_start = timestamp.floor(
        f"{INTERVAL_MINUTES}min"
    )

    interval_end = interval_start + pd.Timedelta(
        minutes=INTERVAL_MINUTES
    )

    intervals.append({
        "interval_start": interval_start,
        "interval_end": interval_end
    })

intervals_df = pd.DataFrame(intervals).drop_duplicates()

intervals_df = intervals_df.sort_values(
    "interval_start"
).reset_index(drop=True)

print(f"Intervalos únicos de 15 minutos a consultar: {len(intervals_df)}")

def get_generation(zone_name, bidding_zone, start_dt, end_dt):

    params = {
        "securityToken": API_TOKEN,
        "documentType": DOCUMENT_TYPE,
        "processType": PROCESS_TYPE,
        "in_Domain": bidding_zone,
        "periodStart": start_dt.strftime("%Y%m%d%H%M"),
        "periodEnd": end_dt.strftime("%Y%m%d%H%M")
    }

    print(
        f"  {zone_name}: "
        f"{start_dt.strftime('%Y-%m-%d %H:%M')} - "
        f"{end_dt.strftime('%H:%M')} UTC"
    )

    response = requests.get(
        URL,
        params=params,
        timeout=60
    )

    time.sleep(REQUEST_DELAY)

    if response.status_code != 200:
        print(
            f"  Erro ENTSO-E ({response.status_code}): "
            f"{response.text[:300]}"
        )
        return []

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError:
        print("  Não foi possível interpretar o XML.")
        return []

    records = []

    for timeseries in root.findall(
        ".//ns:TimeSeries",
        NAMESPACE
    ):

        psr_element = timeseries.find(
            ".//ns:MktPSRType/ns:psrType",
            NAMESPACE
        )

        if psr_element is None:
            continue

        psr_code = psr_element.text.strip()

        production_type = PSR_TYPES.get(
            psr_code,
            psr_code
        )

        for period in timeseries.findall(
            ".//ns:Period",
            NAMESPACE
        ):

            start_element = period.find(
                "ns:timeInterval/ns:start",
                NAMESPACE
            )

            resolution_element = period.find(
                "ns:resolution",
                NAMESPACE
            )

            if (
                start_element is None
                or resolution_element is None
            ):
                continue

            period_start_dt = pd.to_datetime(
                start_element.text,
                utc=True
            )

            resolution = resolution_element.text

            # Resoluções suportadas
            if resolution == "PT15M":
                interval_minutes = 15
            elif resolution == "PT30M":
                interval_minutes = 30
            elif resolution == "PT60M":
                interval_minutes = 60
            else:
                print(
                    f"  Resolução não suportada: {resolution}"
                )
                continue

            for point in period.findall(
                "ns:Point",
                NAMESPACE
            ):

                position_element = point.find(
                    "ns:position",
                    NAMESPACE
                )

                quantity_element = point.find(
                    "ns:quantity",
                    NAMESPACE
                )

                if (
                    position_element is None
                    or quantity_element is None
                ):
                    continue

                position = int(position_element.text)
                quantity = float(quantity_element.text)

                timestamp = (
                    period_start_dt
                    + pd.Timedelta(
                        minutes=interval_minutes * (position - 1)
                    )
                )

                if not (start_dt <= timestamp < end_dt):
                    continue

                records.append({
                    "timestamp": timestamp,
                    "production_type": production_type,
                    "psr_code": psr_code,
                    "generation_MW": quantity,
                    "country": zone_name
                })

    return records

all_generation = []

for i, interval in intervals_df.iterrows():

    start_dt = interval["interval_start"]
    end_dt = interval["interval_end"]

    print(
        f"\nIntervalo {i + 1}/{len(intervals_df)}: "
        f"{start_dt} - {end_dt}"
    )

    for country, bidding_zone in BIDDING_ZONES.items():

        try:
            records = get_generation(
                country,
                bidding_zone,
                start_dt,
                end_dt
            )

            all_generation.extend(records)

            if not records:
                print(
                    f"  AVISO: sem pontos de geração utilizáveis para "
                    f"{country} neste intervalo."
                )

        except requests.RequestException as error:
            print(f"  Erro de ligação para {country}: {error}")


print(f"\\nRegistos recebidos da ENTSO-E: {len(all_generation)}")

expected_timestamps = pd.DatetimeIndex(
    intervals_df["interval_start"],
    name="timestamp"
)

all_technology_names = [name for name in dict.fromkeys(PSR_TYPES.values()) if name != "Unknown"]

if all_generation:
    df_generation = pd.DataFrame(all_generation)

    # Somar Portugal + Espanha para cada tecnologia e instante.
    df_by_technology = (
        df_generation
        .groupby(["timestamp", "production_type"], as_index=False)["generation_MW"]
        .sum()
    )

    df_ib = df_by_technology.pivot(
        index="timestamp",
        columns="production_type",
        values="generation_MW"
    )
    df_ib.columns.name = None
else:
    df_ib = pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp"))

for technology in all_technology_names:
    if technology not in df_ib.columns:
        df_ib[technology] = float("nan")

df_ib = df_ib.reindex(expected_timestamps)

technology_columns = all_technology_names

generation_sum_columns = [
    technology for technology in technology_columns
    if technology not in ["AC Link", "DC Link", "Substation"]
]

df_ib["Total Generation (MW)"] = df_ib[generation_sum_columns].sum(
    axis=1,
    min_count=1
)

df_ib = df_ib.reset_index()

missing_mask = df_ib[technology_columns].isna().all(axis=1)
if missing_mask.any():
    print("\\nAVISO: a ENTSO-E não devolveu dados utilizáveis para:")
    for timestamp in df_ib.loc[missing_mask, "timestamp"]:
        print(f"  - {timestamp.strftime('%Y-%m-%d %H:%M')} UTC")


df_ib["timestamp"] = pd.to_datetime(
    df_ib["timestamp"],
    utc=True
).dt.strftime("%Y-%m-%d %H:%M")

numeric_columns = [col for col in df_ib.columns if col != "timestamp"]
df_ib[numeric_columns] = df_ib[numeric_columns].apply(
    pd.to_numeric, errors="coerce"
).round(2)

df_ib = df_ib[
    ["timestamp"] + technology_columns + ["Total Generation (MW)"]
]

df_ib.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


print("\\n============================================")
print("GERAÇÃO IBÉRICA — PROCESSAMENTO CONCLUÍDO")
print("============================================")

print(f"CSV criado: {OUTPUT_FILE}")
print(f"Intervalos únicos de 15 minutos: {len(intervals_df)}")
print(f"Linhas no CSV: {len(df_ib)}")
print("Colunas incluídas: timestamp, tecnologias de produção e Total Generation (MW)")

print("\\nPrimeiras linhas:")
print(df_ib.head(20).to_string(index=False))


###===========================================================
# For Central Europe

API_TOKEN = "d83e8bd0-fc3f-4031-ad1f-6758ba78ccd0"


if not API_TOKEN:
    raise ValueError(
        "Define a variável de ambiente ENTSOE_API_TOKEN "
        "com o teu token da ENTSO-E."
    )

DOCUMENT_TYPE = "A75"       # Actual Generation per Production Type
PROCESS_TYPE = "A16"        # Realised

URL = "https://web-api.tp.entsoe.eu/api"

INTERVAL_MINUTES = 15

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOWEST_DIR = os.path.join(BASE_DIR, "Lowest_Frequencies")

SELECTED_FILES = {
    "Porto": os.path.join(LOWEST_DIR, "Porto_lowest_frequencies.csv"),
    "Malaga": os.path.join(LOWEST_DIR, "Malaga_lowest_frequencies.csv"),
    "Belfort": os.path.join(LOWEST_DIR, "Belfort_lowest_frequencies.csv"),
}


COUNTRIES = {
    "Austria": "10YAT-APG------L",
    "Belgium": "10YBE----------2",
    "Czechia": "10YCZ-CEPS-----N",
    "Germany": "10Y1001A1001A83F",
    "France": "10YFR-RTE------C",
    "Croatia": "10YHR-HEP------M",
    "Italy": "10YIT-GRTN-----B",
    "Netherlands": "10YNL----------L",
    "Poland": "10YPL-AREA-----S",
    "Romania": "10YRO-TEL------P",
    "Slovenia": "10YSI-ELES-----O",
    "Slovakia": "10YSK-SEPS-----K",
}

# PSR codes and their corresponding production types, as defined by ENTSO-E.
PSR_TYPES = {
    "B01": "Biomass",
    "B02": "Fossil Brown coal/Lignite",
    "B03": "Fossil Coal-derived gas",
    "B04": "Fossil Gas",
    "B05": "Fossil Hard coal",
    "B06": "Fossil Oil",
    "B07": "Fossil Oil shale",
    "B08": "Fossil Peat",
    "B09": "Geothermal",
    "B10": "Hydro Pumped Storage",
    "B11": "Hydro Run-of-river",
    "B12": "Hydro Water Reservoir",
    "B13": "Marine",
    "B14": "Nuclear",
    "B15": "Other renewable",
    "B16": "Solar",
    "B17": "Waste",
    "B18": "Wind Offshore",
    "B19": "Wind Onshore",
    "B20": "Other",
    "B21": "AC Link",
    "B22": "DC Link",
    "B23": "Substation",
    "B24": "Energy storage",
    "B25": "Unknown",
}


NAMESPACE = {
    "ns": "urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0"
}

event_timestamps = []

for location, file_path in SELECTED_FILES.items():

    print(f"\nA ler eventos: {location}")

    if not os.path.isfile(file_path):
        print(f"AVISO: Ficheiro não encontrado: {file_path}")
        continue

    df_events = pd.read_csv(file_path)

    if "timestamp" not in df_events.columns:
        print(f"AVISO: Não existe a coluna timestamp em {file_path}")
        continue

    df_events = pd.read_csv(file_path)

    if "timestamp" not in df_events.columns:
        print(f"Coluna timestamp não encontrada em {file_path}")
        continue

    timestamps = pd.to_datetime(
        df_events["timestamp"].astype(str).str.strip(),
        format="mixed",
        errors="coerce",
        utc=True
    ).dropna()

    print(f"Eventos válidos em {location}: {len(timestamps)}")

    event_timestamps.extend(timestamps.tolist())


if not event_timestamps:
    raise ValueError(
        "Não foram encontrados timestamps válidos nos ficheiros dos eventos."
    )

event_intervals = set()

for timestamp in event_timestamps:

    interval_start = timestamp.floor(f"{INTERVAL_MINUTES}min")

    event_intervals.add(interval_start)


event_intervals = sorted(event_intervals)

print("\n========================================")
print("       INTERVALOS ÚNICOS IDENTIFICADOS")
print("========================================")

print(f"Eventos válidos: {len(event_timestamps)}")
print(f"Intervalos únicos de 15 minutos: {len(event_intervals)}")

for interval_start in event_intervals:
    interval_end = interval_start + timedelta(minutes=INTERVAL_MINUTES)

    print(
        f"{interval_start.strftime('%Y-%m-%d %H:%M')} "
        f"-> {interval_end.strftime('%H:%M')}"
    )


all_data = []

for interval_number, interval_start in enumerate(event_intervals, start=1):

    interval_end = interval_start + timedelta(minutes=INTERVAL_MINUTES)

    START = interval_start.strftime("%Y%m%d%H%M")
    END = interval_end.strftime("%Y%m%d%H%M")

    print("\n========================================")
    print(f"INTERVALO {interval_number}/{len(event_intervals)}")
    print(f"Período: {START} -> {END}")
    print("========================================")

    for country, bidding_zone in COUNTRIES.items():

        print(f"  A consultar {country}...", end=" ")

        params = {
            "securityToken": API_TOKEN,
            "documentType": DOCUMENT_TYPE,
            "processType": PROCESS_TYPE,
            "in_Domain": bidding_zone,
            "periodStart": START,
            "periodEnd": END,
        }

        try:
            response = requests.get(
                URL,
                params=params,
                timeout=60
            )

        except requests.RequestException as error:
            print(f"ERRO de ligação: {error}")
            continue

        if response.status_code != 200:
            print(f"ERRO HTTP {response.status_code}")
            continue

        try:
            root = ET.fromstring(response.content)

        except ET.ParseError:
            print("ERRO: resposta XML inválida")
            continue

        country_records = 0

        for timeseries in root.findall(".//ns:TimeSeries", NAMESPACE):

            # -----------------------------------------------
            # PRODUCTION TYPE
            # -----------------------------------------------

            psr_element = timeseries.find(
                ".//ns:MktPSRType/ns:psrType",
                NAMESPACE
            )

            if psr_element is None or psr_element.text is None:
                continue

            psr_code = psr_element.text.strip()

            production_type = PSR_TYPES.get(psr_code, psr_code)

            # -----------------------------------------------
            # PERIODS
            # -----------------------------------------------

            for period in timeseries.findall(".//ns:Period", NAMESPACE):

                start_element = period.find(
                    "ns:timeInterval/ns:start",
                    NAMESPACE
                )

                resolution_element = period.find(
                    "ns:resolution",
                    NAMESPACE
                )

                if (
                    start_element is None
                    or resolution_element is None
                    or start_element.text is None
                    or resolution_element.text is None
                ):
                    continue

                period_start_dt = pd.to_datetime(
                    start_element.text,
                    utc=True
                )

                resolution = resolution_element.text

                resolution_minutes = {
                    "PT15M": 15,
                    "PT30M": 30,
                    "PT60M": 60,
                }.get(resolution)

                if resolution_minutes is None:
                    print(f"\n  Resolução desconhecida: {resolution}")
                    continue

                # -------------------------------------------
                # POINTS
                # -------------------------------------------

                for point in period.findall("ns:Point", NAMESPACE):

                    position_element = point.find(
                        "ns:position",
                        NAMESPACE
                    )

                    quantity_element = point.find(
                        "ns:quantity",
                        NAMESPACE
                    )

                    if (
                        position_element is None
                        or quantity_element is None
                        or position_element.text is None
                        or quantity_element.text is None
                    ):
                        continue

                    try:
                        position = int(position_element.text)
                        quantity = float(quantity_element.text)

                    except (ValueError, TypeError):
                        continue

                    timestamp = (
                        period_start_dt
                        + pd.Timedelta(
                            minutes=resolution_minutes * (position - 1)
                        )
                    )

                    if not (interval_start <= timestamp < interval_end):
                        continue

                    all_data.append({
                        "timestamp": timestamp,
                        "country": country,
                        "production_type": production_type,
                        "generation_MW": quantity,
                    })

                    country_records += 1

        print(f"{country_records} registos")



if not all_data:
    raise SystemExit(
        "\nERRO: Não foram encontrados dados de geração para os intervalos."
    )

print("\n========================================")
print("          DADOS RECEBIDOS")
print("========================================")

print(f"Total de registos recebidos: {len(all_data)}")



df = pd.DataFrame(all_data)

# The same hourly or 30-minute point may be returned by more than
# one query when different events fall within the same period.
df = df.drop_duplicates(
    subset=["timestamp", "country", "production_type"],
    keep="last"
)



df_central_europe = (
    df.groupby(
        ["timestamp", "production_type"],
        as_index=False
    )["generation_MW"]
    .sum()
)


df_central_europe = (
    df_central_europe.pivot(
        index="timestamp",
        columns="production_type",
        values="generation_MW"
    )
    .reset_index()
)

df_central_europe.columns.name = None


df_central_europe = df_central_europe.sort_values("timestamp")



numeric_columns = (
    df_central_europe
    .select_dtypes(include="number")
    .columns
)

df_central_europe[numeric_columns] = (
    df_central_europe[numeric_columns].round(2)
)


df_central_europe["timestamp"] = (
    pd.to_datetime(df_central_europe["timestamp"], utc=True)
    .dt.strftime("%Y-%m-%d %H:%M")
)

# Usar exatamente as mesmas 24 tecnologias do ficheiro IB.
# "Unknown" é excluída em ambas as áreas para manter 26 colunas:
# timestamp + 24 tecnologias + Total Generation (MW).
technology_columns = [
    name for name in dict.fromkeys(PSR_TYPES.values())
    if name != "Unknown"
]

for technology in technology_columns:
    if technology not in df_central_europe.columns:
        df_central_europe[technology] = float("nan")

# Calcular a geração total com os valores numéricos disponíveis.
generation_sum_columns = [
    technology for technology in technology_columns
    if technology not in ["AC Link", "DC Link", "Substation"]
]

df_central_europe["Total Generation (MW)"] = (
    df_central_europe[generation_sum_columns]
    .sum(axis=1, min_count=1)
)

# Garantir a mesma ordem de colunas do IB.
df_central_europe = df_central_europe[
    ["timestamp"] + technology_columns + ["Total Generation (MW)"]
]

# Arredondar valores numéricos e representar dados em falta como n/e.
numeric_columns = ["Total Generation (MW)"] + technology_columns
df_central_europe[numeric_columns] = (
    df_central_europe[numeric_columns]
    .apply(pd.to_numeric, errors="coerce")
    .round(2)
)

df_central_europe[technology_columns] = (
    df_central_europe[technology_columns].fillna("n/e")
)



output_file = os.path.join(
    BASE_DIR,
    "Generation_CE.csv"
)

df_central_europe.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)


print("\n========================================")
print("              COMPLETED")
print("========================================")

print(f"\nCSV criado: {output_file}")
print(f"Número de linhas: {len(df_central_europe)}")

print("\nTecnologias incluídas:")

# for column in existing_columns:
#     print(f" - {column}")

print("\nPrimeiras linhas:")

print(
    df_central_europe.head(24).to_string(index=False)
)

###==========================================================
# Calculate the parameters H, R and D for each technology in the generation CSV.

BASE_DIR = Path(__file__).resolve().parent
SB = 1000.0  # MVA — sistem base
R_TYPICAL = 0.05
D_TYPICAL = 1.0

ZONES = {
    "IB": {
        "input": BASE_DIR / "Generation_IB.csv",
        "output": BASE_DIR / "H_R_D_Sb_IB.csv",
    },
    "CE": {
        "input": BASE_DIR / "Generation_CE.csv",
        "output": BASE_DIR / "H_R_D_Sb_CE.csv",
    },
}

# Typical values of H (in seconds) and fc (fraction of the total generation) for each production type.
PRODUCTION_DATA = {
    "Nuclear": {"H": 5.9, "fc": 0.96},
    "Fossil Brown coal/Lignite": {"H": 3.8, "fc": 0.81},
    "Fossil Peat": {"H": 3.8, "fc": 0.59},
    "Fossil Hard coal": {"H": 4.2, "fc": 0.70},
    "Fossil Gas": {"H": 4.2, "fc": 0.60},
    "Fossil Coal-derived gas": {"H": 4.2, "fc": 0.54},
    "Fossil Oil": {"H": 4.3, "fc": 0.40},
    "Fossil Oil shale": {"H": 4.3, "fc": 0.40},
    "Hydro Run-of-river": {"H": 2.7, "fc": 0.61},
    "Hydro Water Reservoir": {"H": 3.7, "fc": 0.56},
    "Hydro Pumped Storage": {"H": 3.5, "fc": 0.46},
    "Wind Onshore": {"H": 0.0, "fc": None},
    "Wind Offshore": {"H": 0.0, "fc": None},
    "Solar": {"H": 0.0, "fc": None},
    "Other renewable": {"H": 3.5, "fc": 0.50},
    "Geothermal": {"H": 3.5, "fc": 0.83},
    "Other": {"H": 3.8, "fc": 0.56},
    "Waste": {"H": 3.8, "fc": 0.28},
    "Marine": {"H": 3.8, "fc": 0.50},
    "Biomass": {"H": 3.3, "fc": 0.70},
}


def load_generation_csv(path: Path) -> pd.DataFrame:
    """Read generation CSV and normalize timestamp/technology columns."""
    if not path.exists():
        raise FileNotFoundError(
            f"Não encontrei o ficheiro: {path}\n"
            "Confirma que o CSV está na mesma pasta deste script."
        )

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]

    if "timestamp" not in df.columns:
        raise ValueError(
            f"O ficheiro {path.name} não tem uma coluna chamada 'timestamp'. "
            f"Colunas encontradas: {list(df.columns)}"
        )

    # Convert timestamps, keeping timezone information if present.
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    invalid_ts = df["timestamp"].isna()
    if invalid_ts.any():
        print(f"Aviso: {invalid_ts.sum()} linha(s) com timestamp inválido em {path.name}; serão ignoradas.")
        df = df.loc[~invalid_ts].copy()

    for tech in PRODUCTION_DATA:
        if tech in df.columns:
            df[tech] = pd.to_numeric(df[tech], errors="coerce")

    tech_columns_present = [tech for tech in PRODUCTION_DATA if tech in df.columns]
    if df["timestamp"].duplicated().any():
        print(f"Aviso: existem timestamps repetidos em {path.name}; serão agregados.")
        if tech_columns_present:
            df = df.groupby("timestamp", as_index=False)[tech_columns_present].sum(min_count=1)
        else:
            df = df[["timestamp"]].drop_duplicates()

    return df


def calculate_parameters(input_path: Path, output_path: Path, zone_name: str) -> None:
    df = load_generation_csv(input_path)
    result = pd.DataFrame({"timestamp": df["timestamp"]})

    h_columns = []
    r_columns = []
    d_columns = []

    print(f"\n--- Zona {zone_name}: {input_path.name} ---")
    print(f"Intervalos lidos: {len(df)}")

    for technology, params in PRODUCTION_DATA.items():
        if technology not in df.columns:
            print(f"Aviso: tecnologia '{technology}' não existe em {input_path.name}; será ignorada.")
            continue

        pg = pd.to_numeric(df[technology], errors="coerce")
        pg = pg.where(pg >= 0)  # negative generation values are not used in this model
        h_typical = float(params["H"])
        fc = params["fc"]

        h_name = f"H_{technology}"
        r_name = f"R_{technology}"
        d_name = f"D_{technology}"

        if fc is None:
            h = pd.Series(np.where(pg.notna(), 0.0, np.nan), index=df.index)
            r = pd.Series(np.nan, index=df.index)
            d = pd.Series(np.nan, index=df.index)
        else:
            # Sn = Pg / fc, in MW (treated as MVA for this simplified model).
            sn = pg / float(fc)
            h = h_typical * (sn / SB)
            h = h.where(pg.notna()).clip(lower=0)

            # R_Sb = R_typical * (Sb / Sn); undefined if Sn = 0.
            r = R_TYPICAL * (SB / sn)
            r = r.where((pg.notna()) & (sn > 0))
            r = r.replace([np.inf, -np.inf], np.nan)

            # D_Sb = D_typical * (Sn / Sb).
            d = D_TYPICAL * (sn / SB)
            d = d.where(pg.notna()).clip(lower=0)

        result[h_name] = h
        result[r_name] = r
        result[d_name] = d
        h_columns.append(h_name)
        r_columns.append(r_name)
        d_columns.append(d_name)

    result["H_total"] = result[h_columns].sum(axis=1, min_count=1) if h_columns else np.nan
    result["D_total"] = result[d_columns].sum(axis=1, min_count=1) if d_columns else np.nan

    if r_columns:
        r_frame = result[r_columns].where(result[r_columns] > 0)
        reciprocal_sum = (1.0 / r_frame).sum(axis=1, min_count=1)
        result["R_equivalent"] = 1.0 / reciprocal_sum
        result.loc[reciprocal_sum.isna() | (reciprocal_sum <= 0), "R_equivalent"] = np.nan
    else:
        result["R_equivalent"] = np.nan

    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M")

    numeric_cols = [c for c in result.columns if c != "timestamp"]
    result[numeric_cols] = result[numeric_cols].round(6)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Ficheiro criado: {output_path.name}")
    print("Primeiras linhas:")
    print(result.head(5).to_string(index=False))


def main() -> None:
    for zone, files in ZONES.items():
        calculate_parameters(files["input"], files["output"], zone)

if __name__ == "__main__":
    main()



### ============================================================
# Sum of H, R and D for each zone.

# Iberian Peninsula
INPUT_IB = "H_R_D_Sb_IB.csv"
OUTPUT_IB = "Sum_H_R_D_IB.csv"

# Central Europe
INPUT_CE = "H_R_D_Sb_CE.csv"
OUTPUT_CE = "Sum_H_R_D_CE.csv"


def calcular_somatorios(input_file, output_file):

    if not os.path.exists(input_file):
        print(f"ERRO: O ficheiro '{input_file}' não foi encontrado.")
        return

    df = pd.read_csv(input_file, encoding="utf-8-sig")

    required_columns = [
        "timestamp",
        "H_total",
        "R_equivalent",
        "D_total"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        print(f"ERRO: Colunas em falta: {missing}")
        return

    for col in ["H_total", "R_equivalent", "D_total"]:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("**", "", regex=False)
            .str.replace(",", ".", regex=False)
        )

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    resultado = pd.DataFrame({
        "timestamp": df["timestamp"],
        "Sum_H": df["H_total"],
        "Sum_R": df["R_equivalent"],
        "Sum_D": df["D_total"]
    })

    resultado.to_csv(
        output_file,
        index=False
    )

    print(f"Ficheiro criado: {output_file}")


calcular_somatorios(INPUT_IB, OUTPUT_IB)
calcular_somatorios(INPUT_CE, OUTPUT_CE)


###===========================================================
# For each moment

EVENTS_FILE = (
    r"C:\Users\olive\Documents\FEUP\BII\Two_Areas"
    r"\Final_Output\Lowest_Frequencies"
    r"\Malaga_lowest_frequencies.csv"
)

OUTPUT_FOLDER = (
    r"C:\Users\olive\Documents\FEUP\BII\Two_Areas"
    r"\Final_Output\Frequency_Events"
)

API_URL = "https://api.gridradar.net/query"

TOKEN = 'P7r453nKlKhWKyP1ZgEd6U1BCKHWCKBxSevvECk4W5h3G0gVdcXNaVo/VlAdSo37x5XZvp00ujM3s1Qk0FxMRs4wR45CrIUgVG5nRVEMenQF2tqEvxAmTVy82m8C4uPg'

PMUS = {
    "Malaga": "malaga",
    "Belfort-Cedex": "belfort_cedex",
    "Porto": "porto"
}

# 10 sec before and 50sec after the moment
SECONDS_BEFORE = 10
SECONDS_AFTER = 50

REQUEST_DELAY = 2



def get_freq_event(timestamp, pmu):

    start_time = timestamp - pd.Timedelta(
        seconds=SECONDS_BEFORE
    )

    end_time = timestamp + pd.Timedelta(
        seconds=SECONDS_AFTER
    )

    headers = {
        "Content-type": "application/json",
        "Authorization": "Bearer " + TOKEN
    }

    start_str = (
        start_time.tz_convert("UTC")
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )

    end_str = (
        end_time.tz_convert("UTC")
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )

    request_data = {
        "metric": "frequency",
        "pmus": pmu,
        "from": start_str,
        "to": end_str,
        "aggr": "100ms",
        "format": "json",
        "ts": "rfc3339"
    }

    response = requests.post(
        API_URL,
        json=request_data,
        headers=headers,
        timeout=60
    )

    if response.status_code != 200:
        print("Código HTTP:", response.status_code)
        print("Resposta da API:", response.text)
        print("Pedido enviado:", request_data)
        response.raise_for_status()

    result = response.json()

    if not result:
        return pd.DataFrame(
            columns=["Frequency (Hz)"],
            index=pd.DatetimeIndex(
                [],
                name="timestamp"
            )
        )

    datapoints = result[0].get("datapoints", [])

    if not datapoints:
        return pd.DataFrame(
            columns=["Frequency (Hz)"],
            index=pd.DatetimeIndex(
                [],
                name="timestamp"
            )
        )

    df = pd.DataFrame(
        datapoints,
        columns=["Frequency (Hz)", "timestamp"]
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True
    )

    df.set_index("timestamp", inplace=True)
    df.sort_index(inplace=True)

    return df

# Every moments
def main():

    if not TOKEN:
        raise ValueError(
            "A variavel GRIDRADAR_API_TOKEN nao esta definida. "
            "Define-a no PowerShell antes de executar o script."
        )

    if not os.path.isfile(EVENTS_FILE):
        raise FileNotFoundError(
            f"Nao foi encontrado o ficheiro:\n{EVENTS_FILE}"
        )

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    events = pd.read_csv(EVENTS_FILE)

    if "timestamp" not in events.columns:
        raise ValueError(
            "O CSV tem de conter uma coluna chamada 'timestamp'."
        )

    events["timestamp"] = pd.to_datetime(
        events["timestamp"],
        format="mixed",
        utc=True,
        errors="raise"
    )

    events = (
        events.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    print(f"Eventos encontrados: {len(events)}")
    print(f"Ficheiros previstos: {len(events) * len(PMUS)}")
    print(f"Pasta de destino: {OUTPUT_FOLDER}")

    for event_index, row in events.iterrows():

        event_time = row["timestamp"]
        event_number = event_index + 1

        event_folder_name = (
            f"Evento_{event_number:03d}_"
            f"{event_time.strftime('%Y%m%d_%H%M%S')}"
        )

        event_folder = os.path.join(
            OUTPUT_FOLDER,
            event_folder_name
        )

        os.makedirs(event_folder, exist_ok=True)

        start_time = event_time - pd.Timedelta(
            seconds=SECONDS_BEFORE
        )

        end_time = event_time + pd.Timedelta(
            seconds=SECONDS_AFTER
        )

        print("\n" + "=" * 60)
        print(f"Evento {event_number}/{len(events)}")
        print(f"Timestamp: {event_time}")
        print(f"Intervalo: {start_time} -> {end_time}")

        for pmu_name, pmu_id in PMUS.items():

            safe_name = pmu_name.replace("-", "_")

            output_file = os.path.join(
                event_folder,
                f"{safe_name}.csv"
            )

            try:
                df = get_freq_event(
                    event_time,
                    pmu_id
                )

                df.rename(
                    columns={"Frequency (Hz)": pmu_name},
                    inplace=True
                )

                df.to_csv(
                    output_file,
                    date_format="%Y-%m-%d %H:%M:%S.%f%z"
                )

                print(
                    f"  {pmu_name}: {len(df)} registos guardados"
                )

            except (
                requests.RequestException,
                ValueError,
                KeyError,
                IndexError
            ) as error:
                print(f"  ERRO em {pmu_name}: {error}")

            finally:
                time.sleep(REQUEST_DELAY)

    print("\nProcessamento concluido.")


if __name__ == "__main__":
    main()