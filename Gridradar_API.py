'''
1. Gridradar_API.py — Frequency Data Collection and Processing

This file, developed based on the code provided by Rui Sousa (INESC TEC), is responsible for retrieving power grid frequency data for a defined period.
- Apply a 300 ms moving average, with sampling every 100 ms.
- Identify frequency values below 49.95 Hz.
- Save the data to CSV files, including timestamps and frequency values
'''


import requests
import json
import pandas as pd
import time


# Format: YYYY-MM-DD HH:MM
START_DATETIME = '2026-01-01 00:00'
END_DATETIME = '2026-08-31 23:59'


#Get the frequency
def get_freq(day, pmu, h0, h1):

    dataframes = []

    for hour in range(h0, h1):

        token = 'P7r453nKlKhWKyP1ZgEd6U1BCKHWCKBxSevvECk4W5h3G0gVdcXNaVo/VlAdSo37x5XZvp00ujM3s1Qk0FxMRs4wR45CrIUgVG5nRVEMenQF2tqEvxAmTVy82m8C4uPg'
        url = 'https://api.gridradar.net/query'

        headers = {
            'Content-type': 'application/json',
            'Authorization': 'Bearer ' + token
        }

        request = {
            "metric": "frequency",
            "pmus": pmu,
            "from": f"{day}T{hour:02d}:00:00.4Z",
            "to": f"{day}T{hour:02d}:59:59.4Z",
            "aggr": "100ms",
            "format": "json",
            "ts": "rfc3339"
        }

        response = requests.post(
            url,
            data=json.dumps(request),
            headers=headers
        )

        time.sleep(2)

        try:
            result_dict = json.loads(response.content)
            datapoints = result_dict[0].get('datapoints', [])

            if not datapoints:
                raise ValueError("Empty datapoints")

            df = pd.DataFrame(
                datapoints,
                columns=['Frequency (Hz)', 'timestamp']
            )

            df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
            df.set_index('timestamp', inplace=True)

        except (KeyError, IndexError, ValueError, json.JSONDecodeError):

            start_time = pd.to_datetime(
                f"{day}T{hour:02d}:00:00Z"
            )

            end_time = pd.to_datetime(
                f"{day}T{hour:02d}:59:59.9Z"
            )

            idx = pd.date_range(
                start=start_time,
                end=end_time,
                freq='100ms'
            )

            df = pd.DataFrame(index=idx)
            df['Frequency (Hz)'] = float('nan')

        dataframes.append(df)

    if not dataframes:
        return pd.DataFrame(columns=['Frequency (Hz)'])

    merged_df = pd.concat(dataframes)
    merged_df = merged_df[~merged_df.index.duplicated(keep='first')]
    merged_df.sort_index(inplace=True)

    return merged_df

NOMINAL_FREQUENCY = 50.0

# Detection threshold
THRESHOLD = 0.05

# 300 ms = 3 samples of 100 ms
WINDOW = 3


# DETECT EVENTS

def detect_events(df):

    df = df.copy()

    # 1. Calculate deviation relative to 50 Hz
    df['Delta_f'] = (
        df['Frequency (Hz)'] - NOMINAL_FREQUENCY
    )

    # 2. Moving average of 300 ms
    df['Moving_Average'] = (
        df['Delta_f']
        .rolling(
            window=WINDOW,
            min_periods=WINDOW
        )
        .mean()
    )

    df['Event'] = (
        df['Moving_Average'].abs() >= THRESHOLD
    )

    df['New_Event'] = (
        df['Event'] &
        ~df['Event'].shift(1, fill_value=False)
    )

    events = df[df['New_Event']].copy()

    events = events[['Frequency (Hz)']]

    return events

def process_day(day, pmu):

    df = get_freq(
        day,
        pmu,
        0,
        24
    )

    events = detect_events(df)

    return events

def process_year(pmu, name):

    start_dt = pd.Timestamp(START_DATETIME, tz='UTC')
    end_dt = pd.Timestamp(END_DATETIME, tz='UTC')

    if start_dt > end_dt:
        raise ValueError(
            "START_DATETIME tem de ser anterior a END_DATETIME."
        )

    days = pd.date_range(
        start=start_dt.normalize(),
        end=end_dt.normalize(),
        freq='D'
    )

    all_events = []

    for i, day in enumerate(days):

        day_string = day.strftime('%Y-%m-%d')

        print(
            f'{name}: a processar {day_string} '
            f'({i + 1}/{len(days)})'
        )

        events = process_day(
            day_string,
            pmu
        )

        all_events.append(events)

    if not all_events:
        return pd.DataFrame(columns=['Frequency (Hz)'])

    events_df = pd.concat(all_events)

    events_df = events_df.loc[
        (events_df.index >= start_dt) &
        (events_df.index <= end_dt)
    ]

    return events_df


# MÁLAGA

sp_events = process_year(
    'malaga',
    'Malaga'
)

sp_events = sp_events.rename(
    columns={'Frequency (Hz)': 'Malaga'}
)

sp_events.to_csv(
    'Malaga_2026_events.csv',
    index_label='timestamp',
    date_format='%Y-%m-%d %H:%M:%S.%f'
)


# BELFORT

fr_events = process_year(
    'belfort_cedex',
    'Belfort'
)

fr_events = fr_events.rename(
    columns={'Frequency (Hz)': 'Belfort'}
)

fr_events.to_csv(
    'Belfort_2026_events.csv',
    index_label='timestamp',
    date_format='%Y-%m-%d %H:%M:%S.%f'
)


# PORTO

pt_events = process_year(
    'porto',
    'Porto'
)

pt_events = pt_events.rename(
    columns={'Frequency (Hz)': 'Porto'}
)

pt_events.to_csv(
    'Porto_2026_events.csv',
    index_label='timestamp',
    date_format='%Y-%m-%d %H:%M:%S.%f'
)


print('\n============================================')
print('PROCESSAMENTO TERMINADO')
print('============================================')
print('Malaga  -> Malaga_2026_events.csv')
print('Belfort -> Belfort_2026_events.csv')
print('Porto   -> Porto_2026_events.csv')
print(f'Início: {START_DATETIME}')
print(f'Fim:    {END_DATETIME}')