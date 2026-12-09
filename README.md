# Frequency Stability Analysis and Bayesian Parameter Estimation

## Overview

This repository contains the computational tools and models developed within the scope of a research project at **INESC TEC – Centre for Power and Energy Systems**.

The work focuses on the analysis of power system frequency stability, using real frequency measurements and dynamic modelling to investigate the response of interconnected power systems to disturbances.

The main objective is to develop and compare different approaches for estimating the parameters of a two-area power system model, considering both deterministic and Bayesian inference methods.

The study considers two interconnected areas:

- **Iberian Peninsula (IB)**
- **Central Europe (CE)**

Real frequency measurements are used to identify relevant frequency events, characterize system operating conditions and evaluate the performance of the dynamic models.

## Repository Structure

```text
.
├── Gridradar_API.py
├── Frequency_Event_Analysis.py
├── Two_Areas_IB_CE.jl
│
└── Bayesian_inference/
    ├── Train_tes.py
    ├── Bayesian_Two_Areas_IB_CE.jl
    ├── Bayesian_Two_Areas_IB_CE_freq.jl
    └── LSQ_Two_Areas_IB_CE.jl
│
└── README.md
```

## 1. Frequency Data Collection and Event Detection

### `Gridradar_API.py`

Retrieves real-time-resolution frequency measurements from the Gridradar API for selected PMU locations.

Main functionalities:
- Retrieve frequency measurements for the selected time period.
- Process measurements with a sampling interval of 100 ms.
- Apply a 300 ms moving average.
- Detect frequency deviations exceeding the defined threshold.
- Export frequency measurements and detected events to CSV files.

The analysis considers the following locations:
- Porto – Iberian Peninsula.
- Málaga – Iberian Peninsula.
- Belfort – Central Europe.

### `Frequency_Event_Analysis.py`

Processes the collected frequency measurements and identifies relevant low-frequency events.

Main functionalities:
- Identify the lowest frequency events in Porto and Málaga.
- Match measurements using their timestamps.
- Select events satisfying the defined frequency criteria.
- Retrieve generation data from ENTSO-E.
- Separate generation data into the Iberian Peninsula and Central Europe.
- Calculate the aggregated system parameters:
  - Inertia (\(H\))
  - Droop (\(R\))
  - Damping (\(D\))

The resulting parameters are used as inputs for the dynamic modelling stage.

## 2. Two-Area Dynamic Modelling

### `Two_Areas_IB_CE.jl`

Implements a dynamic model of an interconnected two-area power system, representing the Iberian Peninsula and Central Europe.

The model is based on the Swing Equation and includes the frequency response of both areas following a disturbance.

Main functionalities:
- Load the aggregated \(H\), \(R\) and \(D\) parameters for each area.
- Simulate the dynamic frequency response of the two-area system.
- Process selected frequency events.
- Compare simulated frequency responses with real PMU measurements.
- Generate plots and CSV files containing the simulated and measured frequency deviations.

This model provides the deterministic reference for the subsequent parameter estimation methods.

## 3. Parameter Estimation Methods

The `Bayesian_inference/` directory contains the implementations developed to estimate the parameters of the two-area dynamic model.

### `Train_tes.py`

Python script associated with the preparation of training and testing data for the parameter estimation workflow.

### `Bayesian_Two_Areas_IB_CE.jl`

Implements Bayesian inference for the two-area dynamic model.

The approach uses Bayesian parameter estimation to infer unknown system parameters from observed frequency measurements, providing posterior distributions rather than single deterministic estimates.

### `Bayesian_Two_Areas_IB_CE_freq.jl`

Bayesian inference implementation using frequency-based initial conditions for the two-area model.

This version investigates the impact of the initial frequency deviations on the parameter estimation process.

### `LSQ_Two_Areas_IB_CE.jl`

Implements a Least Squares (LSQ) optimization approach for the two-area dynamic model.

The method estimates the unknown parameters by minimizing the sum of squared differences between the modelled and observed frequency responses.

This provides a deterministic reference for comparison with the Bayesian inference results.

## 4. General Workflow

The repository follows the workflow below:

1. **Frequency Data Collection** – Retrieve frequency measurements from Gridradar.
2. **Event Detection** – Identify relevant frequency disturbances from PMU measurements.
3. **Generation Data Analysis** – Retrieve generation data and calculate aggregated \(H\), \(R\) and \(D\) parameters.
4. **Dynamic Modelling** – Simulate the frequency response of the interconnected two-area system.
5. **Parameter Estimation** – Estimate unknown model parameters using Bayesian inference and Least Squares.
6. **Model Evaluation** – Compare simulated and observed frequency responses and evaluate the estimation results.

## 5. Technologies and Tools

The project uses the following programming languages and tools:

- **Python** – Data collection, processing and event analysis.
- **Julia** – Dynamic system modelling, numerical simulation and parameter estimation.
- **DifferentialEquations.jl** – Numerical solution of differential equations.
- **Turing.jl** – Bayesian inference and probabilistic modelling.
- **MATLAB** – Additional numerical analysis and data visualization, where applicable.
- **Gridradar API** – Real power system frequency measurements.
- **ENTSO-E Transparency Platform** – Generation data.

## 6. Scope of the Work

The work aims to investigate the use of dynamic models and parameter estimation techniques for frequency stability analysis in interconnected power systems.

Particular attention is given to:

- Frequency response following power system disturbances.
- The influence of system inertia and damping.
- Dynamic modelling of interconnected areas.
- Uncertainty quantification through Bayesian inference.
- Comparison between Bayesian inference and deterministic optimization methods.
- Evaluation of model accuracy using real frequency measurements.

---

**Research Project – INESC TEC**  
Centre for Power and Energy Systems

## Status
Work in progress.
