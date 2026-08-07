# EV Battery State of Health (SoH) Prediction

An end-to-end machine learning and deep learning framework for estimating Lithium-ion battery State of Health (SoH) and degradation patterns, built entirely on the NASA Battery Aging Dataset.

## Project Overview

Accurate State of Health (SoH) estimation is critical for Electric Vehicle (EV) reliability, safety, and battery management systems (BMS). This project provides a robust data science pipeline that processes raw NASA multi-sine telemetry logs, extracts meaningful electrochemical features, and benchmarks traditional machine learning against deep learning sequence models.

## Data Engineering & Feature Selection

- **Large-Scale Ingestion:** Parses and structures thousands of raw CSV files from NASA's Prognostics Center of Excellence containing multi-cycle charge and discharge telemetry.
- **Leakage Prevention:** Engineered with strict temporal and operational validation boundaries to ensure models generalize to unseen battery cells without data leakage.
- **Physical Ground Truth (`True_SoH`):** Target variables are anchored directly to physical discharge durations, aligning with real-world EV battery degradation standards.

## Model Architecture & Benchmarks

The pipeline compares an ensemble tree-based baseline with a temporal recurrent neural network designed for sequential degradation tracking.

| Model Architecture | Input Strategy | RMSE | R² Score |
| :--- | :--- | :--- | :--- |
| **Random Forest Regressor (Baseline)** | Scaled Tabular Features | **0.0202** | **0.9934** |
| **LSTM Neural Network (Deep Learning)** | Sliding Windows (time_steps = 10) | **0.0763** | **0.9065** |

## Repository Structure

```text
ev-battery-soh-prediction/
│
├── data/                    # Processed datasets and intermediate artifacts
├── models/                  # Serialized model weights and checkpoints
├── notebooks/               # Exploratory Data Analysis & experimentation
└── src/                     # Core pipeline source code (parsing, features, training)
