"""
Example 2: Model Pipeline Only

This example demonstrates how to use the ModelPipeline to train and evaluate
forecasting models on pre-existing data (loaded from CSV).

Run 01_data_pipeline_only.py first: it writes the "data_output.csv" this example reads.
"""

import os

os.environ["MAX_PROCESSES"] = "2"

from pathlib import Path

import pandas as pd
from epftoolbox2.pipelines import ModelPipeline
from epftoolbox2.data.sources import OpenMeteoSource
from epftoolbox2.information_set import InformationSet
from epftoolbox2.models import OLSModel, LassoCVModel
from epftoolbox2.evaluators import MAEEvaluator, RMSEEvaluator, rMAEEvaluator
from epftoolbox2.exporters import ExcelExporter, TerminalExporter, CsvExporter


def main(
    data_path="data_output.csv", test_start="2024-02-01", test_end="2024-03-01", training_window=365, output_dir="."
):
    output = Path(output_dir)
    df = pd.read_csv(data_path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Warsaw")
    print(f"Loaded {len(df)} rows")

    seasonal_indicators = [
        "is_monday_d+{horizon}",
        "is_tuesday_d+{horizon}",
        "is_wednesday_d+{horizon}",
        "is_thursday_d+{horizon}",
        "is_friday_d+{horizon}",
        "is_saturday_d+{horizon}",
        "is_sunday_d+{horizon}",
        "is_holiday_d+{horizon}",
        "daylight_hours_d+{horizon}",
    ]

    predictors = [
        *seasonal_indicators,
        "load_actual_d-1",
        "load_actual_d-7",
        "price_d-1",
        "price_d-7",
        "warsaw_temperature_2m_d+{horizon}",
    ]

    # Forecasts are issued at 11:45, before the 12:00 CET day-ahead gate closure
    weather_source = OpenMeteoSource(latitude=52.2297, longitude=21.0122, prefix="warsaw", timezone="Europe/Warsaw")
    information_set = InformationSet("11:45", "Europe/Warsaw").with_source_rules([weather_source])

    pipeline = (
        ModelPipeline(information_set=information_set)
        .add_model(
            OLSModel(
                predictors=predictors,
                training_window=training_window,
                name="OLS Baseline",
            )
        )
        .add_model(
            LassoCVModel(
                predictors=predictors,
                training_window=training_window,
                cv=7,  # 7-fold cross-validation
                name="Lasso CV",
            )
        )
        .add_evaluator(MAEEvaluator())
        .add_evaluator(RMSEEvaluator())
        .add_evaluator(rMAEEvaluator(base_model="OLS Baseline"))
        .add_exporter(TerminalExporter(["horizon"]))
        .add_exporter(ExcelExporter(output / "model_results.xlsx"))
        .add_exporter(CsvExporter(output / "model_results.csv"))
    )

    report = pipeline.run(
        data=df,
        test_start=test_start,
        test_end=test_end,
        target="price",  # Column to predict
        horizon=6,  # as far ahead as the weather forecasts go
        save_dir=output / "results",  # Directory to save intermediate results
    )

    print("\n=== Summary ===")
    print(report.summary())

    print("\n=== Results by Hour ===")
    print(report.by_hour())
    return report


if __name__ == "__main__":
    main()
