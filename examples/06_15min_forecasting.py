"""
Example 6: 15-Minute Granularity Forecasting

Demonstrates running the full workflow at 15-minute resolution instead of
hourly. The model trains 96 sub-models per day (one per 15-min slot) rather
than the default 24.

Key differences vs. example 03:
- ResampleTransformer(freq="15min") to align everything to 15-min bins
- CalendarSource(..., freq="15min") so calendar features are at 15-min too
- ModelPipeline.run(..., freq="15min") selects the 96-period training loop

ENTSO-E publishes the DE_LU load every 15 minutes, so this example forecasts load_actual.
Day-ahead prices are 15-minute from 2025-10-01 only: add type=["price"] and prefer_15min=True to
EntsoeSource for them (before that date the hourly price is repeated over its four quarter-hours).
"""

import os

os.environ["MAX_PROCESSES"] = "2"

from pathlib import Path

from epftoolbox2.pipelines import DataPipeline, ModelPipeline
from epftoolbox2.data.sources import EntsoeSource, OpenMeteoSource, CalendarSource
from epftoolbox2.data.transformers import ResampleTransformer, LagTransformer, TimezoneTransformer
from epftoolbox2.data.validators import CoverageValidator
from epftoolbox2.information_set import InformationSet
from epftoolbox2.models import OLSModel, LassoCVModel
from epftoolbox2.evaluators import MAEEvaluator, RMSEEvaluator, rMAEEvaluator
from epftoolbox2.exporters import ExcelExporter, TerminalExporter, CsvExporter

ENTSOE_API_KEY = os.environ.get("ENTSOE_API_KEY", "YOUR_API_KEY_HERE")


def main(
    data_start="2023-01-01",
    data_end="2024-04-01",
    test_start="2024-02-01",
    test_end="2024-03-01",
    training_window=365,
    output_dir=".",
):
    output = Path(output_dir)
    data_pipeline = (
        # timezone makes data_start/data_end whole local days
        DataPipeline(timezone="Europe/Berlin")
        .add_source(EntsoeSource(country_code="DE_LU", api_key=ENTSOE_API_KEY, type=["load"]))
        .add_source(OpenMeteoSource(latitude=52.5200, longitude=13.4050, prefix="berlin"))
        .add_source(CalendarSource(country="DE", holidays="binary", weekday="onehot", daylight=True, freq="15min"))
        .add_transformer(TimezoneTransformer())
        .add_transformer(ResampleTransformer(freq="15min"))
        .add_transformer(LagTransformer(columns=["load_actual"], lags=[1, 2, 7], freq="day"))
        .add_transformer(
            LagTransformer(
                lags=range(-7, 1),
                freq="day",
                columns=[
                    "is_monday",
                    "is_tuesday",
                    "daylight_hours",
                    "is_wednesday",
                    "is_thursday",
                    "is_friday",
                    "is_saturday",
                    "is_sunday",
                    "is_holiday",
                ],
            )
        )
        .add_transformer(LagTransformer(lags=range(-1, 0), freq="day", columns=["load_forecast"]))
        .add_validator(CoverageValidator(columns=["load_actual"], min_coverage=1.0))
    )
    df = data_pipeline.run(start=data_start, end=data_end, cache=True)
    df.to_csv(output / "15min_forecasting_data.csv")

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
        lambda h: f"berlin_temperature_2m_d+{h}",
    ]

    # Forecasts are issued at 11:45, before the 12:00 CET day-ahead gate closure
    information_set = InformationSet("11:45", "Europe/Berlin").with_source_rules(
        [*data_pipeline.sources, *data_pipeline.transformers]
    )

    model_pipeline = (
        ModelPipeline(information_set=information_set)
        .add_model(OLSModel(predictors=predictors, training_window=training_window, name="OLS"))
        .add_model(LassoCVModel(predictors=predictors, training_window=training_window, cv=7, name="LassoCV"))
        .add_evaluator(MAEEvaluator())
        .add_evaluator(RMSEEvaluator())
        .add_evaluator(rMAEEvaluator(base_model="OLS"))
        .add_exporter(TerminalExporter())
        .add_exporter(ExcelExporter(output / "15min_workflow_results.xlsx"))
        .add_exporter(CsvExporter(output / "15min_workflow_results.csv"))
    )

    report = model_pipeline.run(
        data=df,
        test_start=test_start,
        test_end=test_end,
        target="load_actual",
        horizon=6,  # as far ahead as the weather forecasts go
        freq="15min",
        save_dir=output / "results_15min",
    )
    return report


if __name__ == "__main__":
    main()
