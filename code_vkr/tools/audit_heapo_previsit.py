"""Quality audit of a fixed pre-intervention window; no models or error selection."""
from pathlib import Path
from hashlib import sha256
import json
import zipfile
import numpy as np
import pandas as pd


def main():
    workspace = Path(__file__).resolve().parents[1]
    archive = workspace / "data/heapo_original/heapo_data.zip"
    report = workspace.parent / "vkr/results/research_reset_v1/heapo_metadata"
    candidates = pd.read_csv(report / "candidate_metadata.csv")
    rows = []
    with zipfile.ZipFile(archive) as z:
        protocols = pd.read_csv(z.open("heapo_data/reports/protocols.csv"), sep=";")
        protocols = protocols.dropna(subset=["Household_ID", "Visit_Date"])
        protocols["visit"] = pd.to_datetime(protocols.Visit_Date, utc=True, errors="raise")
        first_visits = protocols.groupby("Household_ID").visit.min()
        for i, home in enumerate(candidates.to_dict("records"), 1):
            hid = int(home["Household_ID"])
            visit = first_visits.get(hid)
            if visit is None:
                rows.append(dict(household_id=hid, eligible=False, reason="no_mapped_first_visit"))
                continue
            # A two-day gap avoids uncertain within-day intervention timing.
            end = visit - pd.Timedelta(days=2)
            start = end - pd.Timedelta(days=365)
            d = pd.read_csv(z.open(f"heapo_data/smart_meter_data/15min/{hid}.csv"), sep=";",
                            usecols=["Timestamp", "kWh_received_Total"])
            timestamps = pd.to_datetime(d.Timestamp, utc=True, errors="raise")
            d.index = pd.DatetimeIndex(timestamps)
            d = d.loc[(d.index >= start) & (d.index < end)]
            duplicated = int(d.index.duplicated().sum())
            expected = pd.date_range(start, end, freq="15min", inclusive="left")
            off_grid = int((~d.index.isin(expected)).sum())
            values = pd.to_numeric(d.kWh_received_Total, errors="raise")
            negatives = int((values < 0).sum())
            valid = values.where(np.isfinite(values) & (values >= 0))
            if duplicated:
                completeness = np.nan
                complete_hours = 0
            else:
                aligned = valid.reindex(expected)
                completeness = float(aligned.notna().mean())
                # This counts availability, without assuming interval-start/end energy labels.
                complete_hours = int(aligned.notna().to_numpy().reshape(-1, 4).all(axis=1).sum())
            eligible = bool(duplicated == 0 and off_grid == 0 and completeness >= .95)
            rows.append(dict(household_id=hid, weather_id=home["Weather_ID"],
                             heat_pump_type=home["Survey_HeatPump_Installation_Type"],
                             first_visit=visit.isoformat(), window_start=start.isoformat(), window_end=end.isoformat(),
                             expected_quarters=len(expected), valid_fraction=completeness, complete_hours=complete_hours,
                             duplicate_timestamps=duplicated, off_grid=off_grid, negatives=negatives,
                             zero_fraction_observed=float(values.eq(0).mean()) if len(values) else np.nan,
                             eligible=eligible, reason="fixed_previsit_365_days"))
            if i % 25 == 0:
                print(f"Audited previsit availability {i}/{len(candidates)}", flush=True)
    frame = pd.DataFrame(rows)
    frame["quarter_eligible"] = frame["eligible"]
    frame["eligible"] = frame.eligible & frame.complete_hours.ge(.95 * 8760)
    frame.to_csv(report / "previsit_quality.csv", index=False)
    facts = dict(candidate_homes=len(candidates), eligible_at_95pct_quarters=int(frame.quarter_eligible.sum()),
                 eligible_at_95pct_complete_hours=int(frame.eligible.sum()),
                 rule="365 UTC days ending two days before earliest mapped visit; >=95% finite nonnegative quarters and >=95% complete hours; no duplicates/off-grid timestamps",
                 source_archive_sha256=sha256(archive.read_bytes()).hexdigest(),
                 model_fits=0, forecast_errors_examined=False,
                 limitations="Availability audit only; timestamp interval meaning, PV metadata timing, weather alignment and measurement faults still require verification.")
    (report / "previsit_provenance.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    lines = ["# HEAPO: наличие показаний до вмешательства", "",
             f"Проверено домов с подтверждённым отсутствием PV и общим каналом энергии: {len(candidates)}. По правилу не менее 95% полных часов подходят: {facts['eligible_at_95pct_complete_hours']}.", "",
             "Окно для каждого дома — 365 UTC-дней, заканчивающихся за двое суток до первого сопоставленного визита. Берутся только конечные неотрицательные показания; повторы/выход за сетку исключают дом. Отсутствующие показания не заполняются. Полный час содержит все четыре показания. Правило не использует ошибки моделей, обучений нет.", "",
             "Это проверка доступности, не окончательная гарантия качества. Нужно подтвердить смысл временной метки интервала, время актуальности сведений PV, сопоставление погоды и отсутствие приборных артефактов. Анкетные сведения, собранные позже проверяемого периода, нельзя автоматически считать известными исторически: для строгого прогноза оставить только доказуемо доступные входы.", "",
             "Различные даты окон могут смешивать смену приборов/погодных лет с междоменным переносом. Перед подтверждающим тестом фиксируются общие правила времени и общий набор входов. Эти дома ещё не использовались для оценки метода.", "",
             "[Проверки по домам](previsit_quality.csv) · [Правило и источник](previsit_provenance.json) · [Общий аудит](findings.md)"]
    (report / "previsit_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
