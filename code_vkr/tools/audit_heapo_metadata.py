"""Inspect the original HEAPO metadata without scanning target time series."""
from pathlib import Path
from hashlib import sha256
import json
import zipfile
import pandas as pd


def main():
    workspace = Path(__file__).resolve().parents[1]
    root = workspace / "data/heapo_original"
    archive = root / "heapo_data.zip"
    receipt = json.loads(archive.with_suffix(".zip.download.json").read_text())
    actual = sha256(archive.read_bytes()).hexdigest()
    if actual != receipt["sha256"]:
        raise ValueError("Downloaded archive changed")
    report = workspace.parent / "vkr/results/research_reset_v1/heapo_metadata"
    report.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        def read(relative):
            return pd.read_csv(z.open("heapo_data/" + relative), sep=";")
        homes = read("meta_data/households.csv")
        static = read("meta_data/meta_data.csv")
        overview = read("smart_meter_data/overview/smart_meter_data_15min_overview.csv")
        variables = read("meta_data/meta_data_variables.csv")
        weather = read("weather_data/overview/weather_variables.csv")
    cohort = homes.merge(static, on="Household_ID", how="left", validate="one_to_one").merge(
        overview, on="Household_ID", how="left", validate="one_to_one")
    # No false/unknown equivalence: retain only explicitly documented False/True.
    candidate = cohort[cohort.Installation_HasPVSystem.eq(False)
                       & cohort.SMD_15min_MeasurementsAvailable_Total.eq(True)].copy()
    # One file was opened previously to inspect its schema: disclose and reserve it out.
    candidate = candidate[candidate.Household_ID != 100101]
    variables.to_csv(report / "original_static_fields.csv", index=False)
    weather.to_csv(report / "original_weather_fields.csv", index=False)
    candidate.to_csv(report / "candidate_metadata.csv", index=False)
    counts = []
    for column in ("Weather_ID", "Survey_Building_Type", "Survey_HeatPump_Installation_Type"):
        for value, n in candidate[column].fillna("[missing]").value_counts().items():
            counts.append(dict(field=column, value=value, buildings=int(n)))
    pd.DataFrame(counts).to_csv(report / "candidate_groups.csv", index=False)
    facts = dict(publisher_record="https://zenodo.org/records/15056919", archive_sha256=actual,
                 households=len(homes), original_static_rows=len(static), quarter_hour_overview_rows=len(overview),
                 verified_no_pv_with_total=len(candidate),
                 candidate_control_no_pv_with_total=int(candidate.Group.eq("control").sum()),
                 no_pv_previsit_overview_days_at_least_365=int(candidate.SMD_15min_TimeAvailable_DaysBeforeVisit.ge(365).sum()),
                 time_series_scanned=0,
                 earlier_schema_inspection_excluded_household=100101,
                 limitation="Metadata eligibility only: does not establish 95% hourly completeness or freeze a final cohort.")
    (report / "provenance.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    lines = ["# HEAPO: исходные метаданные", "", "Проверен оригинальный архив Zenodo и его контрольная сумма; сторонние угаданные характеристики не используются. Новых обучений и полного просмотра рядов нет.", "",
             f"- Домохозяйств: {len(homes)}; строк исходных анкет: {len(static)}; рядов в 15-минутном обзоре: {len(overview)}.",
             f"- Без PV с заявленным полным каналом энергии: {len(candidate)} домов. Однако среди них {facts['candidate_control_no_pv_with_total']} домов control: подтверждённое отсутствие PV имеется только в treatment. Простой фильтр control + no-PV даёт пустую когорту; неизвестное наличие PV нельзя заменять False.",
             f"- Возможная проверка до вмешательства: {facts['no_pv_previsit_overview_days_at_least_365']} домов имеют не менее 365 дней до визита по обзорной таблице. Требуются точная дата первого визита и проверка полноты именно до него; окончательная когорта ещё не выбрана.",
             "- Дом 100101 исключён из будущей подтверждающей когорты: один его файл уже открывался для просмотра схемы.",
             "- Это фильтр по метаданным, а не подтверждение 95% полноты часов. Полнота, повторы, единицы и границы интервалов требуют отдельной проверки по заранее заданным правилам.",
             "- Канал `kWh_received_Total` — энергия, полученная из сети; при PV он не эквивалентен полному потреблению симуляции. Часовые суммы допустимы после проверки определения меток интервалов.",
             "- Исходные времена UTC; календарь местного времени требует Europe/Zurich и явной обработки переходов DST. Нельзя молча убрать timezone.",
             "- Метаданные анкет заявлены жильцами, не все поля инструментально измерены. Посещения и treatment/control не принимаются автоматически за стационарные домены.",
             "- Погода: температура/точка росы °C, влажность %, ветер м/с, давление гПа. В прогнозе допустимы лишь наблюдения до выдачи, без суточных итогов будущего дня или двусторонней интерполяции через момент выдачи.", "",
             "[Данные](https://zenodo.org/records/15056919) · [Публикация](https://arxiv.org/abs/2503.16993) · [Группы кандидатов](candidate_groups.csv) · [Поля анкет](original_static_fields.csv) · [Погодные единицы](original_weather_fields.csv)"]
    (report / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(facts, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
