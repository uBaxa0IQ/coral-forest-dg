# Данные и результаты исследования

- **selected_parameters.csv** — выбранные конфигурации для 110 пар «метод — задача». Столбец parameters содержит подбираемые параметры, fixed_parameters — фиксированные. Для обоих вариантов Era Splitting boltzmann_alpha = 0.
- **search_candidates.csv** — 24 конфигурации на каждый метод и тип задачи. Значение retained_for_full_check отмечает варианты, которые проходят полную проверку независимо от результата первого этапа.
- **data_splits.json** — размеры исходных и целевых доменов и проверочных разбиений.

## Проверка чисел главы 3

В архиве ZIP таблицы находятся в папке evidence.

- **Синтетические рисунки.** [Сводные выигрыши](../generated/study_scenario_gains.csv) содержат средние и границы индивидуальных 95%-х интервалов. [Парные выигрыши](../generated/study_paired_gains.csv) содержат по одному значению на повторение. Для проверки абсолютных AUROC и MSE в сценарии смены знака связи используйте [метрики по целевым доменам](../../results/tuned_v4/target_metrics.csv), строки с variant = tuned и scenario = spurious. В сравнении отчёта учитываются RF, HistGBDT и показанные на рисунках специализированные методы.
- **Реальная классификация.** [Сводка ACS](../../results/tuned_v4/real_summary.csv), строки с variant = tuned и столбец primary. Отсутствие якорного штрафа подтверждается параметром gamma = 1 у Anchor Boosting на обеих задачах в selected_parameters.csv.
- **Реальная регрессия.** [Сводка Beijing и Appliances](../../results/real_regression_v5/summary.csv), столбец rmse. Для проверки месячных значений Appliances в [метриках по доменам](../../results/real_regression_v5/target_metrics.csv) усредните rmse внутри каждой пары «метод — месяц» по шести комбинациям обучающей подвыборки и состояния генератора. Имена файлов ZIP — real_classification_summary.csv, real_regression_summary.csv, classification_and_synthetic_target_metrics.csv и real_regression_target_metrics.csv.
- **Сравнения с контролем.** Таблица А.5 включает все девять строк с hypothesis = mechanism из [сводки проверок](../../results/tuned_v4/hypothesis_tests.csv). Средние эффекты и скорректированные p-значения приведены в столбцах mean и p_holm. Поправка рассчитана по всем 24 строкам сводки. Для Beijing и Appliances сопоставьте строки variant = tuned и variant = control в сводке регрессии.

Исходные архивы включают [протокол оценки синтетики и ACS](../../../materials/docs/tuned_v4/preregistration.md), [протокол повторной реальной регрессии](../../../materials/docs/real_regression_v5_protocol.md), [аудит синтетики и ACS](../../results/tuned_v4/final_integrity.json) и [пересчёт метрик реальной регрессии](../../results/real_regression_v5/independent_audit.json).

В сценарии изменения шума коэффициент равен exp(0.55 × delta). При delta = 0 он равен 1. В контрольном сценарии коэффициент равен 0,7.
