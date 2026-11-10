# Coral Forest DG

НИР «Методы обучения ансамблей деревьев решений, устойчивых к сдвигу распределения табличных данных».

## Разделы проекта

- [code_nir/](code_nir/README.md) — программный проект завершённой НИР и архив экспериментов.
- [code_vkr/](code_vkr/README.md) — отдельное окружение ВКР: BDG2, обследование данных и проверенные адаптеры бустинга.
- [materials/](materials/README.md) — общие документы, литература/PDF, библиография, исходный пакет и происхождение шаблонов.
- [nir/](nir/README.md) — отчёт НИР и полный архив экспериментальных результатов.
- [vkr/](vkr/README.md) — материалы ВКР; [обследование BDG2 и первый пилот](vkr/results/bdg2_survey/index.html).

## Отчёт НИР

[Редактируемый LaTeX-проект](nir/report/README.md), [главный файл](nir/report/report.tex), [поля титульного листа](nir/report/metadata.tex).

Текущий текст находится в `nir/report/manuscript/`, сборка — [report.pdf](nir/report/report.pdf). Таблицы и условия воспроизведения сохранены рядом с отчётом. [Происхождение исходного оформления](materials/templates/provenance.json).

## Экспериментальные результаты

[Навигатор по всем материалам](nir/index.html). Серия v4 завершена: [научные выводы](nir/results/tuned_v4/results_brief.md), [PDF](nir/results/tuned_v4/research_report.pdf), [HTML/таблицы](nir/results/tuned_v4/index.html), [статистические тесты](nir/results/tuned_v4/hypothesis_tests.csv), [аудит](nir/results/tuned_v4/final_integrity.json).

Предыдущие серии сохранены отдельно: [обобщение v1/v2](nir/results/closeout/research_synthesis.md), [PDF](nir/results/closeout/research_synthesis.pdf), [аудит v1](nir/results/audit_v1/audit_report.md), [отчёт v2](nir/results/series_v2/research_report.md). Числа не подменены при реорганизации. Новые решения требуют свежего holdout; использованные target повторно независимыми не становятся.

## Запуск программного проекта

```powershell
python code_nir/bootstrap_workspace.py setup
cd code_nir
uv sync --frozen --extra research --extra test
uv run python -m pytest -q
uv run python bootstrap_workspace.py verify
```

Bootstrap создаёт только локальные совместимые представления для замороженных исторических путей. Физические документы и литература остаются в `materials/`, результаты — в `nir/results/`. [Карта переноса и проверки сохранности](materials/repository_layout/README.md).

Сборка документа из общего корня:

```powershell
./nir/report/build.ps1
```

Можно открыть [workspace](coral-forest-dg.code-workspace) в VS Code. Новая работа ведётся в `code_vkr`; команды выше относятся к архиву НИР.

## Данные и литература

Локальные raw data, модели и predictions исключены из Git. Оригинальные PDF находятся в `materials/literature/pdfs/`; в Git сохраняются [реестр](materials/literature/sources.json), [библиография](materials/literature/references.bib), адреса и hashes. Недоступные статьи не подменяются фиктивными копиями. Исходный handoff сохранён в `materials/research_input/`.
