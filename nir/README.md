# Материалы НИР

- [Текущий отчёт LaTeX](report/README.md) и [собранный PDF](report/report.pdf).
- [Отчёт для электронной сдачи](release/report.pdf), [презентация](release/slides.pdf) и [исходник презентации](slides/review-v3.pptx).
- [Печатная версия отчёта](report/report-print.pdf) с презентацией в приложении А и методикой в приложении Б. Для повторной сборки используйте `./nir/report/build.ps1 -Print`.
- [Данные для проверки результатов](report/reproducibility/README.md) и [архив с отчётом](report/report_with_reproducibility.zip).
- [Навигатор](index.html) и [архив исследований](results/README.md).
- [Программный проект](../code_nir/README.md), [протоколы](../materials/docs/README.md) и [библиотека источников](../materials/literature/README.md).

Кафедральные файлы в `nir/release/` можно проверить командой `make -f iu7-nir.mk`. Отчёт собирается pdfLaTeX. Для презентации используется готовый экспорт из PowerPoint.
