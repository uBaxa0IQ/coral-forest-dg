"""Create missing empty NIR sections without restoring previous manuscript text."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'nir/report'

SECTIONS = {'abstract.tex': '\\chapter*{РЕФЕРАТ}\n\n\\addcontentsline{toc}{chapter}{РЕФЕРАТ}\n',
 'conclusion.tex': '\\chapter*{ЗАКЛЮЧЕНИЕ}\n\n\\addcontentsline{toc}{chapter}{ЗАКЛЮЧЕНИЕ}\n',
 'experiment.tex': '\\chapter{Исследование устойчивости методов}\n'
                   '\n'
                   '\\section{Постановка исследования}\n'
                   '\n'
                   '\\section{Результаты и их интерпретация}\n',
 'introduction.tex': '\\chapter*{ВВЕДЕНИЕ}\n\n\\addcontentsline{toc}{chapter}{ВВЕДЕНИЕ}\n',
 'methods.tex': '\\chapter{Обзор и сравнительный анализ методов}\n'
                '\n'
                '\\section{Уровни введения устойчивости}\n'
                '\n'
                '\\section{Методы случайного леса}\n'
                '\n'
                '\\section{Методы градиентного бустинга}\n'
                '\n'
                '\\section{Классификация и сравнительный анализ методов}\n',
 'problem.tex': '\\chapter{Обучение при сдвиге распределения данных}\n'
                '\n'
                '\\section{Обучение и оценка на разных доменах}\n'
                '\n'
                '\\section{Виды сдвига распределения}\n'
                '\n'
                '\\section{Основные постановки задачи обучения}\n'
                '\n'
                '\\section{Ансамбли деревьев решений}\n',
 'references.tex': '\\chapter*{СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ}\n'
                   '\\addcontentsline{toc}{chapter}{СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ}\n'}

REPORT_SOURCE = '% Typesetting source: coursework report; chapter structure: NIR sample.\n\\input{preambula}\n\\usepackage{longtable,booktabs}\n\\input{metadata}\n\\hypersetup{hidelinks,pdftitle={Методы обучения ансамблей деревьев решений, устойчивых к сдвигу распределения табличных данных},pdfauthor={Журавлев Иван Дмитриевич}}\n\\setcounter{tocdepth}{1}\n\\setcounter{secnumdepth}{1}\n\\emergencystretch=1em\n\\newcommand{\\src}[1]{~\\cite{#1}}\n\\addto\\captionsrussian{\\renewcommand{\\bibname}{СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ}}\n\\begin{document}\n\\includepdf[pages=1,pagecommand={\\thispagestyle{empty}}]{title-page.pdf}\n\\setcounter{page}{2}\n\\include{manuscript/abstract}\n\\clearpage\n\\begin{center}\\LARGE\\bfseries\\MakeUppercase{СОДЕРЖАНИЕ}\\end{center}\n\\vspace*{-31mm}\n\\begingroup\\let\\contentsname\\relax\\tableofcontents\\endgroup\n\\include{manuscript/introduction}\n\\include{manuscript/problem}\n\\include{manuscript/methods}\n\\include{manuscript/experiment}\n\\include{manuscript/conclusion}\n\\include{manuscript/references}\n\\end{document}\n'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true',
                        help='Replace the main file and sections with the empty structure.')
    args = parser.parse_args()
    for name in ['metadata.tex', 'title-page.docx', 'title-page.pdf']:
        if not (REPORT / name).is_file():
            parser.error(f'Restore the preserved title asset first: {REPORT / name}')
    preamble = REPORT / 'preambula.tex'
    if not preamble.exists():
        preamble.write_bytes((ROOT / 'materials/templates/coursework/preambula.original.tex').read_bytes())
    files = {'report.tex': REPORT_SOURCE}
    files.update({f'manuscript/{name}': text for name, text in SECTIONS.items()})
    for name, text in files.items():
        path = REPORT / name
        if path.exists() and not args.overwrite:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8', newline='\n')
        print(path.relative_to(ROOT))


if __name__ == '__main__':
    main()
