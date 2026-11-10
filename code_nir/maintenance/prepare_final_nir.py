"""Prepare deterministic manuscript tables and a frozen evidence index."""
from pathlib import Path
import csv
import hashlib
import json
import re
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'nir/report'
GENERATED = REPORT / 'generated'
GENERATED.mkdir(exist_ok=True)

def rows(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

tests = rows('nir/results/tuned_v4/hypothesis_tests.csv')
real = rows('nir/results/tuned_v4/real_summary.csv')
assert len(tests) == 24 and all(r['status'] == 'complete' for r in tests)
sig = [r for r in tests if float(r['p_holm']) < .05]
assert len(sig) == 15
hpo = [r for r in sig if r['hypothesis'] == 'HPO' and float(r['mean']) > 0]
assert len(hpo) == 11
lookup = {(r['hypothesis'], r['task'], r['method']): r for r in tests}
rl = {(r['context'],r['method'],r['variant']): float(r['primary']) for r in real}

def num(value, places=6):
    return f'{float(value):.{places}f}'.replace('.', '{,}')

numbers = {
    'FinalJobs': 272, 'PrimaryTests': 24, 'SignificantTests': len(sig),
    'HpoPositive': len(hpo), 'SourceCount': len(re.findall(r'\\bibitem\{', (REPORT/'manuscript/references.tex').read_text(encoding='utf-8'))),
    'IncomeBest': num(rl['acs_income','hist_gbdt','tuned']),
    'CoverageBest': num(rl['acs_public_coverage','hist_gbdt','tuned']),
    'MetaEffect': num(lookup['mechanism','classification','meta']['mean']),
    'EraEffect': num(lookup['mechanism','regression','era']['mean']),
}
(GENERATED/'numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+str(v)+'}' for k,v in numbers.items())+'\n',encoding='utf-8')

lines = [r'\begin{table}[htbp]',r'\caption{Качество настроенных моделей и вклад механизмов}',r'\label{tab:results}',r'\centering\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.15}',r'\begin{tabularx}{\textwidth}{|X|r|r|r|}',r'\hline',r'\multicolumn{4}{|l|}{Новые штаты ACS: средний AUROC, выше --- лучше}\\\hline',r'Модель & Income & \multicolumn{2}{c|}{PublicCoverage}\\\hline']
names = {'rf':'RF','extra_trees':'ExtraTrees','hist_gbdt':'HistGBDT','irf':'IRF','crf':'CRF','meta':'Meta','anchor':'Anchor','maxrm':'MaxRM','era':'Era','directional_era':'Directional Era'}
for m in ['rf','extra_trees','hist_gbdt','irf','crf','meta','anchor']:
    lines.append(names[m]+' & '+num(rl['acs_income',m,'tuned'])+' & '+r'\multicolumn{2}{c|}{'+num(rl['acs_public_coverage',m,'tuned'])+r'}\\\hline')
lines += [r'\multicolumn{4}{|l|}{Синтетика: средний эффект и поправка Холма для механизма}\\\hline',r'Метод и задача & Настройка & Механизм & $p_{\mathrm{Holm}}$\\\hline']
for task,method in [('classification',m) for m in ['irf','crf','meta','anchor']]+[('regression',m) for m in ['irf','maxrm','era','directional_era','anchor']]:
    mech=lookup['mechanism',task,method]
    h=lookup['HPO',task,method]
    label=names[method]+(' (К)' if task=='classification' else ' (Р)')
    if float(mech['p_holm'])<.05: label=r'\textbf{'+label+'}'
    lines.append(label+' & '+num(h['mean'])+' & '+num(mech['mean'])+' & '+num(mech['p_holm'])+r'\\\hline')
lines += [r'\end{tabularx}',r'\par\vspace{2mm}\begin{minipage}{\textwidth}\footnotesize К --- классификация, Р --- регрессия. Настройка: разность с ограниченным исходным поиском; механизм: разность с собственным контролем. Для К приведена разность AUROC, для Р --- снижение MSE, делённое на дисперсию исходного отклика. Реальные средние описательные. Для синтетики $n=10$ независимых генераций; одна семья из 24 тестов. Жирным отмечены значимые контрасты механизмов. Источник: таблицы результатов углублённой серии~\cite{v4results}.\end{minipage}',r'\end{table}']
(GENERATED/'comparison_table.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')

image_dir=REPORT/'images'
image_dir.mkdir(exist_ok=True)
doc=pymupdf.open('E:/CW/report/title.pdf')
xref=doc[0].get_images()[0][0]
img=doc.extract_image(xref)
(image_dir/'bmstu-emblem.png').write_bytes(img['image'])

evidence=[
 'materials/docs/tuned_v4/preregistration.md',
 'materials/docs/series_v2/preregistration.md',
 'materials/docs/series_v2/mathematical_appendix.md',
 'materials/docs/methods/irf.md','materials/docs/methods/crf.md',
 'materials/docs/methods/meta_forests_math.md','materials/docs/methods/maxrm_rf.md',
 'materials/docs/methods/era_and_anchor.md',
 'nir/results/closeout/research_synthesis.md',
 'nir/results/closeout/tables/primary_tests.csv',
 'nir/results/closeout/tables/real_results_v1.csv',
 'nir/results/closeout/tables/real_results_v2.csv',
 'nir/results/tuned_v4/hypothesis_tests.csv',
 'nir/results/tuned_v4/real_summary.csv',
 'nir/results/tuned_v4/scenario_summary.csv',
 'nir/results/tuned_v4/replica_contrasts.csv',
 'nir/results/tuned_v4/final_integrity.json',
]
for n in ['irf','crf','meta_forests','maxrm_rf','era_splitting','anchor_boosting']:
    evidence.append('materials/literature/pdfs/'+n+'.pdf')
manifest={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in evidence}
(GENERATED/'manuscript_evidence.json').write_text(json.dumps({'inputs':manifest,'primary_tests':24,'significant_hpo':11,'significant_mechanisms_positive':2,'significant_mechanisms_negative':2,'selected_table_units':'classification AUROC difference; regression source-normalized MSE reduction','source_data_changed':False},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Generated numerical macros, comparison table, emblem and evidence hashes.')
