"""Validate manuscript references, source hashes, statistics and rendered PDF."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import re
import statistics
import pymupdf

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'nir/report'

def rows(rel):
    with (ROOT/rel).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    refs=(REPORT/'manuscript/references.tex').read_text(encoding='utf-8')
    keys=re.findall(r'\\bibitem\{([^}]+)\}',refs)
    assert len(keys)==len(set(keys))
    citations=set()
    paragraphs=[]
    for name in ['abstract','introduction','problem','methods','experiment','discussion','conclusion']:
        text=(REPORT/f'manuscript/{name}.tex').read_text(encoding='utf-8')
        for block in re.split(r'\n\s*\n',text):
            cites=re.findall(r'\\(?:src|cite)(?:\[[^]]*\])?\{([^}]+)\}',block)
            cites=sorted({x.strip() for group in cites for x in group.split(',')})
            citations.update(cites)
            if cites:
                paragraphs.append({'section':name,'text':block,'sources':cites})
    citations.update(re.findall(r'\\cite\{([^}]+)\}',(REPORT/'generated/comparison_table.tex').read_text(encoding='utf-8')))
    assert citations<=set(keys),citations-set(keys)
    assert set(keys)<=citations,set(keys)-citations
    manifest=json.loads((REPORT/'generated/manuscript_evidence.json').read_text(encoding='utf-8'))
    for path,digest in manifest['inputs'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path

    published=rows('nir/results/tuned_v4/hypothesis_tests.csv')
    effects=defaultdict(list)
    for r in rows('nir/results/tuned_v4/replica_contrasts.csv'):
        assert r['complete']=='True' and r['scenario_seed_pairs']==r['expected_pairs']
        effects[r['hypothesis'],r['task'],r['method']].append(float(r['effect']))
    recalculated={}
    for r in published:
        key=(r['hypothesis'],r['task'],r['method'])
        values=effects[key]
        assert len(values)==10
        nonzero=[v for v in values if v!=0]
        n=len(nonzero);k=min(sum(v>0 for v in nonzero),sum(v<0 for v in nonzero))
        p=min(1.,2*sum(math.comb(n,j) for j in range(k+1))/2**n) if n else 1.
        assert math.isclose(statistics.mean(values),float(r['mean']),rel_tol=1e-12,abs_tol=1e-14),key
        assert math.isclose(p,float(r['p_value']),abs_tol=1e-14),(key,p,r['p_value'])
        recalculated[key]=p
    order=sorted(recalculated,key=recalculated.get)
    adjusted={};previous=0.
    for i,key in enumerate(order):
        previous=max(previous,min(1.,(len(order)-i)*recalculated[key]))
        adjusted[key]=previous
    for r in published:
        key=(r['hypothesis'],r['task'],r['method'])
        assert math.isclose(adjusted[key],float(r['p_holm']),abs_tol=1e-14),key

    pdf=REPORT/'report.pdf'
    doc=pymupdf.open(pdf)
    assert 18<=len(doc)<=20,len(doc)
    text='\n'.join(p.get_text() for p in doc)
    for token in ['Журавлев Иван Дмитриевич','ИУ7-76Б','Курашкин Сергей Олегович','Постановка задачи','Анализ методов','Сравнительное исследование','Обсуждение результатов','ЗАКЛЮЧЕНИЕ','0,875572','0,821724']:
        assert token in text,token
    assert '??' not in text and '\ufffd' not in text
    assert f'{len(keys)} источников' in text
    outside=[]
    for i,page in enumerate(doc):
        for b in page.get_text('blocks'):
            if b[0]<0 or b[1]<0 or b[2]>page.rect.width+.5 or b[3]>page.rect.height+.5:
                outside.append({'page':i+1,'bounds':b[:4]})
    assert not outside,outside
    log=(REPORT/'build/pass-3.log').read_text(encoding='utf-8',errors='replace')
    for pattern in ['Overfull','There were undefined references','Citation .* undefined','multiply defined']:
        assert not re.search(pattern,log),pattern
    assert (REPORT/'preambula.tex').read_bytes()==(ROOT/'materials/templates/coursework/preambula.original.tex').read_bytes()
    source_paths={
        'protocols':['materials/docs/series_v2/preregistration.md','materials/docs/series_v2/mathematical_appendix.md','materials/docs/tuned_v4/preregistration.md','code/runs/final_v1/frozen_protocol.json','code/runs/tuned_v4/final_protocol.json'],
        'v2results':['nir/results/closeout/research_synthesis.md','nir/results/closeout/tables/real_results_v1.csv','nir/results/closeout/tables/real_results_v2.csv','nir/results/closeout/tables/primary_tests.csv'],
        'v4results':['nir/results/tuned_v4/hypothesis_tests.csv','nir/results/tuned_v4/real_summary.csv','nir/results/tuned_v4/scenario_summary.csv','nir/results/tuned_v4/final_integrity.json'],
        'implementations':['materials/docs/methods/','code/src/nir_dg/meta_forests.py'],
    }
    papers={'irf':'irf','crf':'crf','meta':'meta_forests','maxrm':'maxrm_rf','era':'era_splitting','anchor':'anchor_boosting','anchorreg':'anchor_regression','rf':'rf','gbm':'gbm','domainbed':'domainbed','trf':'time_robust_trees','mixmax':'mixmax','survey':'handoff_19','tableshift':'handoff_21','whyshift':'handoff_22','irm':'handoff_08','rex':'handoff_09','groupdro':'handoff_10','folktables':'handoff_28','beijing':'beijing_air_quality','appliances':'appliances_energy_paper','demsar':'demsar'}
    source_paths.update({k:['materials/literature/pdfs/'+v+'.pdf'] for k,v in papers.items()})
    source_paths['extratrees']=['https://link.springer.com/article/10.1007/s10994-006-6226-1']
    source_paths['holm']=['https://www.jstor.org/stable/4615733']
    review={'pages':len(doc),'bibliography_entries':len(keys),'cited_entries':len(citations),'supported_paragraphs_indexed':len(paragraphs),'primary_test_means_recalculated':len(published),'exact_sign_tests_recalculated':len(published),'holm_adjustments_recalculated':len(published),'input_hashes_verified':len(manifest['inputs']),'text_bounds_violations':outside,'undefined_references':False,'overfull_boxes':False,'coursework_preamble_byte_identical':True,'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'visual_review':'pending final page-by-page inspection','scope':'Editorial and numerical review of the final manuscript; no new model training or target evaluations.'}
    (REPORT/'validation.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (REPORT/'generated/claim_sources.json').write_text(json.dumps({'sources':source_paths,'paragraphs':paragraphs},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(review,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
