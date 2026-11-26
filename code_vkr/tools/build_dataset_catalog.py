"""Assemble a source-linked discovery register and an offline searchable viewer."""
import csv
from collections import Counter
from html import escape
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/dataset_catalog_v1'
OUT = ROOT.parent / 'vkr/dataset_catalog'


def main():
    frame = pd.read_csv(DATA / 'energybench_meta.txt').fillna('не указано')
    downloads = json.loads((OUT / 'downloads.json').read_text())
    revision = json.loads((DATA / 'energybench_revision.txt').read_text())['sha']
    aliases = {'flEECe': 'fIEECe', 'REEDD': 'REED'}
    previous = {'BDG-2': 'bdg2', 'UNICON': 'unicon_shift', 'LCL': 'cross_collection_v1', 'REFIT': 'cross_collection_v1', 'iFlex': 'iflex'}
    primary = {
        'BDG-2': ('https://github.com/buds-lab/building-data-genome-project-2', 'Площадки, назначение, климат; уже исследовался. Северная Америка и Европа, а не только США. Числа копии EnergyBench отличаются от исходных 1636 зданий.'),
        'EWELD': ('https://doi.org/10.6084/m9.figshare.21893808', 'Оригинал скачан отдельно с MD5. 386 коммерческих/промышленных потребителей, отрасли, три города, экстремальная погода. Выделить коммерческие объекты и проверить полноту; эффект переноса ещё не измерялся.'),
        'IBlend': ('https://www.nature.com/articles/sdata201915', 'Кампус, офисы и общежития. В оригинале есть календарь, присутствие и ограниченная локальная погода; наличие этих полей в копии требует проверки.'),
        'PSS': ('https://doi.org/10.17632/nm2vc4v2br.1', '53 школы Южной Африки. Отключения электричества и восстановленные значения могут имитировать смену режима; нужен raw и календарь школы.'),
        'UCIE': ('https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014', '370 клиентов; назначения и физические характеристики ограничены. Нули до подключения и переходы времени требуют проверки.'),
        'CU-BEMS': ('https://doi.org/10.1038/s41597-020-00582-3', 'Одно здание с множеством этажей/каналов. Каналы не равны независимым зданиям.'),
        'NEST-Commercial': ('https://doi.org/10.1038/s41597-024-03292-2', 'Режимы эксплуатации и контекст; небольшой исследовательский объект. Совместная семья с NEST-Residential.'),
        'NEST-Residential': ('https://doi.org/10.1038/s41597-024-03292-2', 'Режимы эксплуатации и контекст; совместная семья с NEST-Commercial.'),
    }
    high = {'Enernoc', 'IBlend', 'DGS', 'EWELD', 'PSS', 'UNICON', 'RSL', 'Prayas', 'CEEW', 'NEEA', 'LEC', 'DTH', 'Norwegian'}
    # Weather availability here is deliberately not guessed from a load-only parquet.
    rows = []
    for _, item in frame.iterrows():
        alias = str(item['Alias'])
        files = [x for x in downloads if x['dataset'] == aliases.get(alias, alias) and x['status'] == 'downloaded']
        local = f'code_vkr/data/{previous[alias]}' if alias in previous else ''
        status = 'Оригинал уже локально' if local else ('Копия: часть файлов' if any(x['subset'] for x in files) else 'Копия скачана') if files else 'Только паспорт; ряд не скачан'
        source, note = primary.get(alias, ('https://huggingface.co/datasets/ai-iot/EnergyBench/blob/' + revision + '/Dataset_V0.0/metadata/Metadata-datasets.csv',
            'Паспорт обработанной копии EnergyBench; оригинальная публикация и физическая совместимость пока не проверены.'))
        count = int(item['No. of Buildings'])
        if count == 1:
            note += ' Один объект: ограниченная основа межзданийного теста.'
        if 'ircuit' in str(item['Used - Mains or Circuit level']):
            note += ' Использованы подсчётчики; необходим полный счётчик или явная другая цель.'
        group = 'Нежилые: EnergyBench' if item['Type'] == 'Commercial' else 'Жилые: EnergyBench'
        shift = 'Площадки, климат, назначение' if item['Type'] == 'Commercial' else 'Регионы, тип жилья, оборудование'
        if count == 1:
            shift = 'Временные режимы; межзданийный тест отдельно'
        if alias == 'EWELD':
            status = 'Оригинал и копия скачаны'
            shift = 'Города, отрасли, экстремальная погода'
        rows.append(dict(name=str(item['Dataset Name']), alias=alias, group=group,
            location=str(item['Location']), count=str(count)+' в паспорте копии',
            period=str(item['Start'])+' — '+str(item['End']), resolution=str(item['Source Resolution']),
            quantity=str(item['Unit of Processed'])+'; '+str(item['Used - Mains or Circuit level']),
            metadata=str(item['Summary of Metadata']), weather='Проверить оригинал и конкретный релиз',
            source=source, inventory_source='https://huggingface.co/datasets/ai-iot/EnergyBench',
            verification='Паспорт и контрольные суммы файла' if files else 'Паспорт каталога; исходный релиз не полностью проверен',
            status=status, priority='A' if alias in high else 'B' if count >= 5 else 'C',
            shift=shift, note=note, local=local or '; '.join(x['path'] for x in files),
            bytes=sum(x.get('bytes', 0) for x in files)))
    extras = json.loads((OUT / 'supplementary_sources.json').read_text(encoding='utf-8'))
    for item in extras:
        local = item.get('local', '')
        status = 'Архив не скачан; источник указан'
        if local:
            status = 'Часть данных уже локально' if item['name'] in ['IDEAL', 'ResCast-100K'] else 'Оригинал уже локально'
        if item['name'] in ['COFACTOR Drammen', 'ADRENALIN']:
            status = 'Загрузка заблокирована: HTTP 403'
        if item['group'] == 'Годовые и статические':
            shift = 'Регионы/годы; другая задача, без почасового прогноза'
        elif item['group'] == 'Симуляции':
            shift = 'Контролируемые климат/оборудование/управление'
        elif item['group'] == 'Сборники':
            shift = 'Протокол и навигация; проверить пересечения'
        else:
            shift = 'Кандидат: регионы, здания, оборудование или режимы'
        rows.append(dict(name=item['name'], alias=item['name'], group=item['group'],
            location=item['location'], count=item.get('count', 'Нужен аудит конкретного релиза'),
            period=item.get('period', 'Зависит от релиза; уточнить'), resolution='Зависит от релиза; уточнить',
            quantity='Описано в примечании и источнике', metadata='Проверить выбранный релиз',
            weather='Зависит от релиза; уточнить', source=item['source'], inventory_source=item['source'],
            verification='Публикация/проект идентифицированы; доступность и схема неодинаково проверены',
            status=status, priority=item.get('priority', 'C' if item['group'] in ['Годовые и статические', 'Сборники'] else 'B'),
            shift=shift, note=item['note'], local=local, bytes=0))
    (OUT / 'catalog.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'catalog.csv').open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    payload = json.dumps(rows, ensure_ascii=False).replace('</', '<\\/')
    # The offline export is usable even in viewers without the canvas runtime.
    html = '''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Датасеты энергопотребления зданий</title>
<style>body{font:15px system-ui;margin:32px;color:#202124;background:#fafafa;max-width:1600px}h1{font-size:24px}p{max-width:1000px;line-height:1.5}input,select{padding:10px;margin:4px 12px 16px 0;font:inherit;max-width:95%}table{border-collapse:collapse;width:100%;background:white;font-size:13px}th,td{padding:12px;text-align:left;vertical-align:top;border-bottom:1px solid #ddd}th{background:#eee;position:sticky;top:0}a{color:#1659a4}small{color:#666}details{max-width:420px}summary{cursor:pointer}header{border-bottom:1px solid #bbb;margin-bottom:20px}</style>
<header><h1>Датасеты для диплома: энергопотребление и перенос</h1><p>Реестр на 22 ноября 2026 года. Это широкий список найденных источников, а не гарантия существования здесь всех мировых наборов. Записи, производные копии и сборники не равны независимым доменам. A — приоритет первичного аудита по составу данных, а не доказанный большой сдвиг или выигрыш метода.</p><p>Скачаны 73 файла / 55 поднаборов EnergyBench, 335,85 МБ; GoiEner — один шард. Дополнительно оригинал EWELD, 258,09 МБ, и 69 файлов погоды/разметки из него. Проверены размеры, hashes и Parquet footer; качество рядов ещё требует аудита. Полный SGSC и многотерабайтные корпуса не скачивались. Лицензия обработанной коллекции не заменяет условия каждого оригинала.</p></header>
<input id="q" placeholder="Название, страна, погода, отопление…" size="48"><select id="g"><option value="">Все группы</option></select><select id="a"><option value="">Любая готовность</option><option>Локально</option><option>Требует загрузки</option></select><label><input id="priority" type="checkbox">Приоритет A</label><p id="count"></p><table><thead><tr><th>Набор / источник</th><th>Где и сколько</th><th>Период / частота</th><th>Доступность</th><th>Что можно проверять / ограничения</th></tr></thead><tbody id="body"></tbody></table>
<script>const data=PAYLOAD;const $=x=>document.getElementById(x);const e=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); [...new Set(data.map(x=>x.group))].forEach(g=>{const o=document.createElement('option');o.value=g;o.textContent=g;$('g').append(o)});function draw(){const q=$('q').value.toLowerCase();const rows=data.filter(d=>(!q||JSON.stringify(d).toLowerCase().includes(q))&&(!$('g').value||d.group===$('g').value)&&(!$('priority').checked||d.priority==='A')&&(!$('a').value||($('a').value==='Локально' ? (d.bytes>0||d.local!=='') : !(d.bytes>0||d.local!==''))));$('count').textContent='Показано '+rows.length+' из '+data.length+' записей';$('body').innerHTML=rows.map(d=>'<tr><td><a target="_blank" rel="noreferrer" href="'+e(d.source)+'">'+e(d.name)+'</a><br><small>'+e(d.alias)+' · '+e(d.group)+' · '+d.priority+'</small></td><td>'+e(d.location)+'<br>'+e(d.count)+'</td><td>'+e(d.period)+'<br>'+e(d.resolution)+'</td><td>'+e(d.status)+'<br><small>'+e(d.verification)+'</small></td><td><b>'+e(d.shift)+'</b><p>'+e(d.note)+'</p><details><summary>Измерения и паспорт</summary><p>'+e(d.quantity)+'</p><p>'+e(d.metadata)+'</p><p>'+e(d.local)+'</p></details></td></tr>').join('')}['q','g','a','priority'].forEach(id=>$(id).addEventListener('input',draw));draw();</script></html>'''.replace('PAYLOAD', payload)
    (OUT / 'index.html').write_text(html, encoding='utf-8')
    stats = dict(records=len(rows), groups=dict(Counter(x['group'] for x in rows)),
        energybench_revision=revision, downloaded_files=73, processed_bytes=335847806,
        original_eweld_bytes=258090540, limitations='Discovery inventory; linked families overlap, no model fitting or proof of OOD failure')
    (OUT / 'catalog_summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')
    # Minimal inline records for the canvas, avoiding local paths and duplicate metadata.
    compact = [dict(n=x['name'], a=x['alias'], g=x['group'], c=x['location'], b=x['count'], p=x['period'],
        r=x['resolution'], s=x['status'], u=x['source'], d=x['note'], h=x['shift'], k=x['priority']) for x in rows]
    (OUT / 'canvas_data.json').write_text(json.dumps(compact, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=True))


if __name__ == '__main__':
    main()
