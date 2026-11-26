"""Replay the notebook's descriptive Drammen calculation when its archive exists."""
from contextlib import redirect_stdout
from hashlib import md5
from pathlib import Path
import json
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vkr_energy.study.common import read, write, digest_file, now


def main():
    run = ROOT / 'runs/notebook_cold_start_v1'
    report = ROOT.parent / 'vkr/results/notebook_cold_start_v1'
    archive = ROOT / 'data/notebook_shift/drammen.zip'
    if not archive.exists():
        write(report / 'drammen_status.json', dict(state='unavailable', checked_at_utc=now(),
            reason='Publisher download returned HTTP 403; archive not available locally',
            url='https://zenodo.org/records/14752397',
            note='No descriptive numbers reproduced and no forecasting experiment performed'))
        print('DRAMMEN UNAVAILABLE: HTTP 403')
        return
    if md5(archive.read_bytes()).hexdigest() != '13640361f6fcb2bf428dfad3cfa60888':
        raise ValueError('Publisher MD5 differs')
    work = run / 'drammen_replay'
    (work / '.research').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(archive, work / '.research/drammen.zip')
    notebook = read(run / 'input_notebook.ipynb')
    code = ''.join(notebook['cells'][14]['source'])
    (work / 'executed.py').write_text(code, encoding='utf-8')
    before = Path.cwd()
    import os
    try:
        os.chdir(work)
        # Original fetch call resolves to the already checksum-verified archive.
        def fetch_archive(*args, **kwargs):
            return Path('.research/drammen.zip')
        namespace = dict(fetch_archive=fetch_archive, md5=md5)
        with (report / 'drammen_replay.log').open('w', encoding='utf-8') as log, redirect_stdout(log):
            exec(compile(code, 'notebook_cell_14', 'exec'), namespace)
        namespace['r'].to_csv(report / 'drammen_building_changes.csv', index=False)
        write(report / 'drammen_status.json', dict(state='complete', completed_at_utc=now(),
            sha256=digest_file(archive), scope='Descriptive notebook reproduction, not causal or forecast-error evidence',
            coverage_caveat='Notebook coverage counts only rows present in file; expected calendar coverage not audited'))
    finally:
        os.chdir(before)


if __name__ == '__main__':
    main()
