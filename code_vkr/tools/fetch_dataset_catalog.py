"""Download bounded, pinned EnergyBench discovery copies; never fit models."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time
import requests
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/dataset_catalog_v1'
REPORT = ROOT.parent / 'vkr/dataset_catalog'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    revision = json.loads((DATA / 'energybench_revision.txt').read_text())['sha']
    files = []
    subsets = set()
    deferred = set()
    for category in ['Commercial', 'Residential']:
        records = json.loads((DATA / (category + '_files.json')).read_text())
        grouped = {}
        for item in records:
            if item['type'] == 'file' and item['path'].endswith('.parquet'):
                grouped.setdefault(item['path'].split('/')[-2], []).append(item)
        for name, items in grouped.items():
            if name in ['BDG-2', 'UNICON', 'LCL', 'REFIT', 'iFlex']:
                continue  # Existing originals retained, not duplicated.
            if sum(x['size'] for x in items) > 100_000_000:
                items = sorted(items, key=lambda x: x['path'])[:1]
                subsets.add(name)
            if any(x['size'] > 100_000_000 for x in items):
                subsets.discard(name)
                deferred.add(name)
                continue
            files.extend(items)
    total = sum(x['size'] for x in files)
    if total > 500_000_000 or any(x['size'] > 100_000_000 for x in files):
        raise ValueError('Discovery download budget exceeded')
    write(REPORT / 'download_plan.json', dict(repository='ai-iot/EnergyBench', revision=revision,
          expected_bytes=total, subsets=sorted(subsets), deferred=sorted(deferred), files=files,
          scope='Processed discovery copies, not independent datasets or audited raw measurements'))
    print('PLAN', len(files), 'files', total, 'bytes', 'subsets', sorted(subsets), flush=True)

    def fetch(item):
        name = item['path'].split('/')[-2]
        path = DATA / 'energybench' / Path(item['path']).relative_to('Dataset_V0.0')
        path.parent.mkdir(parents=True, exist_ok=True)
        expected = item.get('lfs', {}).get('oid')
        url = f'https://huggingface.co/datasets/ai-iot/EnergyBench/resolve/{revision}/{item["path"]}'
        result = dict(dataset=name, path=str(path), publisher_path=item['path'], url=url,
                      expected_bytes=item['size'], subset=name in subsets)
        try:
            valid = path.exists() and path.stat().st_size == item['size']
            if valid and expected:
                valid = sha256(path.read_bytes()).hexdigest() == expected
            if not valid:
                for attempt in range(2):
                    try:
                        with requests.get(url, stream=True, timeout=(15, 35)) as response:
                            response.raise_for_status()
                            count = 0
                            with path.with_suffix('.partial').open('wb') as output:
                                for block in response.iter_content(256 * 1024):
                                    count += len(block)
                                    if count > item['size']:
                                        raise ValueError('Unexpected download size')
                                    output.write(block)
                        if count != item['size']:
                            raise ValueError('Incomplete download')
                        actual = sha256(path.with_suffix('.partial').read_bytes()).hexdigest()
                        if expected and expected != actual:
                            raise ValueError('Publisher LFS SHA-256 mismatch')
                        path.with_suffix('.partial').replace(path)
                        break
                    except Exception:
                        if attempt == 1:
                            raise
                        time.sleep(1)
            meta = pq.ParquetFile(path)
            result.update(status='downloaded', bytes=path.stat().st_size,
                sha256=sha256(path.read_bytes()).hexdigest(), publisher_sha256=expected,
                rows=meta.metadata.num_rows, columns=meta.schema.names,
                audit='File size, SHA-256 and Parquet footer only; temporal/physical quality not audited')
        except Exception as exc:
            result.update(status='failed', error=str(exc))
        return result

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fetch, item) for item in files]):
            result = future.result()
            results.append(result)
            write(REPORT / 'downloads.json', results)
            print(len(results), '/', len(files), result['dataset'], result['status'], result.get('error', ''), flush=True)
    write(REPORT / 'download_summary.json', dict(revision=revision,
        downloaded=sum(x['status'] == 'downloaded' for x in results), failed=sum(x['status'] == 'failed' for x in results),
        bytes=sum(x.get('bytes', 0) for x in results), subsets=sorted(subsets), deferred=sorted(deferred),
        dataset_count=len(set(x['dataset'] for x in results if x['status'] == 'downloaded'))))


if __name__ == '__main__':
    main()
