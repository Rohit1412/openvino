from collections import defaultdict
import csv
from statistics import median


def summarize(path, keys):
    groups = defaultdict(list)
    with open(path, newline='') as data:
        for row in csv.DictReader(data):
            groups[tuple(row[k] for k in keys)].append(row)
    for key, rows in groups.items():
        metrics = [k for k in ('threads','streams','requests','median_ms','p95_ms','fps','process_cpu_pct') if rows[0].get(k)]
        print(*key, 'n=', len(rows), {k:median(float(r[k]) for r in rows) for k in metrics})
    return groups


if __name__ == '__main__':
    groups = summarize('results.csv', ('model', 'mode', 'ht'))
    for key in ('max_abs_error', 'changed_argmax'):
        print(key, max(float(r[key]) for rows in groups.values() for r in rows))
    summarize('concurrency.csv', ('concurrent',))
