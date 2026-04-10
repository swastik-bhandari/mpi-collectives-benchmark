"""
plot_mpi_results.py
===================
Reads the CSV output from mpi_collectives_benchmark and produces:
  1. Latency vs. message size  (one line per collective)
  2. Bandwidth vs. message size (one line per collective)

Usage:
    python plot_mpi_results.py results_np4.csv
"""

import sys
import csv
import collections
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

def load_csv(path):
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith('#') or line.strip() == '':
                continue
            reader = csv.DictReader([line], fieldnames=[
                'operation','nprocs','elements','bytes','latency_us','bandwidth_mbs'])
            for row in reader:
                try:
                    rows.append({
                        'op':   row['operation'].strip(),
                        'np':   int(row['nprocs']),
                        'n':    int(row['elements']),
                        'B':    int(row['bytes']),
                        'lat':  float(row['latency_us']),
                        'bw':   float(row['bandwidth_mbs']),
                    })
                except ValueError:
                    pass  # skip header rows
    return rows

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'results_np4.csv'
    rows = load_csv(path)

    ops = list(dict.fromkeys(r['op'] for r in rows))   # preserve order
    by_op = collections.defaultdict(list)
    for r in rows:
        by_op[r['op']].append(r)

    colors = ['#534AB7', '#1D9E75', '#D85A30', '#BA7517', '#993556']
    markers = ['o', 's', '^', 'D', 'v']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        f"MPI Collectives — {rows[0]['np']} processes" if rows else "MPI Collectives",
        fontsize=14, fontweight='bold'
    )

    for i, op in enumerate(ops):
        data = sorted(by_op[op], key=lambda r: r['B'])
        xs = [r['B'] / 1024 for r in data]   # KB
        lats = [r['lat'] for r in data]
        bws  = [r['bw']  for r in data]

        axes[0].plot(xs, lats, marker=markers[i % len(markers)],
                     color=colors[i % len(colors)], label=op, linewidth=1.8)
        axes[1].plot(xs, bws,  marker=markers[i % len(markers)],
                     color=colors[i % len(colors)], label=op, linewidth=1.8)

    for ax, ylabel, title in [
        (axes[0], 'Latency (μs)',   'Latency vs. message size'),
        (axes[1], 'Bandwidth (MB/s)', 'Bandwidth vs. message size'),
    ]:
        ax.set_xscale('log', base=2)
        ax.set_xlabel('Message size (KB)')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda x, _: f'{int(x)}' if x >= 1 else f'{x:.2f}'))

    plt.tight_layout()
    out = path.replace('.csv', '_plot.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved: {out}")
    plt.show()

if __name__ == '__main__':
    main()