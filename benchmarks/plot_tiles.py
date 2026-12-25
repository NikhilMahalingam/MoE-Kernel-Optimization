from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
Path("results/plots").mkdir(parents=True, exist_ok=True)
tiles = pd.read_csv('results/raw/tiles.csv')
assert set(tiles.tile) == {4, 6, 8, 10, 12, 16}
assert (tiles.threads <= tiles.max_wg).all()
for b, group in tiles.groupby('tile'):
    plt.plot(group.M,group.time_ms,marker='o',ms=4,label=f'{b} × {b}')
plt.xlabel('Tokens per expert')
plt.ylabel('Kernel time (ms)')
plt.title('GEMM tile size comparison')
plt.legend()
plt.tight_layout()
plt.savefig('results/plots/tile_comparison.png',dpi=180)
