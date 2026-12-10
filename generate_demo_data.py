"""Generate a SYNTHETIC raster-like grid of conditioning factors and landslide labels.

Replace data/demo_grid.csv with your own table (one row per pixel/sample):
  row, col, <factor columns...>, landslide[0/1]
where row/col are raster indices (used for spatial block cross-validation and mapping).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(5)
N = 120  # N x N grid


def smooth(sigma, scale=1.0):
    z = gaussian_filter(rng.normal(size=(N, N)), sigma)
    return (z - z.mean()) / z.std() * scale


def main():
    elev = 120 + 80 * smooth(14)
    gy, gx = np.gradient(gaussian_filter(elev, 1.5))
    slope = np.clip(np.degrees(np.arctan(np.hypot(gx, gy) / 3.0)) * 2.0 + 12 + 3 * smooth(3), 0, 60)
    rain = 2600 + 350 * smooth(20)                      # mm/yr
    ndvi = np.clip(0.55 - 0.004 * (slope - 15) + 0.08 * smooth(6), 0.05, 0.9)
    d_road = np.clip(450 + 300 * smooth(8), 0, None)     # m (pseudo-distance)
    d_stream = np.clip(350 + 250 * smooth(6), 0, None)
    f = smooth(10)                                      # lithology from a smooth field, split into terciles
    litho = np.digitize(f, np.quantile(f, [1 / 3, 2 / 3]))  # 0 = sandstone, 1 = shale, 2 = alluvium

    z = (0.25 * slope + 0.0012 * (rain - 2600) - 6.0 * (ndvi - 0.5)
         - 0.004 * d_road - 0.003 * d_stream + 1.5 * (litho == 1) - 1.5 * (litho == 2))
    # calibrate the intercept so that ~4% of cells are landslide cells (realistic class imbalance)
    lo, hi = -30.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if (1 / (1 + np.exp(-(z + mid)))).mean() > 0.04 else (mid, hi)
    p = 1 / (1 + np.exp(-(z + (lo + hi) / 2)))
    y = (rng.random((N, N)) < p).astype(int)

    r, c = np.indices((N, N))
    df = pd.DataFrame({"row": r.ravel(), "col": c.ravel(), "elevation_m": elev.ravel().round(1),
                       "slope_deg": slope.ravel().round(2), "rainfall_mm": rain.ravel().round(0),
                       "ndvi": ndvi.ravel().round(3), "dist_road_m": d_road.ravel().round(0),
                       "dist_stream_m": d_stream.ravel().round(0), "lithology": litho.ravel(),
                       "landslide": y.ravel()})
    df.to_csv(Path(__file__).resolve().parents[1] / "data" / "demo_grid.csv", index=False)
    print(f"wrote demo_grid.csv: {len(df)} cells, landslide prevalence {y.mean():.3f}")


if __name__ == "__main__":
    main()
