


import rasterio
from rasterio.warp import reproject, Resampling
import numpy as np


# Paths
wind_path  = r"F:/qgisitem/英国分析2/result/Wind_score_1_5.tif"
lc_path    = r"F:/qgisitem/英国分析2/result/LC_score_1_5.tif"
pop_path   = r"F:/qgisitem/英国分析2/result/Pop_score_1_5.tif"
slope_path = r"F:/qgisitem/英国分析2/result/Slope_score_1_5.tif"
tran_path  = r"F:/qgisitem/英国分析2/result/Tran_score_1_5.tif"

out_path   = r"F:/qgisitem/英国分析2/result/Suitability_entropy.tif"


# Read wind raster as template
with rasterio.open(wind_path) as src:
    wind = src.read(1).astype("float32")
    meta = src.meta.copy()

# Function: align raster to template (projection + resampling)
def align_to_template(path, template_meta):
    with rasterio.open(path) as src:
        data = src.read(1).astype("float32")
        dst = np.empty(
            (template_meta["height"], template_meta["width"]),
            dtype="float32"
        )

        reproject(
            source=data,
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=template_meta["transform"],
            dst_crs=template_meta["crs"],
            resampling=Resampling.bilinear
        )
    return dst


# Align all indicators to wind raster
lc    = align_to_template(lc_path, meta)
pop   = align_to_template(pop_path, meta)
slope = align_to_template(slope_path, meta)
tran  = align_to_template(tran_path, meta)


# Stack rasters: (rows, cols, indicators)
stack = np.stack([wind, lc, pop, slope, tran], axis=-1)

# Prepare data for entropy weighting
X = stack.reshape(-1, stack.shape[-1])

# remove pixels with any NaN
mask = ~np.any(np.isnan(X), axis=1)
X_valid = X[mask]


# Entropy weighting method
# Proportion normalization
P = X_valid / np.sum(X_valid, axis=0)

# avoid log(0)
P[P == 0] = 1e-10

n = P.shape[0]
k = 1 / np.log(n)

# entropy
E = -k * np.sum(P * np.log(P), axis=0)

# redundancy
D = 1 - E

# weights
W = D / np.sum(D)

print("Entropy weights:")
print({
    "wind": W[0],
    "landcover": W[1],
    "population": W[2],
    "slope": W[3],
    "transmission": W[4]
})


# Composite suitability index
index_valid = np.dot(X_valid, W)

suitability = np.full(wind.size, np.nan, dtype="float32")
suitability[mask] = index_valid
suitability = suitability.reshape(wind.shape)

# Write output raster
meta.update(dtype="float32", count=1)

with rasterio.open(out_path, "w", **meta) as dst:
    dst.write(suitability, 1)

print("Suitability index raster saved to:")
print(out_path)
