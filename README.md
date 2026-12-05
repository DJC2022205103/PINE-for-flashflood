# PINE Flash Flood Simulator

**English** | [简体中文](README.zh-CN.md)

**PINE video tutorial on Bilibili** · [P1 – Chinese original](https://www.bilibili.com/video/BV1m9kYzYEe6/?p=1) · [P2 – English dub](https://www.bilibili.com/video/BV1m9kYzYEe6/?p=2)

PINE predicts hourly flash flood depth and flow velocity on Windows. Its pretrained hydrologic–hydrodynamic surrogate supports **zero-shot prediction**: it can simulate previously unseen rainfall patterns and land-surface conditions without retraining. At inference time, PINE runs **hundreds of times faster** than the reference hydrologic–hydrodynamic model. The speedup depends on hardware and workload and does not include data downloads or terrain preparation.

**Ready out of the box after setup.** The source distribution includes the trained model (`models/final.onnx`) and a [ready-to-run example](data/examples/example/). Once the dependencies are installed, you can run your first forecast offline without training a model or downloading terrain and rainfall. No prebuilt EXE, runtime libraries or geographic database are bundled.

**License:** The original PINE application code, tests and build scripts use [GPL-3.0-only](LICENSE). You may download the included model and use it with PINE for predictions, including on your own inputs. The model and example are not GPL-licensed; see [licensing scope](LICENSE-SCOPE.md).

**Language:** PINE starts in English unless you have chosen another language. Use the selector at the top right to switch; PINE remembers your choice on the next launch.

## Run the example

1. **Open PINE.** If you have a built distribution, double-click `PINE.exe`. If you have the source, follow [Windows setup and build](#windows-setup-and-build) below. Once the dependencies, model and example are in place, the example runs offline.
2. **Select the input.** Click **Browse** and choose `data/examples/example`. The static inputs and hourly rainfall are ready; do not regenerate them for the first run.
3. **Run 24 steps.** Set **Forecast Steps** to **24**, then click **Run Forecast**. In **Results Viewer**, choose an hour to inspect the depth map, velocity map or a cross-section. To experiment with different rainfall, copy the example folder and give the copy a new name first.

**What the example represents.** Real terrain on a 1000 × 1000 grid at 30 m spacing (two depression-filling stages), paired with a **synthetic** 24-hour moving storm. The grid-average storm total is about 103 mm; peak local hourly rainfall is about 18 mm. Hours are relative, not historical dates. No station observations were used by the [rainfall generator](tools/generate_example_rain.py). This example tests the workflow, not historical forecast accuracy.

## Windows setup and build

**Get the complete source.** The named `PINE-1.3.2-source.zip` asset in [Releases](https://github.com/DJC2022205103/PINE-for-flashflood/releases) includes the model and example arrays; extract it before continuing. Alternatively, with Git and Git LFS installed:

```powershell
git lfs install
git clone https://github.com/DJC2022205103/PINE-for-flashflood.git
cd PINE-for-flashflood
git lfs pull
```

GitHub's automatic “Source code (zip)” archive may contain LFS pointers instead of the actual arrays.

**Install dependencies.** Use 64-bit Python 3.9 on Windows x64. Open PowerShell in the source root and run the block below. No environment activation is needed. The first installation needs internet access to fetch the Python dependencies and the native WhiteboxTools executable.

```powershell
py -3.9 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -c "from whitebox.whitebox_tools import download_wbt; download_wbt()"
& $py -m unittest discover -s tests -v
```

**Run from source:** in the same PowerShell window, run `& $py main.py`. You do not have to build an EXE to use the app.

**Build a distribution:** after the tests pass, run the commands below in the same window. They build the EXE and copy the model and the three example inputs into the release directory.

```powershell
& $py -m PyInstaller --noconfirm PINE.spec
if ($LASTEXITCODE -ne 0) { throw "EXE build failed" }
Copy-Item -LiteralPath '.\LICENSE', '.\LICENSE-SCOPE.md' -Destination '.\dist\PINE\' -ErrorAction Stop
New-Item -ItemType Directory -Force .\dist\PINE\models | Out-Null
Copy-Item -LiteralPath .\models\final.onnx -Destination .\dist\PINE\models\final.onnx -Force
$demo = ".\dist\PINE\data\examples\example"
New-Item -ItemType Directory -Force $demo | Out-Null
foreach ($file in "static_data.npy", "rainfall.npy", "grid_meta.json") {
    Copy-Item -LiteralPath ".\data\examples\example\$file" -Destination $demo -Force
}
```

**Distribute the entire `dist/PINE/` folder**, not just the EXE. Keep `_internal/`, `models/` and the example next to it. Extract it to a writable folder before launching.

```text
dist/PINE/
  PINE.exe
  LICENSE
  LICENSE-SCOPE.md
  _internal/
  models/final.onnx
  data/examples/example/
    static_data.npy
    rainfall.npy
    grid_meta.json
```

## Working with a basin

**Prepare terrain.** In **Data Preparation**, enter a basin name, longitude and latitude. Specify whether the point is the basin centre or outlet, select a terrain source, then click **Generate Static**. The progress bar tracks download and processing stages. Forecasts and cross-sections use the same twice-filled terrain.

**Prepare rainfall.** For manual input, enter hourly values in millimetres, e.g. `0 5 12 3`. For online data, enter whole UTC hours: the start is inclusive and the end exclusive (08:00–11:00 gives three frames). Scroll over a year, month, day or hour to change that part. Click **Generate Rainfall**. To update an existing basin, enter only its saved name and leave its coordinates blank.

**Run forecasts.** Click **Browse** for a basin or **Select All** for all eligible basins. Check **Forecast Steps** and **Compute Device**, then click **Run Forecast**. Basins with all-zero rain are skipped. **Overwrite Results** replaces a basin’s previous run; uncheck it to keep separate runs. Enable **Export GeoTIFFs** for GIS rasters.

**Inspect and export.** In **Results Viewer**, select an hour, query a point by coordinates, or enter two endpoints to draw a cross-section. You can also import results, save points and sections, and use **Export Images** to generate comparison plots. Cumulative rainfall is the sum of hourly inputs, not water depth. Keep the matching static inputs to view terrain-based plots after reimporting a result.

## Files and troubleshooting

Keep the forecast array, its `_meta.json` file and its `_rainfall.npy` snapshot together.
The snapshot stores the normalized hourly rainfall actually used, including dry forecast steps
after the input ends. On import, PINE verifies the forecast and snapshot instead of reading the
current basin rainfall. Older results without a verified snapshot still show depth and velocity
but cannot produce rainfall plots. Shared rainfall panels require matching inputs for both runs.
Without a valid spatial grid the map is pixel-only: geographic queries and GeoTIFF export are unavailable.

`data/examples/<basin>/` holds the static array, rainfall array and grid metadata. `data/output/` holds forecast arrays, spatial metadata and optional raster exports. Saved points and sections are in `data/points/` and `data/cross_sections/`.

**Network and cache.** Prediction can run offline with prepared inputs. To fetch new data the relevant providers must be reachable. With PINE closed, you can remove `temp/online-v1/` to clear the download cache; this does not remove the prepared basins.

**Missing model.** Verify `models/final.onnx` is beside the EXE under `models/`, or under the source root when running Python. Check for a Git LFS pointer or a duplicated filename extension. The file should be **133,329,436 bytes**. Compare its SHA-256 with the value below.

**Missing WhiteboxTools.** Installing its Python package alone is insufficient. If the native executable could not download, complete its installation inside the build environment, then rebuild.

**CPU or GPU?** CPU prediction is supported. For NVIDIA acceleration, install a compatible driver and provide the CUDA/cuDNN libraries required by the installed ONNX Runtime. The build collects supported libraries present in the build environment; it does not install drivers. Check the actual session providers in `logs/app.log`: if only `CPUExecutionProvider` is listed, inference is on the CPU.

```powershell
Get-FileHash .\models\final.onnx -Algorithm SHA256
# SHA-256: f6d3d82867f02df72b64de2109b20a4baca881d10227dd2a5a1444ac6116fd96
Get-Content .\logs\app.log -Encoding UTF8 -Tail 40 -Wait
```

## Data sources and limits

**Elevation.** Options are [Copernicus GLO-30 (AWS)][glo], its [Azure mirror][azure], [NASADEM][nasa] and [USGS 3DEP][usgs]. Coverage varies; 3DEP is for supported US areas. The 30 m output grid does not imply every source has 30 m native resolution.

**Vegetation and soil.** PINE uses [MODIS LAI][lai] and OpenLandMap [sand][sand], [clay][clay] and [organic carbon][carbon]. Vegetation comes from a fixed reference period, not live observations. Sources and gap handling are recorded in `grid_meta.json`. The workflow can fail over ocean, ice or other areas with insufficient coverage.

**Global hourly rainfall.** For historical hours each basin pixel uses the nearest [ERA5 0.25° grid point][archive]. Recent [Open-Meteo][recent] and future [MET Norway][met] (CC BY 4.0) requests sample the centres of up to 5 × 5 subwindows. Select **View rainfall map** to inspect individual hours or the total. The 30 m display grid retains the spatial detail available from the weather source. Dry areas and equal source values appear uniform. Check attribution requirements and [service terms][terms].

**US historical gridded rainfall.** NOAA Stage IV, retrieved from the [Iowa Environmental Mesonet][iem], supplies spatially varying hourly precipitation for the contiguous US. Mapping the roughly 4 km source grid to 30 m does not create finer rainfall detail. Per-hour sources are recorded in `rainfall_online_report.json`. Forecast outputs are for analysis, not official warnings.

## Source layout

`main.py`: entry point. `ui/`: interface, translations and icons. `services/`: downloads and terrain processing. `core/`: input handling, ONNX inference and results.

`app_runtime/`: runtime paths and logging. `tests/`: tests. `PINE.spec`: PyInstaller build configuration. Check redistribution rights separately for the source, model, example data, third-party libraries and online products.

[glo]: https://registry.opendata.aws/copernicus-dem/
[azure]: https://planetarycomputer.microsoft.com/dataset/cop-dem-glo-30
[nasa]: https://planetarycomputer.microsoft.com/dataset/nasadem
[usgs]: https://www.usgs.gov/3d-elevation-program/about-3dep-products-services
[lai]: https://modis.ornl.gov/rst/ui/
[sand]: https://doi.org/10.5281/zenodo.2525662
[clay]: https://doi.org/10.5281/zenodo.2525663
[carbon]: https://doi.org/10.5281/zenodo.2525553
[archive]: https://open-meteo.com/en/docs/historical-weather-api
[recent]: https://open-meteo.com/en/docs
[met]: https://api.met.no/weatherapi/locationforecast/2.0/documentation
[terms]: https://open-meteo.com/en/terms
[iem]: https://mesonet.agron.iastate.edu/iemre/
