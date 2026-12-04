# Flood simulator

The Streamlit app models event runoff and flood exposure for Metro Manila and the configured Philippine provinces. Run these commands from the directory that contains `simulator.py`.

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run simulator.py
~~~

On macOS/Linux, use:

~~~bash
.venv/bin/python -m streamlit run simulator.py
~~~

For a fresh setup, create the environment with `python3 -m venv .venv` and install the dependencies with `.venv/bin/python -m pip install -r requirements.txt`. Streamlit prints the local URL after launch. The app restores Rasterio's bundled PROJ database at runtime.

## Using the app

Choose a site and rainfall timing in the sidebar. Enter rainfall, duration, and prior five-day rainfall, or upload an interval CSV. Select **Run scenario** to apply the storm. The map and scenario results sit side by side on wide screens and stack on narrower screens. **Map layer** switches among flood depth, flood duration when terrain results are available, population layers when their inputs are available, and **Reference hazard map**. The basemap uses gray for mapped water and warm tones for land. Flood depth uses a blue scale, standardized to 0–2.5 m or fitted to the scenario. Click a terrain raster cell to read its depth.

**Flood visualization** selects the restored reference-based polygon view or the terrain simulation. Polygon depths scale the reference hazard classes. The terrain simulation uses elevation and offers time playback when a DEM is available.

Choose **Dark** in the app menu (⋮) to switch the dashboard and map together, or choose **System** to follow your device.

Optional sections below the map show population details, rainfall/runoff analysis, baseline comparisons, and model assumptions. Advanced model settings stay collapsed in the sidebar. Changes there are validated and applied together with **Apply settings**. You can upload one GeoTIFF at a time (up to 100 MB) for land cover, soil, drainage, DEM, or observed depth, or enter a local path. When no usable DEM is bundled, the upload selector defaults to DEM. Uploads live in an isolated temporary folder for that browser session; a lightweight heartbeat refreshes the folder every 30 minutes while the session is connected, and folders inactive for 24 hours are removed on a later app run. The cache is local to the running app instance and is lost if that instance restarts. Validation checks file readability, one-band/CRS metadata, and overlap with the selected site without scanning the whole raster.

The app opens the selected site's hazard archive on demand. The regional view opens all available archives. **Data sources and coverage** identifies which inputs are available and explains any missing population results. Both the population GeoTIFF and site boundaries are needed for exposure counts. Without municipal boundaries, terrain output is clipped to the selected reference hazard polygons.

### Restore the population layers

The population raster and municipal geometry are about 1.14 GB combined. A checkout that skipped Git LFS downloads contains small pointer files in their place. Once Git LFS is installed, run the following from the Streamlit project directory.

~~~bash
git lfs pull --include="Philippine_population/philippines_population_2026.tif,ph_boundaries/extracted/PH_Adm3_MuniCities.shp.shp"
~~~

The app also reads verified local copies at the same relative paths under the ignored `data/local/` directory. Keep the `.shx`, `.dbf`, `.prj`, and `.cpg` sidecars beside the local shapefile. The population layer displays people per square kilometer on a logarithmic scale. Exposure totals use the original raster cells.

**Rainfall and runoff analysis** contains two separate plots: rainfall intensity bars (mm/h) and outlet discharge (m³/s). Both use the same elapsed-time axis and mark the end of rainfall. The runoff graph includes the recession. Peak lag is estimated from the midpoint of a unique peak-rainfall interval, with the interval's timing uncertainty reported as a range. Uniform/tied rainfall peaks and zero-flow cases do not receive an invented lag.

## Model choices

| Method | Runoff inputs | Flood depth |
| --- | --- | --- |
| Corrected empirical baseline | Original hazard-associated CN 78/88/98; moisture adjustment once | Original vectorized depth relationship, preserved for comparison |
| Terrain inundation (2D screening; preferred when a usable DEM is available) | Joint soil group and land cover on a projected grid; time-dependent excess | Face-to-face Manning fluxes driven by water-surface gradients; land-cover roughness crosswalk; depth snapshots and event maximum, independent of NOAH hazard class |
| Soil and routed runoff (fallback when no usable DEM is available) | Joint soil group and land cover; cumulative SCS-CN excess; linear reservoir routing | Empirical scaling of NOAH reference depths using peak runoff storage; same NOAH class and runoff inputs can produce the same estimated depth |
| Terrain inundation (D8 comparison) | Same terrain inputs | Preserved single-receiver routing and local depression storage for comparison |

Polygon runoff inputs summarize soil and land cover into a curve number weighted by the unpaved portion of each hazard polygon, plus a separate paved fraction. The default 120 m grid automatically coarsens for large areas to stay within a 150,000-cell limit. The results report the effective grid resolution. This spatial summary supplies the empirical routed-depth model.

The corrected scalar and vectorized baseline share the same effective-CN function. An explicit nonmissing CN_amc is already adjusted and is used directly. Missing CN_amc values fall back to an adjustment of CN_base. The original vectorized depths are captured in tests/fixtures/legacy_baseline.json.

The 2D terrain option transfers water across neighboring cell faces according to local water-surface gradients and a Manning flux approximation. The time step adapts to estimated flow speed, and a cell can send at most half of its storage in one step. Water can leave along the exterior of the modeled domain. Enclosed DEM nodata gaps are treated as closed boundaries so missing cells do not act as artificial drains. Water levels near those gaps depend on this assumption. Roughness comes from a WorldCover screening crosswalk or a uniform Manning value. The D8 comparison uses uniform roughness. Both options retain the original DEM elevation as the depth datum and report generated runoff, boundary outflow, drainage, final storage, and balance error.

For each configured site the app can use a locally prepared elevation grid at `data/local/dem/<site>/dem.tif`. Run `python scripts/download_site_dem.py` from the project environment to recreate the grids from [Mapzen Terrain Tiles](https://registry.opendata.aws/terrain-tiles/). Grids are clipped to administrative boundaries and resampled to approximately 300–1,250 m for regional screening. The app displays the effective simulation cell size. The model has open edges and excludes inflow from upstream outside the selected site. Coarse grids cannot resolve many channels, streets, buildings or flood defenses. Verify results against event observations.

The separate `qc_dem_srtm.tif` covers part of Metro Manila, including Quezon City, and can be selected under Advanced model settings for a finer local simulation. The app also detects a local copy at `data/local/qc_dem_srtm.tif`. Restore the bundled file with `git lfs pull --include="qc_dem_srtm.tif"`, or upload another elevation GeoTIFF. Sites without an available DEM use the routed empirical model.

The 2D option saves depth frames at the selected 5–60 minute interval and an event-maximum surface. It keeps at most 48 frames in float32; longer runs automatically widen the spacing. A cell-update budget stops large runs that would exceed the app's processing allowance. It also reports depth percentiles, illustrative severity bands, time to 0.10 m, and duration above 0.10 m. The optional rainfall-scenario comparison runs only after submission. The maximum-depth surface can combine peaks from different times. The downloadable DEM-conditioning diagnostic shows priority-flood elevation adjustments and is not a flood-depth layer.

Select **At a selected time** and use **Play** or **Pause** to step through the saved maps. Move the time slider to pause and inspect a snapshot. Point to a cell for its simulated depth or click to pin the value. Pinned depths, flooded area and estimated exposure update with the displayed snapshot.

Both options are **screening models**, not calibrated hydraulic forecasts. The simplified 2D method omits momentum and complex structures; neither option represents river/coastal stages, tides, backwater, sewer hydraulics, or inflow beyond the DEM. Very flat or tidally influenced settings require more complete hydraulic equations. DEM pits, coarse terrain, roughness, imperviousness, and drainage assumptions can strongly affect depth. Independent same-event observations are needed to assess accuracy.

## Downloaded spatial inputs

Site-specific ESA WorldCover and HiHydroSoil subsets are stored under `data/hydrology/sites/<site>/` for all 16 configured areas. The app selects them automatically when you choose a site and use a soil or terrain model. The subsets cover each site's UP NOAH flood-polygon bounding envelope; they do not cover every part of each province. The rectangular envelope may include gaps between polygons, but the simulator samples only its hazard geometries.

| Input | Source and resolution | Coverage |
| --- | --- | --- |
| `data/hydrology/sites/<site>/worldcover.tif` | [ESA WorldCover 2021 v200](https://esa-worldcover.org/en/data-access), native 10 m, resampled to 30 m | Each hazard-polygon bounding envelope |
| `data/hydrology/sites/<site>/hsg.tif` | [NatCap HiHydroSoil v2.0 derivative](https://data.naturalcapitalalliance.stanford.edu/dataset/sts-cdd01bf6db49adf846783f7d47d9ca1186c9b3143df283e9539a2d8969c07ecb), about 250 m | Each hazard-polygon bounding envelope; gaps remain nodata |
| `qc_dem_srtm.tif` | Local SRTM-derived DEM, about 30 m | Partial Metro Manila coverage only |

The HSG groups are global model estimates, not measured local soil profiles. [FutureWater's source description](https://www.futurewater.eu/solutions/hihydrosoil/) describes the soil hydraulic properties behind HiHydroSoil. Both downloaded products use CC BY 4.0. The source manifest records citations, URLs, retrieval times, bounds, tile IDs, classes, output resolution, and SHA-256 hashes.

Citations: Zanaga et al. (2022), ESA WorldCover 10 m 2021 v200, doi:10.5281/zenodo.7254221. Simons, G.W.H., R. Koster, P. Droogers (2020), HiHydroSoil v2.0, FutureWater Report 213; the HSG raster is Natural Capital Alliance's reclassified derivative.

The soil and cover inputs follow all 16 configured sites, including the Central Luzon provinces and the four South Cotabato/Sarangani/Davao areas. Missing soil or cover cells use the explicit fallback profile and are counted in coverage diagnostics. The default profile is HSG D, built-up cover, 65% built-up imperviousness, and zero assumed drainage. Buildings, engineered drainage capacity, and flood observations have not been supplied.

## Downloading or refreshing site inputs

Run this from the project root to prepare or refresh all configured sites:

~~~powershell
.venv/Scripts/python.exe scripts/download_hydrology_inputs.py
~~~

To download only one area, add --site Quezon; repeat --site to choose several. Add --only land_cover or --only soil for one dataset, or --force to replace existing subsets. The downloader reads each site's hazard archive, crops to its mapped bounding envelope, uses public Cloud-Optimized GeoTIFF range reads, and does not fetch whole global rasters. WorldCover's 10 m data is resampled to 30 m; the 250 m soil groups remain 250 m. The per-site CRS is EPSG:32651.

## Soil and land-cover configuration

Use the controls under Advanced model settings, or optionally copy examples/hydrology_inputs.json to data/hydrology/inputs.json. Relative paths resolve against the project directory. Every raster must have a valid CRS, one band, and explicit nodata for missing cells. Uploaded GeoTIFFs receive the same metadata and site-overlap checks before the configuration is applied.

| Input | Encoding/units |
| --- | --- |
| Land cover | ESA WorldCover codes 10/20/30/40/50/60/70/80/90/95/100 |
| HSG | 1=A, 2=B, 3=C, 4=D; optional 5=A/D, 6=B/D, 7=C/D |
| Ksat 0–50 and 0–100 cm | Minimum saturated conductivity over the indicated profile, µm/s |
| Restrictive layer | Depth in cm |
| Seasonal water table | Depth in cm |
| Imperviousness | Fraction 0–1, not percentage |
| Drainage capacity | mm/h over a model cell |
| DEM and observed depths | Metres |

A supplied HSG takes precedence. Where HSG is missing, conductivity, restrictive-depth, and water-table inputs can classify undrained HSG using [NRCS NEH 630 chapter 7](https://directives.nrcs.usda.gov/sites/default/files2/1712930597/11905.pdf). The relevant shallow/deep conductivity limits are selected by profile depth. Texture alone is not used to assign HSG. Dual HSG defaults to undrained D unless adequate drainage is explicitly documented.

The land-cover and soil-group crosswalk maps WorldCover classes to representative TR-55 cover types. It uses screening proxies for wetlands, mangroves, moss and ice. Pavement uses CN 98, and the five-day moisture adjustment applies to the unpaved loss curve. The model evaluates runoff separately for each fraction and weights those runoff depths by area. It treats pavement runoff as available for surface routing within its model cell or polygon. Imperviousness defaults and the five-day rainfall thresholds are scenario assumptions that need local calibration. [HEC-HMS TR-55 curve-number tables](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/cn-tables) · [HEC-RAS guidance on separate paved and pervious runoff](https://www.hec.usace.army.mil/confluence/rasdocs/r2dum/6.0/developing-a-terrain-model-and-geospatial-layers/infiltration-methods)

The terrain water balance reports rainfall volume, estimated rainfall losses, and generated runoff over the valid DEM domain. It then reconciles runoff with boundary outflow, drainage and remaining surface storage. The map's flood area and exposure use the selected reporting footprint. Polygon-mode volumes sum over mapped hazard shapes, where overlaps can inflate totals.

## Time-dependent rainfall

Choose a uniform or early/middle/late peak scenario, or upload a CSV with consecutive rain_mm and interval_h columns. rain_mm is depth during the interval, not intensity or cumulative rainfall. CSV totals and duration override the amount/duration sliders. Irregular interval lengths are supported; invalid, missing, negative, or nonfinite inputs are rejected.

examples/rainfall_uniform_150mm_6h.csv and examples/rainfall_burst_150mm_6h.csv both contain 150 mm over six hours. Fixed-CN event runoff has the same total volume, but its timing and routed peak differ. Cumulative excess differences follow the [HEC-HMS SCS-CN event formulation](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/canopy-surface-infiltration-and-runoff-volume/infiltration/scs-curve-number-loss-model); losses are not reset each interval. SCS-CN itself remains a cumulative event-loss model, not intensity-sensitive Green–Ampt infiltration.

## Exposure and independent validation

flood_model.py centralizes the 0.05 m map/area threshold and the 0.10 m population-exposure threshold. Affected population and exposure sensitivity use the same depth surface and disjoint population raster cells. Shallow modeled cells remain distinguishable from cells outside terrain coverage. Exposure is unknown outside DEM coverage; those people are not labeled dry or affected.

Sensitivity is reported at 0.05/0.10/0.30/0.50 m as illustrative thresholds, not universal damage cutoffs. The population source is a 2026 estimate, so counts should not be interpreted as observed disaster impacts. Existing baseline area statistics retain source polygon areas and may count overlaps; terrain area uses nonoverlapping reporting cells.

For terrain mode, provide a single-band independent observed-depth GeoTIFF for the same event under Advanced model settings. Validation excludes nodata/negative/missing observations and uses the common valid DEM/reporting footprint. IoU/CSI, depth MAE, and RMSE are reported for both the upgraded surface and preserved baseline. IoU and CSI are the same binary inundation score; scores with no wet union remain undefined. Nearest-neighbor alignment is used, so observation resolution and grid alignment limit comparisons.

No observed flood event has been downloaded or used to establish predictive accuracy. Terrain-to-baseline comparisons use a common coverage mask rather than comparing whole-region baseline population with a partial DEM domain.

Downloads in the app include rainfall intervals, the runoff hydrograph, sensitivity counts, and a peak-depth GeoTIFF with -9999 nodata outside terrain coverage. A maximum-depth map summarizes different peak times across cells, not one simultaneous water surface.

## PROJ database repair

geo_runtime.py restores Rasterio's matching bundled proj.db and GDAL data paths in each Streamlit worker thread and during raster operations. This repairs a missing search path after hot reload or an invalid inherited PROJ environment without changing global Windows environment variables. See [Rasterio's PROJ FAQ](https://rasterio.readthedocs.io/en/stable/faq.html) and [PROJ's resource search paths](https://proj.org/en/stable/resource_files.html). If the actual proj.db file is missing from the installed package, the app reports that Rasterio must be reinstalled in the project environment.

## Verification

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/check_bundled_terrain.py --output reports/bundled_terrain_check.json
~~~

The suite checks the captured baseline, scalar/vector agreement, partial effective CN input, AMC boundaries, rainfall totals, storm timing, reservoir conservation, raster alignment and encodings, D8 cycles, 2D lateral spreading and adaptive steps, terrain water balance, depression diagnostics, roughness assumptions, dynamic snapshots and durations, continuous severity summaries, scenario comparisons, exposure thresholds, missing coverage, GeoTIFF exports, PROJ path recovery, map choices, observed-depth validation, and rainfall/runoff plots with peak-lag uncertainty.

The bundled DEM smoke check exercises the 2D screening route and uses local downloaded inputs when available. --assumed-inputs reproduces the assumption-only run. reports/bundled_terrain_check.json is a conservation check, not an observed accuracy assessment. It requires the DEM LFS object to be restored first.
