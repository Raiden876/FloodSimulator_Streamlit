"""Exercise app branches with small real raster fixtures; no server or browser."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "flood-simulator-mpl"))
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
from streamlit.testing.v1 import AppTest

import simulator
from terrain_model import RasterGrid, load_runoff_grid, build_flow_network, land_cover_roughness_grid
from test_terrain_model import write_raster


class AppTests(unittest.TestCase):
    def test_terrain_is_preferred_only_when_a_real_dem_is_available(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dem.tif"
            path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 12\n")
            self.assertEqual(simulator._preferred_model_mode(path), simulator.MODEL_MODES[1])
            grid = RasterGrid((2, 2), from_origin(300000., 1620000., 120., 120.))
            write_raster(path, np.zeros(grid.shape), grid)
            self.assertEqual(simulator._preferred_model_mode(path), simulator.MODEL_MODES[2])

    def test_depth_severity_and_robust_depth_summary_are_continuous(self):
        self.assertEqual(simulator.depth_severity_class(.05), "Minimal (<0.10 m)")
        self.assertEqual(simulator.depth_severity_class(.2), "Shallow (0.10–0.30 m)")
        self.assertEqual(simulator.depth_severity_class(1.5), "Very high (1.00–2.00 m)")
        self.assertEqual(simulator.depth_severity_class(2.1), "Extreme (>2.00 m)")
        stats = simulator._depth_summary_values([.05, .2, .4, .8, 1.2], [.01] * 5)
        self.assertAlmostEqual(stats["flooded_area_sqkm"], .05)
        self.assertAlmostEqual(stats["p90_depth_m"], 1.08)
        self.assertAlmostEqual(stats["p95_depth_m"], 1.14)
        bands = simulator._severity_area_summary([.05, .2, .4, .8, 1.2], [.01] * 5)
        self.assertAlmostEqual(bands.area_sqkm.sum(), .05)

    def test_scenario_comparison_preserves_csv_timing_shape(self):
        event = simulator.RainfallEvent((10., 30., 20.), (.5, 1., 1.5))
        scaled = simulator._comparison_rainfall_event(120., event, "CSV time series")
        self.assertAlmostEqual(scaled.total_mm, 120.)
        self.assertEqual(scaled.interval_h, event.interval_h)
        np.testing.assert_allclose(np.asarray(scaled.rain_mm) / 2., [10., 30., 20.])

    def test_model_choices_and_terrain_exports_render(self):
        with tempfile.TemporaryDirectory() as folder:
            grid = RasterGrid((5, 7), from_origin(300000., 1620000., 120., 120.))
            dem = np.tile(np.arange(7., 0., -1.) * 3., (5, 1))
            dem_path = Path(folder) / "dem.tif"
            write_raster(dem_path, dem, grid)
            population_path = Path(folder) / "population.tif"
            write_raster(population_path, np.full(grid.shape, 10.), grid)
            geometries = [box(300000., 1619400., 300360., 1620000.), box(300360., 1619400., 300840., 1620000.)]
            hazards = gpd.GeoDataFrame({"site_name": ["Metro Manila"] * 2, "Var": [1, 3],
                                        "hazard_level": ["Low", "High"], "base_depth_m": [.25, 2.],
                                        "CN_base": [78., 98.], "area_sqkm": [.216, .288],
                                        "population_estimate": [150., 200.], "source_return_period_yr": [25, 25]},
                                       geometry=geometries, crs=grid.crs).to_crs(simulator.DATA_CRS)
            boundaries = gpd.GeoDataFrame({"site_name": ["Metro Manila"], "boundary_name": ["Metro Manila"]},
                                          geometry=[box(300000., 1619400., 300840., 1620000.)],
                                          crs=grid.crs).to_crs(simulator.DATA_CRS)
            def terrain_inputs(dem_path, resolution_m, inputs, file_key, use_spatial_roughness=True):
                cn, paved, drainage, metadata = load_runoff_grid(grid, inputs)
                roughness, roughness_metadata = land_cover_roughness_grid(grid, inputs, valid_mask=np.isfinite(dem))
                roughness_metadata["applied"] = bool(use_spatial_roughness)
                metadata["manning_roughness"] = roughness_metadata
                return grid, dem, cn, paved, drainage, metadata, build_flow_network(dem, grid), roughness
            def select(app, label, choice):
                next(widget for widget in app.selectbox if widget.label == label).select(choice)
            def apply_settings(app):
                next(widget for widget in app.button if widget.label == "Apply settings").click()
                app.run()
            with patch.object(simulator, "load_data", return_value=hazards), \
                 patch.object(simulator, "find_population_raster", return_value=population_path), \
                 patch.object(simulator, "load_population_exposure", side_effect=lambda data, _: data), \
                 patch.object(simulator, "load_boundary_data", return_value=boundaries), \
                 patch.object(simulator, "_physical_inputs_defaults", return_value=(simulator.PhysicalInputs(), "")), \
                 patch.object(simulator, "_terrain_inputs_cached", side_effect=terrain_inputs), \
                 patch.object(simulator, "st_folium", return_value=None) as render_map:
                app = AppTest.from_string("import simulator; simulator.run_app()", default_timeout=30).run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                headings = [element.proto.body for element in app.get("html")]
                self.assertTrue(any("<h1>Metro Manila</h1>" in section for section in headings))
                self.assertTrue(any("<h2>Flood Simulator</h2>" in section for section in headings))
                upload_target = next(widget for widget in app.selectbox if widget.label == "GeoTIFF to upload")
                self.assertEqual(upload_target.value, "DEM")
                upload_session = app.session_state["floodsim_upload_session_id"]
                upload_cache = Path(tempfile.gettempdir()) / "flood-simulator-uploads" / upload_session
                self.assertTrue(upload_cache.is_dir())
                self.assertEqual(len(app.metric), 4)
                self.assertEqual(len(app.tabs), 0)
                self.assertEqual(len(app.dataframe), 0)  # Details are lazy and collapsed.
                rainfall_input = next(w for w in app.number_input if w.label == "Rainfall (mm)")
                rainfall_input.set_value(0)
                app.run()
                self.assertEqual(app.session_state["applied_storm"][0].total_mm, 150.)
                next(w for w in app.button if w.label == "Run scenario").click()
                app.run()
                self.assertEqual(app.session_state["applied_storm"][0].total_mm, 0.)
                self.assertEqual(next(m.value for m in app.metric if m.label == "Maximum depth"), "0.00 m")
                next(w for w in app.number_input if w.label == "Rainfall (mm)").set_value(150)
                next(w for w in app.button if w.label == "Run scenario").click()
                app.run()
                main_depth = next(m.value for m in app.metric if m.label == "Maximum depth")
                next(w for w in app.button if w.label == "Run scenario comparison").click()
                app.run()
                comparison = next(frame.value for frame in app.dataframe if "Rainfall (mm)" in frame.value)
                comparison_depth = comparison.loc[comparison["Rainfall (mm)"].eq(150.), "Maximum depth (m)"].item()
                self.assertEqual(f"{comparison_depth:.2f} m", main_depth)
                for layer in ["Population density", "Affected population", "Reference hazard map", "Flood depth"]:
                    select(app, "Map layer", layer)
                    app.run()
                    self.assertEqual(len(app.exception), 0, str(app.exception))
                    self.assertEqual(len(app.error), 0, str(app.error))
                    map_html = render_map.call_args.args[0].get_root().render()
                    self.assertNotIn("NOAH", map_html.upper())
                    self.assertIn('"className": "flood-basemap"', map_html)
                    self.assertIn(".flood-basemap .leaflet-tile", map_html)
                    self.assertIn("flood-map-dark", map_html)
                    if layer == "Flood depth":
                        self.assertIn("Mapped water", map_html)
                        self.assertIn(simulator.FLOOD_DEPTH_COLORS[0], map_html)
                    if layer == "Population density":
                        self.assertIn("Population density (people/km²)", map_html)
                app.session_state["storm_analysis"] = True
                app.session_state["population_details"] = True
                app.session_state["model_diagnostics"] = True
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertGreaterEqual(len(app.dataframe), 5)
                self.assertTrue(any(s.value == "Rainfall timing" for s in app.subheader))
                self.assertTrue(any(s.value == "Runoff response" for s in app.subheader))
                select(app, "Simulation method", "Corrected empirical baseline")
                app.run()
                apply_settings(app)
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                select(app, "Site / province", "Metro Manila")
                app.run()
                select(app, "Simulation method", "Terrain inundation (2D screening)")
                next(w for w in app.radio if w.label == "Flood visualization").set_value("Terrain simulation")
                app.session_state["model_diagnostics"] = True
                app.session_state["storm_analysis"] = True
                app.run()
                next(w for w in app.text_input if w.label == "DEM raster path (elevation in metres)").set_value(str(dem_path))
                app.run()
                apply_settings(app)
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                scenario_button = next(w for w in app.button if w.label == "Run scenario comparison")
                scenario_button.click()
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                self.assertTrue(any("Rainfall (mm)" in str(frame.value) for frame in app.dataframe))
                next(w for w in app.radio if w.label == "Terrain depth product").set_value("At a selected time")
                app.run()
                time_slider = next(w for w in app.select_slider if w.label == "Simulation time (elapsed)")
                next(w for w in app.button if w.label == "Play").click()
                app.run()
                self.assertFalse(app.exception, app.exception)
                self.assertTrue(any(w.label == "Pause" for w in app.button))
                self.assertEqual(next(w for w in app.select_slider if w.label == time_slider.label).value,
                                 time_slider.options[0])
                app.run()
                self.assertEqual(next(w for w in app.select_slider if w.label == time_slider.label).value,
                                 time_slider.options[0])
                self.assertEqual(next(m.value for m in app.metric if m.label == "People exposed"), "0")
                def seconds(label):
                    hours, minutes, seconds = map(int, label.split(":"))
                    return hours * 3600 + minutes * 60 + seconds
                app.session_state["terrain_playback_started_at"] -= (
                    900. * seconds(time_slider.options[1]) / seconds(time_slider.options[-1]) + .1
                )
                app.run()
                self.assertEqual(next(w for w in app.select_slider if w.label == time_slider.label).value,
                                 time_slider.options[1])
                next(w for w in app.button if w.label == "Pause").click()
                app.run()
                self.assertTrue(any(w.label == "Play" for w in app.button))
                next(w for w in app.button if w.label == "Play").click()
                app.run()
                self.assertEqual(next(w for w in app.select_slider if w.label == time_slider.label).value,
                                 time_slider.options[1])
                app.session_state["terrain_playback_started_at"] -= 900.
                app.run()
                self.assertFalse(app.exception, app.exception)
                self.assertTrue(any(w.label == "Play" for w in app.button))
                time_slider = next(w for w in app.select_slider if w.label == "Simulation time (elapsed)")
                self.assertEqual(time_slider.value, time_slider.options[-1])
                time_slider.set_value(time_slider.options[0])
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertTrue(any(m.label == "Depth at selected time" for m in app.metric))
                select(app, "Map layer", "Flood duration ≥0.10 m")
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                # Exercise independent validation with a local observation raster.
                observed_path = Path(folder) / "observed.tif"
                write_raster(observed_path, np.full(grid.shape, .1), grid)
                next(w for w in app.text_input if w.label.startswith("Observed flood-depth raster path")).set_value(str(observed_path))
                app.session_state["model_diagnostics"] = True
                app.run()
                apply_settings(app)
                app.session_state["model_diagnostics"] = True
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                self.assertTrue(any(s.value == "Independent observed-depth validation" for s in app.subheader))
                select(app, "Simulation method", "Terrain inundation (D8 comparison)")
                app.run()
                apply_settings(app)
                app.session_state["model_diagnostics"] = True
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                # Missing CSV is a clear request for input, not an app exception.
                select(app, "Rainfall timing", "CSV time series")
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertTrue(any("rainfall CSV" in item.value for item in app.info))

    def test_optional_boundary_and_population_lfs_pointers_are_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pointer_text = "version https://git-lfs.github.com/spec/v1\noid sha256:deadbeef\nsize 123\n"
            population_path = root / "population.tif"
            population_path.write_text(pointer_text)
            boundary_path = root / "ph_boundaries/extracted/PH_Adm3_MuniCities.shp.shp"
            boundary_path.parent.mkdir(parents=True)
            boundary_path.write_text(pointer_text)
            with patch.object(simulator, "POPULATION_RASTER_RELATIVE_PATH", Path("population.tif")):
                with self.assertRaisesRegex(FileNotFoundError, "Population raster is only a Git LFS pointer"):
                    simulator.find_population_raster(root)
            with patch.object(simulator, "BOUNDARY_SHP_RELATIVE_PATH",
                              Path("ph_boundaries/extracted/PH_Adm3_MuniCities.shp.shp")):
                with self.assertRaisesRegex(FileNotFoundError, "Municipal boundaries are only available as a Git LFS pointer"):
                    simulator.find_boundary_shapefile(root)

            local_population = root / simulator.LOCAL_DATA_DIR / "population.tif"
            local_population.parent.mkdir(parents=True)
            grid = RasterGrid((2, 2), from_origin(300000., 1620000., 120., 120.))
            write_raster(local_population, np.full(grid.shape, 10.), grid)
            local_boundary = root / simulator.LOCAL_DATA_DIR / simulator.BOUNDARY_SHP_RELATIVE_PATH
            local_boundary.parent.mkdir(parents=True)
            boundaries = gpd.GeoDataFrame({"site_name": ["Metro Manila"]}, geometry=[
                box(300000., 1619760., 300240., 1620000.)
            ], crs=grid.crs)
            boundaries.to_file(local_boundary)
            with patch.object(simulator, "POPULATION_RASTER_RELATIVE_PATH", Path("population.tif")):
                self.assertEqual(simulator.find_population_raster(root), local_population)
            self.assertEqual(simulator.find_boundary_shapefile(root), local_boundary)
            tiles, peak_density = simulator._population_heatmap_data(
                str(local_population), simulator._boundary_geometry_cache_key(boundaries), boundaries
            )
            self.assertEqual(len(tiles), 1)
            self.assertAlmostEqual(peak_density, 10. / (grid.cell_area_m2 / 1e6), places=3)


if __name__ == "__main__":
    unittest.main()
