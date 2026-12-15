"""Full candidate-set parity and independent work checks for scoped computation."""

import json
from pathlib import Path
import tempfile
import os
import unittest

from evidenweft_runtime import compute_relations, index_full_source, resolve_visureach_runtime
from evidenweft_runtime.demand import bind_source, write_json
from evidenweft_runtime.indexing import index_demand_source
from evidenweft_runtime.resampling import demand_inventory, native_inventory
from test_unified_runtime import _generate_synthetic_clip


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class DemandRuntimeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("EVIDENWEFT_VISUREACH_RUNTIME"), "set EVIDENWEFT_VISUREACH_RUNTIME")
    def test_parity_and_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = _generate_synthetic_clip(root / "scope.mp4")
            runtime = resolve_visureach_runtime()
            stream, clock, pool = bind_source(video)
            bounds = [clock[4]["pts"], clock[10]["pts"]]
            lo, hi = bounds
            baseline = root / "baseline"
            index_full_source(video, baseline, runtime_root=runtime)
            compute_relations(video, baseline, runtime_root=runtime)
            original = read(baseline / "catalog.json")["frames"]
            routes = read(baseline / "routes.json")

            for dimension in ("D1", "D2", "D3", "D4", "D5", "D6"):
                target = root / dimension
                execution = index_demand_source(video, target, runtime_root=runtime, source_binding=(stream, clock),
                                                dimensions=[dimension], bounds_pts=bounds, cache_dir=root / "cache")
                expected = [n for r in original if lo <= r["pts"] <= hi
                            for n in r["nominations"] if n["dimension_id"] == dimension]
                actual = [n for r in read(target / "catalog.json")["frames"] for n in r["nominations"]]
                self.assertEqual(actual, expected)
                self.assertEqual(execution["stage_counts"]["dimension_windows_computed"], 1)

            r_cache = root / "relation-cache"
            for channel in ("R3", "R4", "R0", "R1", "spatial", "E"):
                out = root / channel
                write_json(out / "manifest.json", {"video_sha256": stream["sha256"], "time_base": stream["time_base"],
                                                  "pool": pool})
                receipt = compute_relations(video, out, runtime_root=runtime, source_binding=(stream, clock),
                                            bounds_pts=bounds, enabled=[channel], root_cache=r_cache,
                                            enabled_evolution_arms=("R3", "R4"))
                actual = read(out / "routes.json")
                def rows(doc):
                    return {r["id"]: r for records in doc["per_pts"].values() for r in records
                            if r["channel"] == channel and r["pts"][0] <= hi and r["pts"][1] >= lo}
                self.assertEqual(rows(actual), rows(routes))
                if channel == "R4":
                    self.assertGreater(receipt["stage_counts"].get("tracks_reused", 0), 0)
                    self.assertEqual(receipt["raster_emitted_by_decoder"], 0)
                if channel == "spatial":
                    self.assertEqual(actual["domains_by_pts"], {p: r for p, r in routes["domains_by_pts"].items()
                                                               if lo <= int(p) <= hi})
                if channel == "E":
                    normalize = lambda r: {k: v for k, v in r.items()
                                           if k not in ("catalogue_addresses", "catalogue_address_status")}
                    self.assertEqual([normalize(r) for r in actual["evolution"]],
                                     [normalize(r) for r in routes["evolution"] if r["pts"][0] <= hi and r["pts"][-1] >= lo])

            native, _ = native_inventory(video, runtime_root=runtime)
            scoped, _ = demand_inventory(video, (stream, clock), runtime_root=runtime, cache_dir=root / "cache",
                                         bounds_pts=bounds, dimensions=["D2"])
            for row in clock[4:11]:
                p = row["pts"]
                self.assertEqual(scoped["points"][p]["properties"]["D2"], native["points"][p]["properties"]["D2"])
                self.assertEqual(scoped["points"][p]["properties"]["D3"]["state"], "uncomputed")


if __name__ == "__main__":
    unittest.main()
