"""Independent consumers: compare configuration plans with measured inputs."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reproduce import ROOT, verify_inputs
from profiles.analysis import load_profiles


class CrossChecks(unittest.TestCase):
    def test_changed_or_unlisted_measurements_are_not_replayed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            f = root / "sample/data/values.json"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"[1]")
            (root / "inputs.sha256.json").write_text(
                json.dumps({"sample/data/values.json": hashlib.sha256(b"[1]").hexdigest()})
            )
            f.write_bytes(b"[2]")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_inputs(root)
            f.rename(f.with_name("other.json"))
            with self.assertRaisesRegex(ValueError, "Missing or extra"):
                verify_inputs(root)

    def test_profile_shapes_match_measurements(self):
        profiles = load_profiles(ROOT / "profiles/data")
        ledger = json.loads((ROOT / "ai/data/measurements.json").read_bytes())
        rows = {row["name"]: row for row in ledger["team"]}
        for name, point in [
            ("ai-btc-reference", ledger["organizer_reference"]),
            ("ai-team-direct", rows["presentation"]),
            ("ai-team-managed", rows["sweep-n38-chunk4096"]),
        ]:
            config = profiles[name]
            prefill = config["serving"]["prefill_effective"]
            decode = [worker for worker in config["workers"] if worker["mode"] == "decode"]
            self.assertEqual(config["benchmark"]["concurrency"], point["concurrency"])
            self.assertEqual(prefill["chunked_prefill_size"], point["chunk"])
            self.assertEqual(prefill["max_prefill_tokens"], point["max_prefill"])
            self.assertEqual(len(decode), point["decode_workers"])
            self.assertEqual(
                {d["max_running_requests"] for d in decode}, {point["decode_cap_per_worker"]}
            )
            self.assertEqual(config["lifecycle"]["pair_warmup"], "lifecycle" in point)
        for stem, source in [("stock", "gadi"), ("agglomerator", "gamg")]:
            runs = json.loads((ROOT / f"hpc/data/{source}_runs.json").read_bytes())["runs"]
            for run in runs:
                if run.get("binding_requested") == "none":
                    continue
                profile = profiles[f"hpc-gadi-{stem}-{run['nodes']}node"]
                self.assertEqual(profile["resources"]["ranks"], run["ranks"])
                self.assertEqual(profile["resources"]["steps"], run["steps"])
                if stem == "agglomerator":
                    self.assertEqual(
                        run["activation"]["masters_observed"], list(range(0, run["ranks"], 104))
                    )
