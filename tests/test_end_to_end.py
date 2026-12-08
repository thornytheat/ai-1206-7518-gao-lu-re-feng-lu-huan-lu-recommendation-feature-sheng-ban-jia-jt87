"""End-to-end tests for pipeline, CLI subcommands, and ThreadingHTTPServer API."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from blast_stove_feats.cli import main as cli_main
from blast_stove_feats.pipeline import StoveFeaturePipeline
from blast_stove_feats.server import create_server


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "e2e.sqlite3"
        self.export_dir = self.tmp_path / "exports"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_pipeline_demo_and_degraded_end_to_end(self) -> None:
        pipeline = StoveFeaturePipeline(db_path=self.db_path)
        try:
            demo = pipeline.run_demo()
            self.assertEqual(demo["mode"], "demo")
            self.assertEqual(demo["featurized_frame"]["dropped_future_count"], 2)
            self.assertTrue(demo["batch_invariance"]["invariant"])
            self.assertEqual(demo["probe_summary"]["overall_status"], "PASS")
            self.assertTrue(demo["audit_chain"]["valid"])

            degraded = pipeline.run_degraded()
            self.assertEqual(degraded["mode"], "degraded")
            ood_cases = [c for c in degraded["outage_cases"] if c["ood_rejected"]]
            self.assertEqual(len(ood_cases), 1)
            self.assertEqual(degraded["empty_slice_probe"]["overall_status"], "EMPTY_EVAL_SET")
        finally:
            pipeline.close()

    def test_cli_demo_degraded_featurize_contract_probe(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["--db-path", str(self.db_path), "demo"]), 0)
            self.assertEqual(cli_main(["--db-path", str(self.db_path), "degraded"]), 0)
            self.assertEqual(cli_main(["--db-path", str(self.db_path), "featurize"]), 0)
            self.assertEqual(cli_main(["--db-path", str(self.db_path), "contract", "--action", "inspect"]), 0)
            self.assertEqual(
                cli_main(
                    [
                        "--db-path",
                        str(self.db_path),
                        "contract",
                        "--action",
                        "upgrade",
                        "--expected-version",
                        "1",
                        "--ood-threshold",
                        "-0.30",
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "--db-path",
                        str(self.db_path),
                        "contract",
                        "--action",
                        "rollback",
                        "--expected-version",
                        "2",
                        "--target-version",
                        "1",
                    ]
                ),
                0,
            )
            self.assertEqual(cli_main(["--db-path", str(self.db_path), "probe"]), 0)
        self.assertIn('"status": "ok"', buf.getvalue())

    def test_http_server_routes_build_contract_and_export(self) -> None:
        server, state = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            export_dir=self.export_dir,
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(health["payload"]["healthy"])

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                routes = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(len(routes["payload"]["http_routes"]), 10)

            build_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/features/build",
                data=json.dumps(
                    {
                        "furnace_id": "BF2",
                        "stove_id": "BF2-S2",
                        "decision_ts": "2026-12-06T08:30:00Z",
                        "ticks": [
                            {
                                "tick_id": "H1",
                                "schema_version": "v1",
                                "stove_id": "BF2-S2",
                                "timestamp": "2026-12-06T08:20:00Z",
                                "vault_temp_f": 2462.0,
                                "checker_mid_c": 1200.0,
                                "flue_temp_c": 325.0,
                                "wind_press_bar": 4.1,
                            },
                            {
                                "tick_id": "H2-FUTURE",
                                "schema_version": "v3",
                                "stove_id": "BF2-S2",
                                "timestamp": "2026-12-06T08:35:00Z",
                                "dome_temp_c": 1100.0,
                            },
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(build_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                built = json.loads(resp.read().decode("utf-8"))["payload"]
                self.assertEqual(built["accepted_tick_count"], 1)
                self.assertEqual(built["dropped_future_count"], 1)

            export_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/audit/export",
                data=json.dumps({"filename": "e2e_audit.json"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(export_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                exp = json.loads(resp.read().decode("utf-8"))["payload"]
                self.assertEqual(exp["entries_exported"], 1)
                self.assertTrue((self.export_dir / "e2e_audit.json").is_file())
        finally:
            server.shutdown()
            server.server_close()
            state.pipeline.close()

    def test_http_server_returns_400_on_invalid_inputs_and_dag_cycles(self) -> None:
        server, state = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Malformed JSON
            bad_json = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/features/build",
                data=b"{not-json",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx1:
                urllib.request.urlopen(bad_json, timeout=3)
            self.assertEqual(ctx1.exception.code, 400)

            # 2. Cyclic derived DAG on /api/v1/schema/migrate
            cycle_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/schema/migrate",
                data=json.dumps(
                    {
                        "record": {"tick_id": "X", "schema_version": "v3", "dome_temp_c": 1340.0},
                        "derived_dag": [
                            {"name": "a", "dependencies": ["b"], "op": "sum"},
                            {"name": "b", "dependencies": ["a"], "op": "sum"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx2:
                urllib.request.urlopen(cycle_req, timeout=3)
            self.assertEqual(ctx2.exception.code, 400)

            # 3. Stale contract version upgrade
            stale_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/contract/upgrade",
                data=json.dumps({"expected_version": 99, "patch": {"ood_energy_threshold": -0.2}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx3:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(ctx3.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            state.pipeline.close()

    def test_http_contract_upgrade_invalidates_and_rotates_config_hash(self) -> None:
        server, state = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/contract", timeout=3) as resp:
                c1 = json.loads(resp.read().decode("utf-8"))["payload"]["active"]
            up_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/contract/upgrade",
                data=json.dumps(
                    {
                        "expected_version": 1,
                        "patch": {"calibration_temperature": 1.8},
                        "updated_by": "e2e_test",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(up_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                res = json.loads(resp.read().decode("utf-8"))["payload"]
                self.assertEqual(res["new_version"], 2)
                self.assertNotEqual(res["config_hash"], c1["config_hash"])
        finally:
            server.shutdown()
            server.server_close()
            state.pipeline.close()

    def test_cli_stale_version_returns_nonzero_exit(self) -> None:
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = cli_main(
                [
                    "--db-path",
                    str(self.db_path),
                    "contract",
                    "--action",
                    "upgrade",
                    "--expected-version",
                    "77",
                ]
            )
        self.assertEqual(rc, 1)
        self.assertIn("STALE_CONTRACT_VERSION", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
