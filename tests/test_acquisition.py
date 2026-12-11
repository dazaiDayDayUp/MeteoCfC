from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
import unittest

import numpy as np

from meteocfc.acquisition.__main__ import Controller, partition_cycles, rate_limit_delay
from meteocfc.acquisition.archive import CorruptBundle, Journal, save_bundle, write_manifest
from meteocfc.acquisition.dense_validation import DenseReturnLedger, LAYOUT, REUSABLE, REUSE_INDICES, SHAPE
from meteocfc.acquisition.physical_context import FIELD_ROWS, PhysicalLedger, case_fields, prepare_case, staged_cases
from meteocfc.acquisition.transfer import ARRAY_SHAPE, BudgetReached, ReturnLedger, previous_vpn_charge
from meteocfc.data import RETENTION_PATH, audit_archive, load_sample, protocol_for, read_archive
from meteocfc.training import atomic_json
from meteocfc.windows import cycle_path, frame_minutes, window_origins


class AcquisitionTest(unittest.TestCase):
    def test_retained_training_archive_preserves_validation_and_test(self):
        protocol = protocol_for("hrrr_6h")
        cycles = {"2021010100": "train", "2021010200": "train", "2024010100": "val", "2025010100": "test"}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            retention = root / RETENTION_PATH
            retention.parent.mkdir()
            journal = Journal(root / "bundles.sqlite3")
            for cycle, split in cycles.items():
                minutes = frame_minutes(window_origins(cycle, split, 360))
                frames = np.zeros((len(minutes), 5, 64, 64), dtype=np.float32)
                size, checksum = save_bundle(root / cycle_path(cycle, split), frames)
                journal.received(cycle, minutes, size, checksum, 0)
            write_manifest(root, protocol, cycles, 360, journal, {"train": 2, "val": 1, "test": 1})
            journal.db.close()
            original = read_archive(root, expected_cycles=cycles)
            retired = "2021010200"
            atomic_json(retention, {"archive_sha256": original.fingerprint, "cohort_sha256": "approved-cohort",
                                    "removed_training_cycles": [retired]})
            (root / cycle_path(retired, "train")).unlink()
            retained = read_archive(root, expected_cycles=cycles)
            self.assertEqual(retained.fingerprint, original.fingerprint)
            self.assertEqual(retained.samples["val"], original.samples["val"])
            self.assertEqual(retained.samples["test"], original.samples["test"])
            self.assertEqual([s.cycle for s in retained.samples["train"]], ["2021010100"])
            retained.samples["val"][0].path.unlink()
            with self.assertRaisesRegex(ValueError, "Samples on disk"):
                read_archive(root, expected_cycles=cycles)

    def test_retired_sources_keep_vpn_charges_without_double_counting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "six_hour"
            active = root / "six_hour_physical_context"
            old = root / "six_hour_aux"
            archived = base / ".pipeline/retired_sources" / old.name
            for path in (archived, active / ".pipeline", old / ".pipeline"):
                path.mkdir(parents=True)
                atomic_json(path / "ledger.json", {"charged": 100})
            status = {"prior_vpn_bytes": 10, "charged_bytes": 20, "budget_reserve_bytes": 5}
            self.assertEqual(previous_vpn_charge(base, active, status), 135)
            (old / ".pipeline/ledger.json").unlink()
            self.assertEqual(previous_vpn_charge(base, active, status), 135)

    def test_physical_context_wire_order_and_reused_fields(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pipeline = root / ".pipeline"
            pipeline.mkdir()
            case = {"split": "train", "cycle": "2023010100"}
            fields = case_fields(case["split"])
            original = root / "previous.npy"
            np.save(original, np.full((1, *FIELD_ROWS), 1042., dtype="<f4"), allow_pickle=False)
            source = [(original, sha256(original.read_bytes()).hexdigest(), (fields[0],))]
            planned = prepare_case(case["split"], case["cycle"], source)
            self.assertNotIn(fields[0], planned["wire_fields"])
            self.assertEqual(planned["wire_fields"][0][1], 15)
            ledger = PhysicalLedger(root, pipeline, 20_500_000_000, 9_650_000_000)
            wire = np.stack([np.full(FIELD_ROWS, fields.index(key), dtype="<f4") for key in planned["wire_fields"]])
            stream = BytesIO()
            np.save(stream, wire, allow_pickle=False)
            message = stream.getvalue()
            ledger.save(planned, message, {"sha256": sha256(message).hexdigest(), "size": 456_000})
            self.assertTrue(ledger.validated(case))
            result = np.load(root / "train" / f"{case['cycle']}.npy", allow_pickle=False)
            self.assertEqual(result[:, 0, 0].tolist(), [1042., *range(1, len(fields))])

    def test_physical_context_stage_preserves_training_order_and_all_validation_cases(self):
        plan = {"train": ["t01", "t02", "t03", "t04"], "val": ["v01", "v02"]}
        picked = staged_cases(plan, 3)
        self.assertEqual([cycle for split, cycle in picked if split == "train"], plan["train"][:3])
        self.assertCountEqual([cycle for split, cycle in picked if split == "val"], plan["val"])

    def test_dense_validation_ledger_reuses_verified_tail_and_verifies_merged_payload(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            site = root / "dense"
            pipeline = site / ".pipeline"
            pipeline.mkdir(parents=True)
            source = root / "auxiliary"
            (source / "val").mkdir(parents=True)
            cycle = "2024010100"
            original = np.broadcast_to(np.arange(ARRAY_SHAPE[0], dtype="<f4")[:, None, None], ARRAY_SHAPE)
            source_path = source / "val" / f"{cycle}.npy"
            np.save(source_path, original, allow_pickle=False)
            case = {"cycle": cycle, "split": "val", "reuse_sha256": sha256(source_path.read_bytes()).hexdigest(),
                    "layout": {m: values for m, values in LAYOUT.items() if m not in REUSABLE}}
            ledger = DenseReturnLedger(site, pipeline, 1_000_000, 20_500_000_000, source)
            out = BytesIO()
            new = np.zeros(ledger.return_shape(case), dtype="<f4")
            np.save(out, new, allow_pickle=False)
            payload = out.getvalue()
            ledger.save(case, payload, {"sha256": sha256(payload).hexdigest(), "size": 321_000})
            self.assertTrue(ledger.validated(case))
            merged = np.load(site / "val" / f"{cycle}.npy", allow_pickle=False)
            self.assertEqual(merged.shape, SHAPE)
            np.testing.assert_array_equal(merged[:len(new)], new)
            np.testing.assert_array_equal(merged[len(new):], original[list(REUSE_INDICES)])

    def test_auxiliary_budget_and_checksum_survive_resume(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pipeline = root / ".pipeline"
            pipeline.mkdir()
            ledger = ReturnLedger(root, pipeline, 30_000, 90_000)
            ledger.charge(16_000)
            with self.assertRaises(BudgetReached):
                ledger.charge(15_000)
            stream = BytesIO()
            np.save(stream, np.zeros(ARRAY_SHAPE, dtype="<f4"), allow_pickle=False)
            payload = stream.getvalue()
            case = {"split": "train", "cycle": "2021010100"}
            ledger.save(case, payload, {"sha256": sha256(payload).hexdigest(), "size": 4000})
            resumed = ReturnLedger(root, pipeline, 30_000, 90_000)
            self.assertTrue(resumed.validated(case))
            self.assertEqual(resumed.state["charged"], 16_000)
            (root / "train/2021010100.npy").write_bytes(b"corrupt")
            self.assertFalse(resumed.validated(case))

    def test_cloud_launch_honors_retry_after(self):
        headers = Message()
        self.assertEqual(rate_limit_delay(HTTPError("https://example.com", 429, "", headers, None), 30), 60)
        headers["Retry-After"] = "120"
        self.assertEqual(rate_limit_delay(HTTPError("https://example.com", 429, "", headers, None), 30), 120)
        headers.replace_header("Retry-After", "Thu, 01 Jan 1970 00:02:00 GMT")
        self.assertEqual(rate_limit_delay(HTTPError("https://example.com", 429, "", headers, None), 30), 90)
        self.assertEqual(rate_limit_delay(HTTPError("https://example.com", 503, "", headers, None), 30), 0)

    def test_parallel_partition_and_shared_vpn_limit(self):
        cycles = list(range(19))
        parts = partition_cycles(cycles, 16)
        self.assertEqual(len(parts), 16)
        assigned = [cycle for part in parts for cycle in part]
        self.assertEqual(sorted(assigned), cycles)
        with TemporaryDirectory() as folder:
            controller = Controller.__new__(Controller)
            controller.journal = Journal(Path(folder) / "checkpoint.sqlite3")
            controller.lock = controller.journal.lock
            controller.charge = 0
            controller.limit = 1000
            with ThreadPoolExecutor(max_workers=16) as lanes:
                accepted = list(lanes.map(controller.reserve_transfer, [100] * 24))
            self.assertEqual(sum(accepted), 10)
            self.assertEqual(controller.journal.counter("wire_reserved"), 1000)
            controller.journal.db.close()

    def test_rolling_windows_reuse_cycle_frames_and_resume_journal(self):
        protocol = protocol_for("hrrr_6h")
        self.assertEqual(window_origins("2023123115", "train", 720), (360, 420))
        cycles = {"2021010100": "train", "2024010100": "val", "2025010100": "test"}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / ".pipeline"
            work.mkdir()
            journal = Journal(work / "checkpoint.sqlite3")
            journal.count("wire_reserved", 500)
            for cycle, split in cycles.items():
                minutes = frame_minutes(window_origins(cycle, split, 720))
                values = np.broadcast_to(
                    (np.array(minutes, dtype=np.float32) + (0 if split == "train" else 1_000))
                    .reshape(-1, 1, 1, 1),
                    (len(minutes), 5, 64, 64),
                ).copy()
                size, checksum = save_bundle(root / cycle_path(cycle, split), values)
                journal.received(cycle, minutes, size, checksum, 500)
            journal.db.close()
            recovered = Journal(work / "checkpoint.sqlite3")
            self.assertEqual(recovered.counter("wire_reserved"), 500)
            manifest = write_manifest(root, protocol, cycles, 720, recovered, {"train": 7, "val": 1, "test": 1})
            self.assertEqual(manifest["actual_cycle_count"], 3)
            self.assertEqual(manifest["actual_count"], 9)
            archive = read_archive(root, expected_cycles=cycles, protocol=protocol)
            first, last = archive.samples["train"][0], archive.samples["train"][-1]
            self.assertEqual(first.path, last.path)
            history, future = load_sample(last, verify=True)
            self.assertEqual(history[:, 0, 0, 0].tolist(), list(range(360, 721, 60)))
            self.assertEqual(future[:, 0, 0, 0].tolist(), [735, 750, 765, 780])
            stats = audit_archive(archive, 2)
            minutes = frame_minutes(window_origins(first.cycle, "train", 720))
            self.assertEqual(stats.values_per_channel, len(minutes) * 64 * 64)
            self.assertAlmostEqual(stats.mean[0], float(np.mean(minutes)))
            recovered.db.close()

    def test_expand_existing_bundle_requests_only_missing_frames(self):
        cycle = "2021010100"
        with TemporaryDirectory() as folder:
            controller = Controller.__new__(Controller)
            controller.root = Path(folder)
            controller.cycles = {cycle: "train"}
            controller.journal = Journal(controller.root / "checkpoint.sqlite3")
            self.addCleanup(controller.journal.db.close)
            controller.set_origin(660)
            old_minutes = controller.leads[cycle]
            old = np.stack([np.full((5, 64, 64), minute, dtype=np.float32) for minute in old_minutes])
            path = controller.local_path(cycle)
            size, checksum = save_bundle(path, old)
            controller.journal.received(cycle, old_minutes, size, checksum, 450)

            controller.set_origin(720)
            requested = controller.requested(cycle)
            self.assertEqual(requested, (735, 750, 765, 780))
            self.assertFalse(controller.complete(cycle))
            extra = {minute: np.full((5, 64, 64), minute, dtype=np.float32) for minute in requested}
            with path.open("ab") as stream:
                stream.write(b"bad")
            with self.assertRaises(CorruptBundle):
                controller.merge_bundle(cycle, extra, 70)
            save_bundle(path, old)
            controller.journal.received(*controller.merge_bundle(cycle, extra, 70))
            self.assertTrue(controller.complete(cycle))
            self.assertEqual(controller.journal.done[cycle][3], 520)
            combined = np.load(path, allow_pickle=False)
            np.testing.assert_array_equal(combined[:len(old)], old)
            self.assertEqual(combined[-4:, 0, 0, 0].tolist(), list(requested))
