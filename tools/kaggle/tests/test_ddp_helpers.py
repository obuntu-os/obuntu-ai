"""Pure-Python/numpy tests for the DDP, sampling, packing and data-pipeline helpers (no torch needed)."""
from __future__ import annotations

import io
import pathlib
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import grounder_scratch_train as GS  # noqa: E402
import s2_scratch_train as S2  # noqa: E402

BOTH = (S2, GS)


class LaunchTests(unittest.TestCase):
    def test_dist_env_defaults_and_values(self) -> None:
        for m in BOTH:
            self.assertEqual(m.dist_env({}), (0, 0, 1))
            self.assertEqual(m.dist_env({"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"}), (1, 1, 2))

    def test_should_relaunch(self) -> None:
        for m in BOTH:
            self.assertTrue(m.should_relaunch(2, {}))
            self.assertTrue(m.should_relaunch(4, {"KAGGLE_WORKING": "/x"}))
            self.assertFalse(m.should_relaunch(1, {}))
            self.assertFalse(m.should_relaunch(0, {}))
            self.assertFalse(m.should_relaunch(2, {"LOCAL_RANK": "0"}))  # already a torchrun worker
            self.assertFalse(m.should_relaunch(2, {"OBUNTU_NO_DDP": "1"}))

    def test_launch_command(self) -> None:
        for m in BOTH:
            cmd = m.ddp_launch_command("python3", "/w/train.py", 2, ["--x", "1"])
            self.assertEqual(
                cmd,
                ["python3", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "/w/train.py", "--x", "1"],
            )

    def test_per_rank_batch_keeps_per_gpu_batch(self) -> None:
        for m in BOTH:
            self.assertEqual(m.per_rank_batch(32, 2), 16)
            self.assertEqual(m.per_rank_batch(48, 2), 24)
            self.assertEqual(m.per_rank_batch(16, 1), 16)
            self.assertEqual(m.per_rank_batch(1, 2), 1)  # never zero
            self.assertEqual(m.per_rank_batch(33, 2), 16)  # global batch rounds down to a multiple of world

    def test_loader_workers(self) -> None:
        self.assertEqual(GS.loader_workers(1, cpu_count=4), 4)
        self.assertEqual(GS.loader_workers(2, cpu_count=4), 2)
        self.assertEqual(GS.loader_workers(1, cpu_count=64), 4)
        self.assertEqual(GS.loader_workers(2, cpu_count=1), 1)


class SamplingTests(unittest.TestCase):
    def test_ranks_are_disjoint_within_every_step_and_cover_the_epoch(self) -> None:
        for m in BOTH:
            n, bs, world = 103, 4, 2
            per = [m.rank_epoch_indices(n, bs, r, world, epoch=3, seed=9) for r in range(world)]
            self.assertEqual(len(per[0]), len(per[1]))
            self.assertEqual(len(per[0]), m.steps_per_epoch(n, bs, world) * bs)
            for step in range(m.steps_per_epoch(n, bs, world)):
                a = set(per[0][step * bs : (step + 1) * bs].tolist())
                b = set(per[1][step * bs : (step + 1) * bs].tolist())
                self.assertFalse(a & b)
            allidx = np.concatenate(per)
            self.assertEqual(len(set(allidx.tolist())), len(allidx))  # no repeats inside an epoch
            self.assertTrue(((allidx >= 0) & (allidx < n)).all())

    def test_world_one_is_a_plain_permutation(self) -> None:
        idx = S2.rank_epoch_indices(40, 8, 0, 1, epoch=0, seed=1)
        self.assertEqual(sorted(idx.tolist()), list(range(40)))

    def test_deterministic_and_epoch_dependent(self) -> None:
        a = S2.rank_epoch_indices(100, 5, 1, 2, epoch=2, seed=4)
        b = S2.rank_epoch_indices(100, 5, 1, 2, epoch=2, seed=4)
        c = S2.rank_epoch_indices(100, 5, 1, 2, epoch=3, seed=4)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_tiny_dataset_still_gives_equal_steps(self) -> None:
        for r in range(2):
            idx = S2.rank_epoch_indices(3, 4, r, 2, epoch=0, seed=0)
            self.assertEqual(len(idx), 4)
            self.assertTrue(((idx >= 0) & (idx < 3)).all())
        self.assertEqual(S2.steps_per_epoch(3, 4, 2), 1)

    def test_grounder_sampler_yields_epoch_tagged_indices(self) -> None:
        sam = GS.RankEpochSampler(50, 4, rank=1, world=2, seed=42)
        sam.set_epoch(5)
        got = list(sam)
        self.assertEqual(len(got), len(sam))
        self.assertTrue(all(e == 5 for e, _ in got))
        expect = GS.rank_epoch_indices(50, 4, 1, 2, 5, 42).tolist()
        self.assertEqual([i for _, i in got], expect)


class PackingTests(unittest.TestCase):
    @staticmethod
    def _old_loop(docs: list[list[int]], eos: int, seq_len: int, cap: int) -> np.ndarray:
        ids: list[int] = []
        for d in docs:
            ids.extend(d)
            ids.append(eos)
            if len(ids) >= cap:
                break
        n_blk = len(ids) // seq_len
        return np.asarray(ids[: n_blk * seq_len], dtype=np.int32).reshape(n_blk, seq_len)

    def test_matches_the_old_per_document_loop(self) -> None:
        rnd = random.Random(0)
        docs = [[rnd.randrange(5, 100) for _ in range(rnd.randrange(1, 40))] for _ in range(200)]
        for cap in (50, 400, 10_000_000):
            chunks = [docs[i : i + 7] for i in range(0, len(docs), 7)]
            got = S2.pack_encoded(iter(chunks), eos_id=2, seq_len=16, cap_tokens=cap)
            self.assertTrue(np.array_equal(got, self._old_loop(docs, 2, 16, cap)), cap)
            self.assertEqual(got.dtype, np.int32)

    def test_stops_pulling_chunks_after_the_cap(self) -> None:
        pulled = []

        def gen():
            for i in range(100):
                pulled.append(i)
                yield [[7] * 10 for _ in range(10)]

        S2.pack_encoded(gen(), eos_id=2, seq_len=8, cap_tokens=300)
        self.assertLess(len(pulled), 10)

    def test_empty_and_short_inputs(self) -> None:
        self.assertEqual(S2.pack_encoded(iter([]), 2, 8, 100).shape, (0, 8))
        self.assertEqual(S2.pack_encoded(iter([[[1, 2]]]), 2, 8, 100).shape, (0, 8))

    def test_blocks_fit_on_gpu(self) -> None:
        small = np.zeros((1000, 512), dtype=np.int32)  # 2 MB
        big = np.zeros((600_000, 512), dtype=np.int32)  # ~1.2 GB
        self.assertTrue(S2.blocks_fit_on_gpu(small, small))
        self.assertFalse(S2.blocks_fit_on_gpu(small, big))
        # the real worst case: 30M + 10M int32 tokens = 160 MB
        self.assertLessEqual((30_000_000 + 10_000_000) * 4, S2.GPU_BLOCKS_LIMIT_BYTES)


class GrounderSampleTests(unittest.TestCase):
    @staticmethod
    def _jpeg(w: int, h: int) -> bytes:
        from PIL import Image

        arr = np.random.RandomState(1).randint(0, 255, size=(h, w, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    def setUp(self) -> None:
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        self.w, self.h = 64, 48
        self.items = [
            {"jpg": self._jpeg(self.w, self.h), "text": "Save", "bbox": (0.2, 0.3, 0.4, 0.5), "app": "x"},
            {"jpg": self._jpeg(self.w, self.h), "text": "Open file", "bbox": (0.5, 0.5, 0.9, 0.8), "app": "x"},
        ]

    def test_sample_is_uint8_hwc_with_gpu_side_normalisation(self) -> None:
        ds = GS.GroundDataset(self.items, False, self.w, self.h, self.w // 4, self.h // 4)
        s = ds[0]
        self.assertEqual(s["img"].dtype, np.uint8)
        self.assertEqual(s["img"].shape, (self.h, self.w, 3))
        self.assertTrue(s["img"].flags.writeable)
        self.assertEqual(float(s["jit"]), 1.0)  # no jitter when not augmenting
        self.assertEqual(s["tok"].shape, (GS.MAX_TEXT_LEN,))
        self.assertEqual(s["hm"].shape, (self.h // 4, self.w // 4))
        self.assertEqual(float(s["hm"][int(s["iy"]), int(s["ix"])]), 1.0)
        # the host copy carries the raw pixels: normalisation is (x/255 - 0.5) * 2 on the device
        from PIL import Image

        ref = np.asarray(Image.open(io.BytesIO(self.items[0]["jpg"])).convert("RGB"))
        self.assertTrue(np.array_equal(s["img"], ref))

    def test_augmentation_is_reproducible_per_epoch_and_index(self) -> None:
        ds = GS.GroundDataset(self.items, True, self.w, self.h, self.w // 4, self.h // 4, seed=42)
        a, b = ds[(1, 0)], ds[(1, 0)]
        self.assertTrue(np.array_equal(a["img"], b["img"]))
        self.assertEqual(float(a["jit"]), float(b["jit"]))
        self.assertTrue(np.array_equal(a["wh"], b["wh"]))
        outs = {(float(ds[(e, 1)]["wh"][0]), float(ds[(e, 1)]["jit"])) for e in range(1, 30)}
        self.assertGreater(len(outs), 1)  # augmentation actually varies across epochs

    def test_augmented_box_stays_inside_the_image(self) -> None:
        ds = GS.GroundDataset(self.items, True, self.w, self.h, self.w // 4, self.h // 4)
        for e in range(1, 40):
            s = ds[(e, 0)]
            self.assertTrue(0 <= int(s["ix"]) < self.w // 4 and 0 <= int(s["iy"]) < self.h // 4)
            self.assertTrue((s["off"] >= 0).all() and (s["off"] <= 1).all())


if __name__ == "__main__":
    unittest.main()
