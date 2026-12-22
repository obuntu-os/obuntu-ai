#!/usr/bin/env python3
"""Tests for shard_corpus.py, token_loader.py, wsd.py, resume.py (stdlib + numpy; torch parts skip without torch)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import pickle
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import resume as R  # noqa: E402
import shard_corpus as SC  # noqa: E402
import token_loader as TL  # noqa: E402
from wsd import WSD  # noqa: E402

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

DOCS = [("document number %d: " % i) + "lorem ipsum dolor sit amet " * (1 + i % 7) for i in range(60)]


def write_jsonl(path: pathlib.Path, docs, key="text") -> pathlib.Path:
    path.write_text("\n".join(json.dumps({key: d}) for d in docs) + "\n", encoding="utf-8")
    return path


def expected_stream(docs, min_chars=0) -> np.ndarray:
    out = []
    for d in docs:
        d = d.strip()
        if len(d) >= min_chars:
            out += list(d.encode()) + [256]
    return np.array(out, dtype=np.uint16)


def shard(out, sources, shard_tokens=500, workers=0, extra=()):
    argv = ["shard", "--out", str(out), "--tokenizer", "byte", "--shard_tokens", str(shard_tokens),
            "--workers", str(workers), "--batch_docs", "7", "--min_chars", "1", *extra]
    for s in sources:
        argv += ["--source", s]
    return run_cli(argv)


def run_cli(argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return SC.main(argv)


def read_source(out: pathlib.Path, name: str) -> np.ndarray:
    man = json.loads((out / "manifest.json").read_text())
    return np.concatenate([np.fromfile(out / s["file"], dtype="<u2") for s in man["shards"] if s["source"] == name])


def make_manifest(root: pathlib.Path, streams: dict[str, int], shard_tokens: int) -> pathlib.Path:
    """Hand-built shards where token i of source k is (i + 30000 k) % 65521 (position-identifying)."""
    shards = []
    for k, (name, total) in enumerate(streams.items()):
        data = ((np.arange(total) + 30_000 * k) % 65521).astype("<u2")
        for i, a in enumerate(range(0, total, shard_tokens)):
            part = data[a:a + shard_tokens]
            f = f"{name}-{i:05d}.u16"
            part.tofile(root / f)
            shards.append({"file": f, "source": name, "index": i, "tokens": len(part), "sha256": "x", "partial": False,
                           "next_row": 0, "next_offset": 0})
    p = root / "manifest.json"
    p.write_text(json.dumps({"version": 1, "tokenizer": {"vocab_size": 65536, "eos_id": 0, "sha256": "t"},
                             "shards": shards}))
    return p


class ShardRoundTrip(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)
        self.web = write_jsonl(self.tmp / "web.jsonl", DOCS)
        chat = [{"system": "be brief", "conversations": [{"from": "user", "value": "hi there"},
                                                         {"from": "assistant", "value": "hello you"}]}] * 5
        self.tools = self.tmp / "tools.jsonl"
        self.tools.write_text("\n".join(json.dumps(c) for c in chat) + "\n")

    def tearDown(self):
        self._td.cleanup()

    def test_round_trip_fixed_size_eos_separated(self):
        out = self.tmp / "o"
        self.assertEqual(shard(out, [f"web=jsonl:{self.web}", f"tools=jsonl:{self.tools}"]), 0)
        man = json.loads((out / "manifest.json").read_text())
        S = man["shard_tokens"]
        self.assertEqual(man["tokenizer"]["eos_id"], 256)
        np.testing.assert_array_equal(read_source(out, "web"), expected_stream(DOCS))
        sizes = [s["tokens"] for s in man["shards"] if s["source"] == "web"]
        self.assertTrue(all(n == S for n in sizes[:-1]) and 0 < sizes[-1] <= S)
        for s in man["shards"]:   # memmap-friendly, sha256 recorded, no absolute paths
            self.assertEqual((out / s["file"]).stat().st_size, 2 * s["tokens"])
            self.assertEqual(s["sha256"], SC.sha256_file(out / s["file"]))
        self.assertNotIn(str(self.tmp), json.dumps(man))
        self.assertEqual(man["totals"]["tokens"], sum(man["totals"]["by_source"].values()))
        self.assertAlmostEqual(sum(man["totals"]["mix"].values()), 1.0, places=4)
        chat = read_source(out, "tools")
        text = bytes(int(t) for t in chat[:chat.tolist().index(256)]).decode()
        self.assertEqual(text, "<|system|>\nbe brief\n<|user|>\nhi there\n<|assistant|>\nhello you")
        self.assertEqual(run_cli(["verify", str(out)]), 0)

    def test_verify_detects_corruption(self):
        out = self.tmp / "o"
        shard(out, [f"web=jsonl:{self.web}"])
        f = out / json.loads((out / "manifest.json").read_text())["shards"][0]["file"]
        b = bytearray(f.read_bytes())
        b[0] ^= 1
        f.write_bytes(bytes(b))
        self.assertEqual(run_cli(["verify", str(out)]), 1)

    def test_deterministic_across_worker_counts(self):
        a, b = self.tmp / "a", self.tmp / "b"
        shard(a, [f"web=jsonl:{self.web}"], workers=0)
        shard(b, [f"web=jsonl:{self.web}"], workers=3)
        self.assertEqual((a / "manifest.json").read_bytes(), (b / "manifest.json").read_bytes())
        for f in sorted(a.glob("*.u16")):
            self.assertEqual(f.read_bytes(), (b / f.name).read_bytes())

    def test_resume_after_crash_and_after_limit_extension(self):
        ref = self.tmp / "ref"
        shard(ref, [f"web=jsonl:{self.web}"])
        want = (ref / "manifest.json").read_bytes()
        # crash: manifest only knows the first two shards, a third file is an orphan on disk
        crash = self.tmp / "crash"
        shard(crash, [f"web=jsonl:{self.web}"])
        m = json.loads((crash / "manifest.json").read_text())
        m["shards"] = m["shards"][:2]
        m["sources"]["web"]["exhausted"] = False
        (crash / "manifest.json").write_text(json.dumps(m))
        shard(crash, [f"web=jsonl:{self.web}"])
        self.assertEqual((crash / "manifest.json").read_bytes(), want)
        # corpus extension: a capped run, then the same command with a larger cap, then uncapped
        ext = self.tmp / "ext"
        shard(ext, [f"web=jsonl:{self.web}"], extra=["--max_tokens", "web=777"])
        self.assertEqual(len(read_source(ext, "web")), 777)
        shard(ext, [f"web=jsonl:{self.web}"], extra=["--max_tokens", "web=1234"])
        self.assertEqual(len(read_source(ext, "web")), 1234)
        shard(ext, [f"web=jsonl:{self.web}"])
        np.testing.assert_array_equal(read_source(ext, "web"), expected_stream(DOCS))
        self.assertEqual(json.loads((ext / "manifest.json").read_text())["shards"],
                         json.loads(want)["shards"])

    def test_token_cap_with_workers_exits_and_matches_serial(self):
        import threading
        # results larger than a pipe buffer, many still in flight when the cap is reached
        big = write_jsonl(self.tmp / "big.jsonl", [f"doc {i} " + "word " * 40000 for i in range(40)])
        a, b = self.tmp / "cap0", self.tmp / "cap3"
        shard(a, [f"web=jsonl:{big}"], shard_tokens=100000, workers=0, extra=["--max_tokens", "web=300000"])
        done = []
        t = threading.Thread(target=lambda: done.append(
            shard(b, [f"web=jsonl:{big}"], shard_tokens=100000, workers=3,
                              extra=["--max_tokens", "web=300000", "--batch_docs", "1"])),
            daemon=True)
        t.start()
        t.join(60)
        self.assertTrue(done, "sharding with a worker pool did not exit after reaching the token cap")
        self.assertEqual(json.loads((a / "manifest.json").read_text())["shards"],
                         json.loads((b / "manifest.json").read_text())["shards"])

    def test_resume_rejects_different_settings(self):
        out = self.tmp / "o"
        shard(out, [f"web=jsonl:{self.web}"], shard_tokens=500)
        with self.assertRaises(SystemExit):
            shard(out, [f"web=jsonl:{self.web}"], shard_tokens=400)

    def test_min_chars_filter(self):
        out = self.tmp / "o"
        short = write_jsonl(self.tmp / "s.jsonl", ["ab", "x" * 40, "   ", "y" * 50])
        shard(out, [f"s=jsonl:{short}"], extra=[])
        np.testing.assert_array_equal(read_source(out, "s"), expected_stream(["ab", "x" * 40, "y" * 50]))
        out2 = self.tmp / "o2"
        argv = ["shard", "--out", str(out2), "--tokenizer", "byte", "--workers", "0", "--min_chars", "45",
                "--source", f"s=jsonl:{short}"]
        run_cli(argv)
        np.testing.assert_array_equal(read_source(out2, "s"), expected_stream(["y" * 50]))

    def test_eval_only_refused(self):
        for marker, where in ((".EVAL_ONLY", "same"), ("EVAL_ONLY", "same"), (".EVAL_ONLY", "parent"),
                              (".EVAL_ONLY", "nested")):
            base = self.tmp / f"held-{marker}-{where}"
            data_dir = base / "inner" if where == "parent" else base
            data_dir.mkdir(parents=True)
            if where == "nested":
                (data_dir / "sub").mkdir()
                (data_dir / "sub" / marker).write_text("")
            else:
                (base / marker).write_text("")
            f = write_jsonl(data_dir / "d.jsonl", DOCS)
            target = data_dir if where == "nested" else f
            with self.assertRaises(SystemExit, msg=f"{marker}/{where}") as cm:
                shard(self.tmp / "out-refused", [f"web=jsonl:{target}"])
            self.assertIn("evaluation data", str(cm.exception))
        self.assertFalse((self.tmp / "out-refused" / "manifest.json").exists())
        self.assertIsNone(SC.find_eval_marker(self.web))

    def test_bad_source_specs(self):
        for bad in ("nokind", "a=jsonl", "a b=jsonl:x", "a=csv:x"):
            with self.assertRaises(SystemExit):
                SC.parse_source(bad)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def drain(self, loader, n):
        return [loader.next_batch().copy() for _ in range(n)]

    def test_windows_are_contiguous_slices_with_shifted_targets(self):
        man = make_manifest(self.tmp, {"a": 5000}, 1200)
        L = TL.TokenLoader(man, seq_len=32, batch_size=4, seed=3)
        for x in self.drain(L, 10):
            self.assertEqual(x.shape, (4, 33))
            self.assertEqual(x.dtype, np.int64)
            for row in x:                   # token i == position i, so every window is consecutive
                np.testing.assert_array_equal(np.diff(row), np.ones(32))
        self.assertEqual(L.tokens_per_batch, 4 * 32)

    def test_ranks_have_disjoint_streams_covering_each_epoch(self):
        man = make_manifest(self.tmp, {"a": 20_000}, 6000)
        seq, bs = 16, 5
        for world in (2, 4):
            loaders = [TL.TokenLoader(man, seq, bs, rank=r, world_size=world, seed=11) for r in range(world)]
            per_epoch = len(loaders[0].sources[0].plan(11, 0, seq, 0, world)[2])
            starts = [[] for _ in range(world)]
            seen = 0
            while seen + bs <= per_epoch:    # stay inside epoch 0
                for r, L in enumerate(loaders):
                    starts[r] += [int(w[0]) for w in L.next_batch()]
                seen += bs
            sets = [set(s) for s in starts]
            self.assertTrue(all(len(s) == len(l) for s, l in zip(sets, starts)), "no repeats within an epoch")
            for i in range(world):
                for j in range(i + 1, world):
                    self.assertFalse(sets[i] & sets[j], f"ranks {i} and {j} overlap")
            self.assertEqual(len({len(l) for l in starts}), 1, "ranks stay in lock-step")

    def test_epoch_rollover_changes_grid(self):
        man = make_manifest(self.tmp, {"a": 400}, 400)
        L = TL.TokenLoader(man, seq_len=16, batch_size=1, seed=5)
        n = len(L.sources[0].plan(5, 0, 16, 0, 1)[2])
        e0 = {int(L.next_batch()[0, 0]) for _ in range(n)}
        e1 = {int(L.next_batch()[0, 0]) for _ in range(n)}
        self.assertEqual(L.cursor[0][0], 1)
        self.assertEqual(len(e0), n)
        self.assertNotEqual(e0, e1)

    def test_resume_is_bit_exact_through_json_and_epoch_boundaries(self):
        man = make_manifest(self.tmp, {"a": 3000, "b": 900}, 700)
        mk = lambda: TL.TokenLoader(man, 16, 6, rank=1, world_size=2, seed=9)  # noqa: E731
        L = mk()
        self.drain(L, 7)
        st = json.loads(json.dumps(L.state_dict()))
        want = self.drain(L, 40)            # crosses several epochs of the small source
        L2 = mk()
        L2.load_state_dict(st)
        for a, b in zip(want, self.drain(L2, 40)):
            np.testing.assert_array_equal(a, b)
        L3 = mk()
        L3.load_state_dict(pickle.loads(pickle.dumps(st)))
        np.testing.assert_array_equal(want[0], L3.next_batch())
        with self.assertRaises(ValueError):
            TL.TokenLoader(man, 16, 6, rank=1, world_size=4, seed=9).load_state_dict(st)

    def test_seed_and_rank_change_the_stream(self):
        man = make_manifest(self.tmp, {"a": 20_000}, 5000)
        a = TL.TokenLoader(man, 16, 4, seed=1).next_batch()
        self.assertFalse(np.array_equal(a, TL.TokenLoader(man, 16, 4, seed=2).next_batch()))
        np.testing.assert_array_equal(a, TL.TokenLoader(man, 16, 4, seed=1).next_batch())

    def test_weights_and_holdout(self):
        man = make_manifest(self.tmp, {"a": 8000, "b": 8000}, 2000)
        L = TL.TokenLoader(man, 16, 8, seed=0, weights={"a": 1.0})
        self.assertTrue(all(int(w[0]) < 8000 for x in self.drain(L, 5) for w in x), "only source a is sampled")
        mixed = np.concatenate([x[:, 0] for x in self.drain(TL.TokenLoader(man, 16, 8, seed=0), 20)])
        self.assertTrue((mixed < 8000).any() and (mixed >= 30_000).any())
        self.assertEqual(L.probs.tolist(), [1.0, 0.0])
        both = TL.TokenLoader(man, 16, 8, seed=0)
        self.assertEqual(both.probs.tolist(), [0.5, 0.5])
        tr = TL.TokenLoader(man, 16, 4, holdout_last=1, split="train")
        va = TL.TokenLoader(man, 16, 4, holdout_last=1, split="val")
        self.assertEqual([len(s.files) for s in tr.sources], [3, 3])
        self.assertEqual([len(s.files) for s in va.sources], [1, 1])
        self.assertFalse({f.name for s in tr.sources for f in s.files} & {f.name for s in va.sources for f in s.files})

    def test_too_few_windows_for_world_raises(self):
        man = make_manifest(self.tmp, {"a": 100}, 100)
        with self.assertRaises(ValueError):
            TL.TokenLoader(man, 64, 1, rank=0, world_size=4).next_batch()

    def test_prefetch_state_tracks_consumed_batches(self):
        man = make_manifest(self.tmp, {"a": 20_000}, 5000)
        pre = TL.PrefetchLoader(TL.TokenLoader(man, 16, 4, seed=4), depth=3)
        np.asarray(pre.next())
        np.asarray(pre.next())
        st = pre.state_dict()
        want = [np.asarray(pre.next()).copy() for _ in range(5)]
        pre.close()
        pre2 = TL.PrefetchLoader(TL.TokenLoader(man, 16, 4, seed=4), depth=3)
        pre2.load_state_dict(st)
        for w in want:
            np.testing.assert_array_equal(w, np.asarray(pre2.next()))
        pre2.close()
        ref = TL.TokenLoader(man, 16, 4, seed=4)       # prefetching never changes the stream itself
        direct = [ref.next_batch() for _ in range(7)]
        np.testing.assert_array_equal(direct[2], want[0])

    def test_loader_over_real_shards(self):
        docs = write_jsonl(self.tmp / "d.jsonl", DOCS)
        out = self.tmp / "o"
        shard(out, [f"web=jsonl:{docs}"], shard_tokens=500)
        L = TL.TokenLoader(out / "manifest.json", 16, 4, seed=0)
        for x in self.drain(L, 5):
            self.assertTrue(((x >= 0) & (x <= 256)).all())
        self.assertEqual(L.vocab_size, 257)


class WSDTests(unittest.TestCase):
    def sched(self, **kw):
        base = dict(peak_lr=1e-3, total_tokens=1000, warmup_tokens=50, decay_frac=0.2)
        base.update(kw)
        return WSD(**base)

    def test_phases_and_curve(self):
        s = self.sched()
        self.assertEqual((s.phase(0), s.phase(49), s.phase(50), s.phase(799), s.phase(800), s.phase(999)),
                         ("warmup", "warmup", "stable", "stable", "decay", "decay"))
        warm = [s.lr_at(t) for t in range(0, 51)]
        self.assertTrue(all(b > a for a, b in zip(warm, warm[1:])))
        self.assertGreater(warm[0], 0)
        self.assertEqual({s.lr_at(t) for t in range(50, 800)}, {1e-3})
        for shape in ("linear", "sqrt"):
            d = self.sched(decay=shape)
            dec = [d.lr_at(t) for t in range(800, 1001)]
            self.assertTrue(all(b <= a for a, b in zip(dec, dec[1:])), shape)
            self.assertAlmostEqual(dec[0], 1e-3)
            self.assertAlmostEqual(dec[-1], 0.0, places=12)
        self.assertAlmostEqual(self.sched(decay="linear").lr_at(900), 0.5e-3)
        self.assertAlmostEqual(self.sched(decay="sqrt").lr_at(900), 1e-3 * (1 - math.sqrt(0.5)))
        self.assertLess(self.sched(decay="sqrt").lr_at(810), self.sched(decay="linear").lr_at(810))

    def test_floor_and_clamp(self):
        s = self.sched(min_lr_frac=0.1)
        self.assertAlmostEqual(s.lr_at(1000), 1e-4)
        self.assertAlmostEqual(s.lr_at(5000), 1e-4)

    def test_decay_tokens_override_and_no_decay(self):
        s = self.sched(decay_tokens=100)
        self.assertEqual(s.decay_start, 900)
        self.assertEqual(self.sched(decay_frac=0.0).lr_at(999), 1e-3)

    def test_extension_keeps_plateau_and_moves_decay(self):
        old = self.sched()
        new = old.extend(5000)
        for t in (0, 25, 50, 400, 799):
            self.assertEqual(old.lr_at(t), new.lr_at(t))
        self.assertEqual(new.lr_at(2000), 1e-3)
        self.assertEqual(new.decay_start, 4000)
        self.assertEqual(old.problems_resuming(new, 700), [])
        self.assertEqual(old.problems_resuming(old, 950), [])                      # same plan, even mid-decay
        self.assertTrue(old.problems_resuming(new, 900))                           # decay already started
        self.assertTrue(old.problems_resuming(old.extend(1000, peak_lr=2e-3), 100))
        self.assertTrue(old.problems_resuming(old.extend(800), 790))               # past new decay start

    def test_validation_and_roundtrip(self):
        with self.assertRaises(ValueError):
            self.sched(decay="cosine")
        with self.assertRaises(ValueError):
            self.sched(warmup_tokens=900)
        with self.assertRaises(ValueError):
            self.sched(decay_frac=2)
        s = self.sched(decay="linear", min_lr_frac=0.05)
        self.assertEqual(WSD.from_dict(json.loads(json.dumps(s.to_dict()))), s)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class ResumeHelperTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._td.name)
        self.old = {k: os.environ.pop(k, None) for k in (R.BUDGET_ENV, R.RESERVE_ENV)}

    def tearDown(self):
        for k, v in self.old.items():
            if v is not None:
                os.environ[k] = v
        self._td.cleanup()

    def test_session_clock(self):
        t = FakeClock()
        self.assertFalse(R.SessionClock(time_fn=t).should_stop())        # no budget -> never
        os.environ[R.BUDGET_ENV] = "120"
        os.environ[R.RESERVE_ENV] = "15"
        c = R.SessionClock(time_fn=t)
        self.assertEqual((c.budget_min, c.reserve_min), (120.0, 15.0))
        t.t = 104 * 60
        self.assertFalse(c.should_stop())
        t.t = 105 * 60
        self.assertTrue(c.should_stop())
        self.assertAlmostEqual(c.remaining_min(), 15.0)

    def test_atomic_checkpoints_and_fallback(self):
        t = FakeClock()
        ck = R.Checkpointer(self.tmp, every_min=10, save_fn=pickle.dump, load_fn=pickle.load, time_fn=t)
        self.assertIsNone(ck.load())
        self.assertFalse(ck.due())
        t.t = 10 * 60
        self.assertTrue(ck.due())
        ck.save({"tokens_seen": 1})
        self.assertFalse(ck.due())
        ck.save({"tokens_seen": 2})
        self.assertEqual(ck.load()["tokens_seen"], 2)
        with ck.prev.open("rb") as f:
            self.assertEqual(pickle.load(f)["tokens_seen"], 1)

        def dying_saver(state, f):          # the process dies half way through writing
            f.write(b"partial")
            raise OSError("killed")
        bad = R.Checkpointer(self.tmp, save_fn=dying_saver, load_fn=pickle.load, time_fn=t)
        with self.assertRaises(OSError):
            bad.save({"tokens_seen": 3})
        self.assertEqual(ck.load()["tokens_seen"], 2, "an interrupted save never damages the live checkpoint")
        ck.path.write_bytes(b"garbage")      # a corrupt newest file falls back to the previous one
        self.assertEqual(ck.load()["tokens_seen"], 1)

    def test_state_roundtrip_with_stub_objects(self):
        class Obj:
            def __init__(self, v): self.v = v
            def state_dict(self): return {"v": self.v}
            def load_state_dict(self, d): self.v = d["v"]
            def is_enabled(self): return True

        class Ld(Obj):
            rank = 1
            def state_dict(self): return {"v": self.v, "rank": 1}
        model, opt, scaler, loader = Obj(1), Obj(2), Obj(3), Ld(4)
        s = WSD(1e-3, 1000, 10)
        state = R.make_state(model, opt, scaler, s, [{"v": 0}, {"v": 7}], tokens_seen=123, step=4)
        state = pickle.loads(pickle.dumps(state))
        m2, o2, sc2, l2 = Obj(0), Obj(0), Obj(0), Ld(0)
        self.assertEqual(R.apply_state(state, m2, o2, sc2, l2), (123, 4))
        self.assertEqual((m2.v, o2.v, sc2.v, l2.v), (1, 2, 3, 7))     # rank 1 picks its own loader state
        self.assertEqual(WSD.from_dict(state["sched"]), s)


@unittest.skipUnless(HAVE_TORCH, "torch/transformers not installed")
class TrainerSmoke(unittest.TestCase):
    def test_pause_and_resume_matches_uninterrupted_run(self):
        import torch
        import s2_sharded_pretrain as P
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            docs = write_jsonl(tmp / "d.jsonl", DOCS * 4)
            shard(tmp / "shards", [f"web=jsonl:{docs}"], shard_tokens=1000)
            env = {"OBUNTU_S2_TOTAL_TOKENS": str(6 * 2 * 16), "OBUNTU_S2_BS": "2", "OBUNTU_S2_ACCUM": "1",
                   "OBUNTU_S2_SEQ_LEN": "16", "OBUNTU_S2_WARMUP_TOKENS": "32", "OBUNTU_S2_PEAK_LR": "3e-3",
                   "OBUNTU_S2_CKPT_MIN": "1000"}
            man = tmp / "shards" / "manifest.json"
            torch.use_deterministic_algorithms(True)
            self.assertEqual(P.run(man, tmp / "full", env=env, small=True, device="cpu"), 0)
            self.assertEqual(P.run(man, tmp / "split", env=env, small=True, device="cpu", max_steps=2), 0)
            self.assertFalse((tmp / "split" / "pretrain_metrics.json").exists(), "paused, not finished")
            self.assertEqual(P.run(man, tmp / "split", env=env, small=True, device="cpu"), 0)
            a = torch.load(tmp / "full" / "ckpt.pt", weights_only=False)
            b = torch.load(tmp / "split" / "ckpt.pt", weights_only=False)
            self.assertEqual(a["tokens_seen"], b["tokens_seen"])
            self.assertEqual(a["step"], 6)
            for k in a["model"]:
                torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=1e-6)
            self.assertEqual(json.loads((tmp / "split" / "pretrain_metrics.json").read_text())["steps"], 6)
            # extending a finished (decay-phase) run is refused
            env2 = dict(env, OBUNTU_S2_TOTAL_TOKENS=str(12 * 2 * 16))
            with self.assertRaises(SystemExit):
                P.run(man, tmp / "split", env=env2, small=True, device="cpu")


if __name__ == "__main__":
    unittest.main()
