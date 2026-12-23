"""Unit tests for 100% from-scratch Obuntu Grounder and FastConformer-CTC STT."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import grounder_scratch_train as GS  # noqa: E402
import stt_scratch_train as SS  # noqa: E402


class ScratchGrounderTests(unittest.TestCase):
    def test_held_out_app_filter(self) -> None:
        self.assertTrue(GS.is_held_out_app("GIMP 2.10"))
        self.assertTrue(GS.is_held_out_app("Visual Studio Code"))
        self.assertTrue(GS.is_held_out_app("Mozilla Firefox"))
        self.assertFalse(GS.is_held_out_app("Nautilus"))
        self.assertFalse(GS.is_held_out_app("LibreOffice Writer"))

    def test_encode_text_bytes_roundtrip_bounds(self) -> None:
        ids = GS.encode_text_bytes("Click Save icon")
        self.assertEqual(len(ids), GS.MAX_TEXT_LEN)
        self.assertEqual(ids[0], 1)
        self.assertIn(2, ids)
        self.assertTrue(all(0 <= i < 260 for i in ids))

    def test_gaussian_heatmap_and_decode_exact(self) -> None:
        hm, ix, iy, dx, dy = GS.make_gaussian_heatmap(0.25, 0.75, hm_w=160, hm_h=96)
        self.assertEqual(hm.shape, (96, 160))
        self.assertEqual((ix, iy), (40, 72))
        logits = (hm - 0.5) * 10.0
        offs = np.zeros((2, 96, 160), dtype=np.float32)
        offs[0, iy, ix] = dx
        offs[1, iy, ix] = dy
        px, py, conf = GS.decode_heatmap_point(logits, offs)
        self.assertAlmostEqual(px, 0.25, places=3)
        self.assertAlmostEqual(py, 0.75, places=3)
        self.assertGreater(conf, 0.9)

    def test_window_is_broken_only_for_a_run_of_bad_steps(self) -> None:
        self.assertFalse(GS.window_is_broken(0, 200))
        self.assertFalse(GS.window_is_broken(3, 200))
        self.assertTrue(GS.window_is_broken(150, 200))
        self.assertFalse(GS.window_is_broken(0, 0))

    def test_pair_cap_applies_to_training_only(self) -> None:
        pairs = [[f"button {i}", [0.1, 0.1, 0.2, 0.2]] for i in range(10)]
        man = {"train": [{"img": "a", "app": "x", "pairs": pairs}], "val": [{"img": "b", "app": "gimp", "pairs": pairs}]}
        train, val, _ = GS._items_from_manifest(man, lambda k: b"jpg", 4)
        self.assertEqual((len(train), len(val)), (4, 10))

    def test_focal_loss_is_finite_for_a_confident_hit_in_float16(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        target = torch.zeros(1, 4, 4)
        target[0, 1, 1] = 1.0
        for peak in (5.0, 9.0, 12.0, 30.0):
            hm = torch.full((1, 4, 4), -6.0, dtype=torch.float16)
            hm[0, 1, 1] = peak
            hm.requires_grad_()
            with torch.amp.autocast("cpu", dtype=torch.float16):
                loss = GS.centernet_focal_loss(hm, target)
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item(), peak)
            self.assertTrue(torch.isfinite(hm.grad).all().item(), peak)

    def test_parse_ema_decays(self) -> None:
        self.assertEqual(GS.parse_ema_decays("0.9985,0.9998"), (0.9985, 0.9998))
        self.assertEqual(GS.parse_ema_decays(" 0.999 , ,0.999"), (0.999,))  # blanks and repeats dropped
        self.assertEqual(GS.parse_ema_decays(""), ())                     # "" turns EMA off
        for bad in ("1.0", "0", "-0.5", "1.5"):
            with self.assertRaises(ValueError):
                GS.parse_ema_decays(bad)
        self.assertEqual(GS.ema_name(0.9985), "ema0.9985")

    def test_ema_decay_ramps_then_holds(self) -> None:
        self.assertAlmostEqual(GS.ema_decay_at(1, 0.9985), 2 / 11)
        seq = [GS.ema_decay_at(t, 0.9985) for t in range(1, 20000, 97)]
        self.assertEqual(seq, sorted(seq))            # never decreases
        self.assertEqual(GS.ema_decay_at(10**6, 0.9985), 0.9985)
        self.assertLessEqual(max(seq), 0.9985)

    def test_best_weights_prefers_raw_on_ties(self) -> None:
        self.assertEqual(GS.best_weights({"raw": 0.27, "ema0.9985": 0.27}), "raw")
        self.assertEqual(GS.best_weights({"raw": 0.27, "ema0.9985": 0.28, "ema0.9998": 0.28}), "ema0.9985")
        self.assertEqual(GS.best_weights({"raw": 0.27, "ema0.9985": 0.26, "ema0.9998": 0.29}), "ema0.9998")
        self.assertEqual(GS.best_weights({"raw": 0.1}), "raw")

    def test_ema_update_matches_closed_form(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        ema = [torch.zeros(3), torch.full((2, 2), 4.0)]
        cur = [torch.ones(3), torch.zeros(2, 2)]
        GS.ema_update_(torch, ema, cur, 0.75)
        self.assertTrue(torch.allclose(ema[0], torch.full((3,), 0.25)))
        self.assertTrue(torch.allclose(ema[1], torch.full((2, 2), 3.0)))
        self.assertTrue(torch.equal(cur[0], torch.ones(3)))  # the live weights are untouched

    def test_should_stop_budget_and_plateau(self) -> None:
        self.assertEqual(GS.should_stop(500.0, 40.0, 600.0, 0, 3), "")
        self.assertEqual(GS.should_stop(570.0, 40.0, 600.0, 0, 3), "time_budget")  # next epoch would overrun
        self.assertEqual(GS.should_stop(100.0, 40.0, 600.0, 3, 3), "plateau")
        self.assertEqual(GS.should_stop(100.0, 40.0, 0.0, 2, 3), "")             # budget 0 = unlimited
        self.assertEqual(GS.should_stop(100.0, 40.0, 600.0, 9, 0), "")           # patience 0 = off

    def test_packed_dataset_tar_and_extracted_dir_agree(self) -> None:
        import io
        import json
        import tarfile
        import tempfile
        manifest = {
            "train": [{"img": "imgs/000001.jpg", "app": "Nautilus", "pairs": [["Open", [1, 2, 3, 4]]]},
                      {"img": "imgs/000002.jpg", "app": "GIMP", "pairs": [["Brush", [5, 6, 7, 8]]]}],
            "val": [{"img": "imgs/000002.jpg", "app": "GIMP", "pairs": [["Brush", [5, 6, 7, 8]]]}],
        }
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "input" / "ds"
            (root / "imgs").mkdir(parents=True)
            (root / "manifest.json").write_text(json.dumps(manifest))
            for name in ("000001.jpg", "000002.jpg"):
                (root / "imgs" / name).write_bytes(b"JPG" + name.encode())
            tar_path = pathlib.Path(td) / "packed.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                for rel in ("manifest.json", "imgs/000001.jpg", "imgs/000002.jpg"):
                    data = (root / rel).read_bytes()
                    info = tarfile.TarInfo(rel); info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
            from_tar = GS.load_from_tar_archive(tar_path)
            from_dir = GS.load_from_extracted_dir(root)
            self.assertEqual(from_tar, from_dir)
            train, val, n = from_dir
            self.assertEqual([x["app"] for x in train], ["Nautilus"])  # held-out GIMP never trains
            self.assertEqual([x["app"] for x in val], ["GIMP"])
            self.assertEqual(GS.find_packed_dataset(pathlib.Path(td) / "input"), ("dir", root))

    def test_grounder_forward_if_torch_available(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        m = GS.build_model(d_text=64, vis_dims=(16, 32, 64, 96))
        img = torch.randn(2, 3, 128, 160)
        tok = torch.ones(2, GS.MAX_TEXT_LEN, dtype=torch.long)
        hm, off, wh = m(img, tok)
        self.assertEqual(tuple(hm.shape), (2, 32, 40))
        self.assertEqual(tuple(off.shape), (2, 2, 32, 40))
        self.assertEqual(tuple(wh.shape), (2, 2, 32, 40))
        loss = GS.centernet_focal_loss(hm, torch.zeros_like(hm))
        self.assertTrue(torch.isfinite(loss).item())


class ScratchSttTests(unittest.TestCase):
    def test_ctc_greedy_decode(self) -> None:
        ids = SS.text_to_ids("Open Firefox now!")
        # Simulate CTC repeated tokens + blanks
        ctc_seq = [0, ids[0], ids[0], 0, ids[1], ids[2], ids[2], 0] + ids[3:]
        self.assertEqual(SS.ctc_greedy_decode(ctc_seq), "open firefox now")

    def test_compute_log_mel_shape_and_finite(self) -> None:
        wav = np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)).astype(np.float32)
        mel = SS.compute_log_mel(wav)
        self.assertEqual(mel.shape[1], 80)
        self.assertGreater(mel.shape[0], 90)
        self.assertTrue(np.isfinite(mel).all())

    def test_fastconformer_forward_if_torch_available(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        m = SS.build_model(n_mels=80, d_model=64, n_layers=2, n_heads=4, vocab_size=128)
        mel = torch.randn(2, 160, 80)
        lens = torch.tensor([160, 120], dtype=torch.long)
        logits, out_lens = m(mel, lens)
        self.assertEqual(logits.shape[0], 2)
        self.assertEqual(logits.shape[1], 40)  # 4x time subsampling
        self.assertEqual(logits.shape[2], 128)
        self.assertTrue((out_lens <= logits.shape[1]).all().item())


class ScratchSTTArchitectureTests(unittest.TestCase):
    def test_conformer_is_pre_ln_with_final_norm(self) -> None:
        """Regression guard. With a LayerNorm after each block's residual add, the 12-block model
        stayed at 100% WER and could not even overfit 32 LibriSpeech clips; pre-LN with one final
        norm overfits them to ~0% WER in 200 steps. (Tiny random-data overfits do not reproduce the
        failure, so this checks the structure instead.)"""
        try:
            import torch
        except Exception:  # noqa: BLE001
            self.skipTest("torch not installed")
        model = SS.build_model(d_model=64, n_layers=12, n_heads=4, vocab_size=24)
        for blk in model.blocks:
            self.assertFalse(hasattr(blk, "out_norm"), "post-block LayerNorm is back")
        self.assertIsInstance(model.final_norm, torch.nn.LayerNorm)
        logits, out_lens = model(torch.randn(2, 64, 80), torch.full((2,), 64, dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (2, 16, 24))
        self.assertEqual(out_lens.tolist(), [16, 16])

class ScratchSTTSpecAugmentTests(unittest.TestCase):
    def test_spec_augment_masks_without_mutating_input(self) -> None:
        import random
        mel = np.ones((1000, 80), dtype=np.float32)
        out = SS.spec_augment(mel, random.Random(0))
        self.assertEqual(out.shape, mel.shape)
        self.assertTrue(np.all(mel == 1.0))                   # input untouched
        zero_cols = int(np.sum(np.all(out == 0.0, axis=0)))
        self.assertLessEqual(zero_cols, 2 * 27)               # at most 2 freq masks of <= 27 bins
        masked_frac = float(np.mean(out == 0.0))
        self.assertLess(masked_frac, 0.9)
        self.assertGreater(masked_frac, 0.0)


class ScratchSTTAttentionTests(unittest.TestCase):
    def test_attention_matches_mha_params_and_any_length(self) -> None:
        """Same parameter names as nn.MultiheadAttention (old checkpoints load) and no baked-in length."""
        try:
            import torch
        except Exception:  # noqa: BLE001
            self.skipTest("torch not installed")
        torch.manual_seed(0)
        model = SS.build_model(d_model=64, n_layers=2, n_heads=4, vocab_size=24).eval()
        keys = set(model.state_dict())
        for k in ("blocks.0.attn.in_proj_weight", "blocks.0.attn.in_proj_bias",
                  "blocks.0.attn.out_proj.weight", "blocks.0.attn.out_proj.bias"):
            self.assertIn(k, keys)
        mha = torch.nn.MultiheadAttention(64, 4, batch_first=True).eval()
        attn = model.blocks[0].attn
        attn.load_state_dict(mha.state_dict())
        x = torch.randn(2, 37, 64)
        pad = torch.zeros(2, 37, dtype=torch.bool)
        pad[1, 30:] = True
        with torch.no_grad():
            ref, _ = mha(x, x, x, key_padding_mask=pad, need_weights=False)
            got = attn(x, pad)
        torch.testing.assert_close(got[0], ref[0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(got[1, :30], ref[1, :30], rtol=1e-4, atol=1e-5)
        with torch.no_grad():
            for t in (64, 101, 400):
                logits, out_lens = model(torch.randn(1, t, 80), torch.tensor([t]))
                self.assertEqual(logits.shape[1], int(out_lens[0]))


if __name__ == "__main__":
    unittest.main()
