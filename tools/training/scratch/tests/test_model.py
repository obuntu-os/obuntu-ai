#!/usr/bin/env python3
"""Unit tests for tools/training/scratch/model.py (obuntu-enc v1 and v2 + ONNX opset-17 export)."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

try:
    import torch
    import model as M  # noqa: E402
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class ObuntuEncTests(unittest.TestCase):
    def _check_arch(self, arch: str):
        torch.manual_seed(0)
        cfg = M.EncConfig(vocab=256, d=64, layers=3, heads=4, ffn=256, max_pos=32, dropout=0.0, arch=arch)
        mlm = M.MLM(cfg).eval()
        ids = torch.randint(5, 256, (2, 16))
        att = torch.ones((2, 16), dtype=torch.long)
        att[1, 12:] = 0
        labels = torch.full((2, 16), -100, dtype=torch.long)
        labels[0, 3] = ids[0, 3]
        labels[1, 5] = ids[1, 5]

        loss, logits, sel = mlm(ids, att, labels)
        self.assertEqual(int(sel.sum()), 2)
        self.assertEqual(logits.shape, (2, 256))
        self.assertTrue(torch.isfinite(loss))

        # Check export_mode=True matches SDPA forward pass
        with torch.no_grad():
            mlm.enc.set_export_mode(False)
            h_sdpa = mlm.enc(ids, att)
            mlm.enc.set_export_mode(True)
            h_exp = mlm.enc(ids, att)
        self.assertLess(float((h_sdpa - h_exp).abs().max()), 1e-4)

        # Verify backward pass
        mlm.train()
        mlm.enc.set_export_mode(False)
        loss, _, _ = mlm(ids, att, labels)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in mlm.parameters()))

    def test_v1_legacy_forward_backward_export_parity(self):
        self._check_arch("v1")

    def test_v2_neon_attnres_forward_backward_export_parity(self):
        self._check_arch("v2")

    def test_v2_onnx_opset17_export(self):
        try:
            import onnx  # noqa: F401
        except Exception:  # noqa: BLE001
            self.skipTest("onnx not installed")
        cfg = M.EncConfig(vocab=256, d=64, layers=3, heads=4, ffn=256, max_pos=32, dropout=0.0, arch="v2")
        enc = M.Encoder(cfg).eval()
        enc.set_export_mode(True)
        ids = torch.randint(5, 256, (1, 12))
        att = torch.ones((1, 12), dtype=torch.long)
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "enc_v2.onnx"
            torch.onnx.export(
                enc, (ids, att), str(out),
                input_names=["input_ids", "attention_mask"],
                output_names=["last_hidden_state"],
                dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "last_hidden_state": {0: "b", 1: "t"}},
                opset_version=17, dynamo=False,
            )
            self.assertGreater(out.stat().st_size, 1000)

    def test_contrastive_rdrop_and_supcon_losses(self):
        import pretrain_contrastive as PC
        import train_s1_scratch as TS
        torch.manual_seed(1)
        z1 = torch.randn(8, 32, requires_grad=True)
        z2 = z1 + 0.05 * torch.randn(8, 32)
        loss_nce = PC.info_nce_loss(z1, z2, tau=0.05)
        self.assertTrue(torch.isfinite(loss_nce))
        loss_nce.backward()
        self.assertIsNotNone(z1.grad)

        p = torch.randn(6, 10, requires_grad=True)
        q = torch.randn(6, 10, requires_grad=True)
        kl = TS.symmetric_kl(p, q)
        self.assertGreater(float(kl), 0.0)

        emb = torch.randn(8, 32, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, -1, -1])
        sc = TS.supcon_loss(emb, labels, ignore_index=-1)
        self.assertTrue(torch.isfinite(sc))
        self.assertGreater(float(sc), 0.0)



if __name__ == "__main__":
    unittest.main()
