"""Portable bundle install and real object-head payload checks without hardware."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "act_multi_bundle_installer", PROJECT / "commands/install_act_multi_dependencies.py"
)
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)


class ACTMultiBundleTests(unittest.TestCase):
    def test_installer_previews_backs_up_and_is_idempotent(self):
        import lerobot

        framework_root = Path(lerobot.__file__).resolve().parents[2]
        manifest = json.loads(
            (PROJECT / "commands/act_multi_bundle_manifest.json").read_text()
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            target = Path(directory)
            for relative in manifest["baseline_framework_sha256"]:
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(framework_root / relative, destination)
            config_path = (
                target / "src/lerobot/policies/act_multi/configuration_act_multi.py"
            )
            config_path.parent.mkdir(parents=True)
            config_path.write_text("# existing file retained in backup\n")
            changes = INSTALLER.install(target)
            self.assertTrue(changes)
            self.assertEqual(
                config_path.read_text(), "# existing file retained in backup\n"
            )
            INSTALLER.install(target, apply=True)
            self.assertIn("class ACTMultiConfig", config_path.read_text())
            backups = list(
                (target / ".act_multi_overlay_backups").rglob(
                    "configuration_act_multi.py"
                )
            )
            self.assertEqual(len(backups), 1)
            self.assertEqual(
                backups[0].read_text(), "# existing file retained in backup\n"
            )
            self.assertEqual(INSTALLER.install(target, apply=True), [])

    def test_object_weights_load_and_predict_all_three_objects(self):
        import torch
        from lerobot.policies.act_multi.object_head import (
            ACTObjectHead,
            load_object_head,
        )

        saved = torch.load(
            PROJECT / "commands/weights/act_multi_object_head.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.assertEqual(saved["format"], "act_multi_object_head_v1")
        head = ACTObjectHead(**saved["head_config"]).eval()
        head.load_state_dict(saved["state_dict"], strict=True)
        with torch.inference_mode():
            boxes, presence = head(
                torch.zeros(3, head.head_config["in_channels"], 16, 16), torch.arange(3)
            )
        self.assertEqual(boxes.shape, (3, 4))
        self.assertEqual(presence.shape, (3,))
        self.assertTrue(torch.isfinite(boxes).all())
        self.assertTrue(torch.isfinite(presence).all())
        self.assertTrue(((boxes >= 0) & (boxes <= 1)).all())
        self.assertEqual(head.objects, ("vial", "switch", "black_waste"))
        dummy = torch.nn.Identity()
        dummy.image_size = 224
        with self.assertRaisesRegex(ValueError, "different backbone"):
            load_object_head(
                PROJECT / "commands/weights/act_multi_object_head.pt", dummy
            )

    def test_model_uses_bundled_visual_support_and_policy_registration(self):
        from lerobot.policies.act_multi.modeling_act_multi import (
            ACTMultiPolicy,
            DINOv2Backbone,
        )
        from lerobot.policies.factory import get_policy_class

        self.assertEqual(get_policy_class("act_multi"), ACTMultiPolicy)
        self.assertEqual(
            DINOv2Backbone.__module__, "lerobot.policies.act_multi.vision_backbone"
        )


if __name__ == "__main__":
    unittest.main()
