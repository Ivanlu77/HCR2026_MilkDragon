"""Apply the bundled ACT Multi/robot overlay to a compatible LeRobot checkout.

Lists changes by default. Add --apply to copy files, backing up replaced files.
Does not install Python packages, fetch weights or open hardware.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys


PROJECT = Path(__file__).resolve().parents[1]
OVERLAY = PROJECT / "extra_dependnecies/lerobot"
MANIFEST = Path(__file__).with_name("act_multi_bundle_manifest.json")


def install(
    root: Path, *, apply: bool = False, skip_base_check: bool = False
) -> list[Path]:
    root = root.expanduser().resolve()
    if not (root / "src/lerobot/policies/pretrained.py").is_file():
        raise ValueError(
            "Pass a LeRobot source checkout containing src/lerobot/policies/pretrained.py"
        )
    manifest = json.loads(MANIFEST.read_text())
    if not skip_base_check:
        mismatched = []
        for relative, expected in manifest["baseline_framework_sha256"].items():
            path = root / relative
            if (
                not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected
            ):
                mismatched.append(relative)
        if mismatched:
            raise ValueError(
                "Framework differs from the tested LeRobot baseline "
                f"{manifest['baseline_lerobot_commit']}: {', '.join(mismatched)}. "
                "Use that baseline, or --skip-base-check for a separately verified compatible checkout."
            )
    changes = []
    files = sorted((OVERLAY / "src").rglob("*.py"))
    for source in files:
        relative = source.relative_to(PROJECT).as_posix()
        expected = manifest["files"].get(relative, {}).get("sha256")
        if (
            expected is None
            or hashlib.sha256(source.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                f"Bundled source is missing from the manifest or was changed: {relative}"
            )
        destination = root / source.relative_to(OVERLAY)
        if not destination.exists() or source.read_bytes() != destination.read_bytes():
            changes.append((source, destination))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup = root / ".act_multi_overlay_backups" / stamp
    for source, destination in changes:
        print(f"{'COPY' if apply else 'WOULD COPY'} {source.relative_to(OVERLAY)}")
        if apply:
            if destination.exists():
                saved = backup / destination.relative_to(root)
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, saved)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    if apply and backup.exists():
        print(f"Replaced-file backup: {backup}")
    print(
        f"{len(changes)} changed files. "
        + ("Overlay installed." if apply else "Add --apply to install.")
    )
    return [destination for _, destination in changes]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lerobot_root", type=Path, nargs="?", default=PROJECT / "lerobot"
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--skip-base-check", action="store_true")
    args = parser.parse_args()
    try:
        install(
            args.lerobot_root, apply=args.apply, skip_base_check=args.skip_base_check
        )
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
