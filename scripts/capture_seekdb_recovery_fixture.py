# Copyright (c) 2026 OceanBase.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Freeze an engine-matched native SeekDB fault fixture for the recovery gate.

`tests/e2e/test_seekdb_restart_recovery.py` reopens a disposable copy of a frozen
directory and requires the committed sentinels to survive. `pylibseekdb` 1.4.1
writes a different on-disk layout than 1.4.0 and refuses to open a directory
written by the other format, so a fixture frozen from an older engine cannot be
reused. This command seeds the sentinels with the installed engine, starts one
more generation and kills its native process, leaving an unclean shutdown for
the next generation to recover.

The fixture reproduces an abrupt process loss; it does not reproduce the
historical `1.4.0.post1` transaction stall.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import selectors
import shutil
import signal
import sys
import tempfile
from datetime import UTC, datetime
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powercontext.builtin.persistence.migrations.connections import (  # noqa: E402
    BackendIdentity,
    MaintenanceConnections,
)
from powercontext.builtin.persistence.seekdb import SeekDBConfig, profile  # noqa: E402
from tests.seekdb_support import _open_pidfd, native_engine_path, seed_recovery_sentinels  # noqa: E402

DATABASE = "powercontext"
EXIT_TIMEOUT = 30.0
STORAGE_MARKERS = (
    "etc/seekdb.data_version.bin",
    "store/sstable/meta.db",
    "store/local/data",
    "store/sstable/block_file",
)


def engine_digest(module: Any) -> str:
    """Identify the exact native engine that wrote the fixture."""
    with native_engine_path(module).open("rb") as engine:
        return hashlib.file_digest(engine, "sha256").hexdigest()


def await_native_exit(descriptor: int) -> None:
    """Require the bound native generation to be gone before continuing."""
    with selectors.DefaultSelector() as selector:
        selector.register(descriptor, selectors.EVENT_READ)
        if not selector.select(EXIT_TIMEOUT):
            message = "the native process did not exit"
            raise TimeoutError(message)


def seed(path: Path) -> None:
    """Commit the baseline the fixture gate reads back, then release every client."""

    descriptor: int | None = None

    def operation(connection: Any, _identity: BackendIdentity, _guard: Any) -> None:
        nonlocal descriptor
        if connection is None:
            message = "the writable maintenance run supplied no connection"
            raise RuntimeError(message)
        seed_recovery_sentinels(connection)
        # Bind the seeded process while the maintenance client still owns it.
        descriptor = _open_pidfd(int((path / "run/seekdb.pid").read_text().strip()))

    try:
        MaintenanceConnections(SeekDBConfig(path=path, database=DATABASE)).run(operation, writable=True)
        if descriptor is None:
            message = "the seed operation did not identify its native process"
            raise RuntimeError(message)
        # Closing the last client does not guarantee that the engine has exited.
        await_native_exit(descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def fault(path: Path, module: Any) -> int:
    """Start one more generation and kill it instead of closing it."""
    instance = asyncio.run(profile._open_instance(module, path))
    try:
        pid = int((path / "run/seekdb.pid").read_text().strip())
        # Open the pidfd before sending SIGKILL so a fast exit cannot race pidfd_open.
        descriptor = _open_pidfd(pid)
    except BaseException:
        instance.close()
        raise
    # After a successful signal, do not close the instance: the next generation
    # has to recover the abrupt loss.
    try:
        try:
            signal.pidfd_send_signal(descriptor, signal.SIGKILL)
        except BaseException:
            instance.close()
            raise
        await_native_exit(descriptor)
    finally:
        os.close(descriptor)
    return pid


def capture(output: Path, *, keep_scratch: bool) -> dict[str, Any]:
    module = import_module("pylibseekdb")
    scratch = Path(tempfile.mkdtemp(prefix="pc-recovery-fixture-"))
    path = scratch / "seekdb"
    try:
        seed(path)
        pid = fault(path, module)
        if not profile.has_native_storage(path):
            message = "the captured directory has no recognized native storage"
            raise RuntimeError(message)
        shutil.copytree(
            path,
            output,
            ignore=lambda directory, _names: ["run"] if Path(directory) == path else [],
        )
        markers = [marker for marker in STORAGE_MARKERS if (output / marker).is_file()]
    finally:
        if not keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    return {
        "captured_at": datetime.now(UTC).isoformat(),
        "pylibseekdb": version("pylibseekdb"),
        "engine_sha256": engine_digest(module),
        "platform": platform.platform(),
        "python": sys.version,
        "database": DATABASE,
        "storage_markers": markers,
        "killed_native_pid": pid,
        "fault": "the running native generation was killed with SIGKILL instead of being closed",
        "sentinels": {"pc_artifacts": "preserved", "pc_artifact_tags": "Keep"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory that receives the frozen fixture.")
    parser.add_argument("--keep-scratch", action="store_true", help="Retain the disposable source directory.")
    arguments = parser.parse_args()
    output = arguments.output.resolve()
    destination = output.parent / f"{output.name}.fixture.json"
    if output.exists() or destination.exists() or destination.is_symlink():
        parser.error("--output and its metadata must be new; every frozen fixture stays immutable")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = capture(output, keep_scratch=arguments.keep_scratch)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"fixture": str(output), "metadata": str(destination)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
