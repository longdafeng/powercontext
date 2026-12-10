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

"""The fault-fixture capture command must stay usable and never overwrite evidence."""

from __future__ import annotations

import sys
from pathlib import Path

import capture_seekdb_recovery_fixture as capture
import pytest


def test_capture_refuses_to_overwrite_a_frozen_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "frozen"
    output.mkdir()
    monkeypatch.setattr(sys, "argv", ["capture_seekdb_recovery_fixture.py", "--output", str(output)])
    with pytest.raises(SystemExit) as refused:
        capture.main()
    assert refused.value.code == 2
    assert list(output.iterdir()) == []


def test_capture_requires_an_output_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["capture_seekdb_recovery_fixture.py"])
    with pytest.raises(SystemExit) as refused:
        capture.main()
    assert refused.value.code == 2


def test_capture_refuses_to_overwrite_fixture_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "frozen"
    metadata = tmp_path / "frozen.fixture.json"
    metadata.write_text("original evidence", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["capture_seekdb_recovery_fixture.py", "--output", str(output)])
    with pytest.raises(SystemExit) as refused:
        capture.main()
    assert refused.value.code == 2
    assert metadata.read_text(encoding="utf-8") == "original evidence"
    assert not output.exists()


def test_fault_opens_pidfd_before_sending_sigkill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Opening pidfd before SIGKILL prevents ESRCH races when the native process exits fast."""
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "seekdb.pid").write_text("43210\n", encoding="utf-8")
    events: list[tuple[str, int]] = []
    closed_instance = False

    class _Instance:
        def close(self) -> None:
            nonlocal closed_instance
            closed_instance = True

    async def fake_open(_module: object, _path: Path) -> _Instance:
        return _Instance()

    monkeypatch.setattr(capture.profile, "_open_instance", fake_open)
    monkeypatch.setattr(capture, "_open_pidfd", lambda pid: (events.append(("pidfd_open", pid)), 99)[1])
    monkeypatch.setattr(
        capture.signal, "pidfd_send_signal", lambda fd, sig: events.append((f"kill:{int(sig)}", fd)), raising=False
    )
    monkeypatch.setattr(capture, "await_native_exit", lambda fd: events.append(("await", fd)))
    monkeypatch.setattr(capture.os, "close", lambda fd: events.append(("close", fd)))

    assert capture.fault(tmp_path, object()) == 43210
    assert not closed_instance
    assert events == [
        ("pidfd_open", 43210),
        (f"kill:{int(capture.signal.SIGKILL)}", 99),
        ("await", 99),
        ("close", 99),
    ]


def test_fault_closes_instance_when_pidfd_open_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "seekdb.pid").write_text("43210\n", encoding="utf-8")
    closed_instance = False

    class _Instance:
        def close(self) -> None:
            nonlocal closed_instance
            closed_instance = True

    async def fake_open(_module: object, _path: Path) -> _Instance:
        return _Instance()

    monkeypatch.setattr(capture.profile, "_open_instance", fake_open)
    monkeypatch.setattr(capture, "_open_pidfd", lambda _pid: (_ for _ in ()).throw(ProcessLookupError()))

    with pytest.raises(ProcessLookupError):
        capture.fault(tmp_path, object())
    assert closed_instance


def test_fault_releases_instance_and_descriptor_when_signal_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "seekdb.pid").write_text("43210\n", encoding="utf-8")
    closed_instance = False
    closed_descriptors: list[int] = []

    class _Instance:
        def close(self) -> None:
            nonlocal closed_instance
            closed_instance = True

    async def fake_open(_module: object, _path: Path) -> _Instance:
        return _Instance()

    def fail_signal(_descriptor: int, _sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(capture.profile, "_open_instance", fake_open)
    monkeypatch.setattr(capture, "_open_pidfd", lambda _pid: 99)
    monkeypatch.setattr(capture.signal, "pidfd_send_signal", fail_signal, raising=False)
    monkeypatch.setattr(capture.os, "close", closed_descriptors.append)

    with pytest.raises(ProcessLookupError):
        capture.fault(tmp_path, object())
    assert closed_instance
    assert closed_descriptors == [99]
