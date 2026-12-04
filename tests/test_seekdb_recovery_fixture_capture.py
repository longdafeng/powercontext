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

from tests import seekdb_support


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


def test_capture_reuses_the_shared_acceptance_helpers() -> None:
    """The gate and the capture command must agree on sentinels and engine lookup."""
    assert capture.seed_recovery_sentinels is seekdb_support.seed_recovery_sentinels
    assert capture.native_engine_path is seekdb_support.native_engine_path


def test_capture_uses_the_gate_database() -> None:
    assert capture.DATABASE == "powercontext"
