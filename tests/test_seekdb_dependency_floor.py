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

"""The seekdb extra and the lock must resolve the adapted seekdb 1.4.1 engine."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).parents[1]
ADAPTED_ENGINE = Version("1.4.1.post2")


def _declared_requirement() -> Requirement:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for item in project["project"]["optional-dependencies"]["seekdb"]:
        requirement = Requirement(item)
        if requirement.name == "pylibseekdb":
            return requirement
    raise AssertionError("the seekdb extra must declare pylibseekdb")  # noqa: TRY003


def _locked_version() -> Version:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = {package["name"]: package["version"] for package in lock["package"] if "version" in package}
    return Version(versions["pylibseekdb"])


def test_seekdb_extra_requires_the_adapted_engine() -> None:
    """An unlocked install must not resolve an engine generation this release never validated."""

    requirement = _declared_requirement()
    floors = [
        Version(specifier.version) for specifier in requirement.specifier if specifier.operator in {">=", "==", "~="}
    ]
    assert floors, requirement
    assert all(floor >= ADAPTED_ENGINE for floor in floors), requirement


def test_locked_engine_matches_the_declared_floor() -> None:
    """The tested lock and the declared floor must select the same engine generation."""

    requirement = _declared_requirement()
    locked = _locked_version()

    assert locked >= ADAPTED_ENGINE, locked
    assert locked in requirement.specifier, (locked, str(requirement))
