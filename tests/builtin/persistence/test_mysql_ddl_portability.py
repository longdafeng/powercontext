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

"""Registered MySQL DDL must reach a seekdb 1.4.1 engine without native storage defaults.

seekdb 1.4.1 rejects the captured `COMPRESSION = 'zstd_1.3.8'` table default with
error 1210. The frozen resources keep their historical identity, so the execution
boundary is the only place that may drop these server-selected defaults.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from powercontext.builtin.persistence.migrations.mysql_schema import _without_native_defaults

RESOURCES = Path(__file__).parents[3] / "src" / "powercontext" / "builtin" / "persistence" / "migrations"
SERVER_RESOURCES = RESOURCES / "server_resources"
_TABLE_NATIVE_DEFAULTS = re.compile(
    r"ORGANIZATION\s+INDEX|ROW_FORMAT\s*=\s*DYNAMIC|COMPRESSION\s*=|BLOCK_SIZE\s*=\s*16384"
    r"|TABLET_SIZE\s*=|PCTFREE\s*=|REPLICA_NUM\s*=|USE_BLOOM_FILTER\s*=|ENABLE_MACRO_BLOCK_BLOOM_FILTER\s*=",
    re.IGNORECASE,
)
_INDEX_NATIVE_DEFAULTS = re.compile(r"BLOCK_SIZE\s+16384", re.IGNORECASE)


def _statements(payload: Any) -> Iterator[str]:
    if isinstance(payload, dict):
        for key in ("statements", "mysql"):
            value = payload.get(key)
            if isinstance(value, list):
                yield from (item for item in value if isinstance(item, str))
        for value in payload.values():
            yield from _statements(value)
    elif isinstance(payload, list):
        for item in payload:
            yield from _statements(item)


def _registered_statements() -> Iterator[tuple[Path, str]]:
    for resource in sorted(SERVER_RESOURCES.rglob("*.json")):
        payload = json.loads(resource.read_text(encoding="utf-8"))
        for statement in _statements(payload):
            if statement.lstrip().upper().startswith(("CREATE TABLE ", "CREATE FULLTEXT INDEX ", "ALTER TABLE ")):
                yield resource, statement


def test_registered_ddl_never_sends_native_storage_defaults() -> None:
    checked = 0
    for resource, statement in _registered_statements():
        portable = _without_native_defaults(statement)
        assert "zstd_1.3.8" not in portable, resource
        if statement.lstrip().upper().startswith("CREATE TABLE "):
            assert not _TABLE_NATIVE_DEFAULTS.search(portable), (resource, portable[-400:])
        else:
            assert not _INDEX_NATIVE_DEFAULTS.search(portable), (resource, portable[-400:])
        checked += 1
    assert checked > 100, checked


def test_portable_ddl_keeps_declared_semantics() -> None:
    statement = (
        "CREATE TABLE `pc_example` (\n"
        "  `scope_id` varchar(256) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,\n"
        "  PRIMARY KEY (`scope_id`)\n"
        ") ORGANIZATION INDEX DEFAULT CHARSET = utf8mb4 ROW_FORMAT = DYNAMIC COMPRESSION = 'zstd_1.3.8'"
        " BLOCK_SIZE = 16384 TABLET_SIZE = 134217728 PCTFREE = 0"
    )

    assert _TABLE_NATIVE_DEFAULTS.search(statement) is not None
    portable = _without_native_defaults(statement)

    assert "`scope_id` varchar(256) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL" in portable
    assert "PRIMARY KEY (`scope_id`)" in portable
    assert "DEFAULT CHARSET = utf8mb4" in portable
    assert _TABLE_NATIVE_DEFAULTS.search(portable) is None
    assert "COMPRESSION" not in portable.upper()
