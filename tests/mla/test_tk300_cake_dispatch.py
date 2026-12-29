# Copyright (c) 2026 by FlashInfer team.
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

"""Check TK300 row-page dispatch without allocating CUDA tensors."""

from types import SimpleNamespace

import pytest
import torch

from flashinfer.mla._sparse_mla_sm120 import cake_dsv41_mixed as cake


@pytest.mark.parametrize(
    "rows,chunks,splits,expected",
    [
        (32, 3, 4, -2),
        (40, 10, 1, -2),
        (127, 10, 1, 74),
        (128, 5, 2, -2),
        (257, 10, 1, -2),
        (2048, 10, 1, -2),
        (2049, 10, 1, 74),
        (128, 3, 4, 74),
    ],
)
def test_tk300_cake_body(monkeypatch, rows, chunks, splits, expected):
    facts = SimpleNamespace(num_sms=110)
    monkeypatch.setattr(cake, "_device_facts", lambda device: facts)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    monkeypatch.setattr(cake, "_tk300_tuning_enabled", lambda: True)
    call = SimpleNamespace(
        q=torch.empty(rows, 64, 512, device="meta"),
        indices=torch.empty(rows, 128, device="meta"),
        extra_indices=torch.empty(rows, 512, device="meta"),
        page_size=1,
        page_stride=528,
        extra_page_size=1,
        extra_page_stride=288,
        auto_variant=True,
        plan=SimpleNamespace(
            chunks_per_block=chunks, num_splits=splits, merge_body=7, decode_body=74
        ),
    )
    assert cake._tk300_decode_body(call) == expected
    if rows >= 128:
        call.auto_variant = False
        assert cake._tk300_decode_body(call) == 74
        call.auto_variant = True
        facts.num_sms = 120
        assert cake._tk300_decode_body(call) == 74
        facts.num_sms = 110
    call.page_stride = 544
    assert cake._tk300_decode_body(call) == 74
    call.page_stride = 528
    monkeypatch.setattr(cake, "_tk300_tuning_enabled", lambda: False)
    assert cake._tk300_decode_body(call) == 74
