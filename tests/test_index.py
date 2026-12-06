"""模型索引：状态机、进度与 pin 约束。"""

import unittest

from mmm.index import Entry, LoadState, ModelIndex
from tests.helpers import manifest, seg


class TestModelIndex(unittest.TestCase):
    def _entry(self) -> Entry:
        mf = manifest("m", "v1", [seg("a", 10, 0), seg("b", 20, 1)])
        return Entry(model="m", version="v1", manifest=mf)

    def test_progress_and_state(self):
        e = self._entry()
        self.assertEqual(e.state, LoadState.ABSENT)
        self.assertEqual(e.progress, 0.0)

        e.state = LoadState.LOADING
        e.loaded_sids.append("a")
        self.assertEqual(e.progress, 0.5)
        self.assertEqual(e.loaded_bytes, 10)
        self.assertEqual([s.sid for s in e.remaining_segments], ["b"])

    def test_ready_requires_all_segments(self):
        e = self._entry()
        e.state = LoadState.LOADING
        e.loaded_sids[:] = ["a"]
        # 未装完就标 READY 必须被不变量抓到
        e.state = LoadState.READY
        index = ModelIndex()
        index._entries[e.key] = e
        with self.assertRaises(AssertionError):
            index.assert_invariants()

    def test_absent_cannot_carry_pins(self):
        e = self._entry()
        e.pins = 1
        index = ModelIndex()
        index._entries[e.key] = e
        with self.assertRaises(AssertionError):
            index.assert_invariants()


if __name__ == "__main__":
    unittest.main()
