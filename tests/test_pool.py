"""内存池：引用计数、持有量与预算不变量。"""

import unittest

from mmm.pool import MemoryPool, OutOfMemoryError


class TestMemoryPool(unittest.TestCase):
    def test_commit_and_refcount(self):
        pool = MemoryPool(100)
        self.assertTrue(pool.commit_segment("s1", 30))
        self.assertFalse(pool.commit_segment("s1", 30))  # 共享：只加引用
        self.assertEqual(pool.resident_bytes, 30)       # 不重复占字节
        self.assertEqual(pool.segment_refcount("s1"), 2)

        pool.release_segment("s1")
        self.assertEqual(pool.segment_refcount("s1"), 1)
        self.assertTrue(pool.segment_resident("s1"))
        pool.release_segment("s1")
        self.assertFalse(pool.segment_resident("s1"))    # 最后引用消失才回收
        self.assertEqual(pool.resident_bytes, 0)

    def test_holds_share_same_budget(self):
        pool = MemoryPool(100)
        pool.commit_segment("s1", 60)
        pool.hold("reserve:entry=a@v1", 30)
        self.assertEqual(pool.free, 10)
        with self.assertRaises(OutOfMemoryError):
            pool.hold("temp:req=r1", 20)
        pool.hold("temp:req=r1", 10)
        self.assertEqual(pool.used, 100)
        with self.assertRaises(OutOfMemoryError):
            pool.commit_segment("s2", 1)

    def test_adjust_hold_then_release(self):
        pool = MemoryPool(100)
        pool.hold("reserve:entry=a@v1", 50)
        pool.adjust_hold("reserve:entry=a@v1", -20)  # 段提交，预留缩减
        self.assertEqual(pool.hold_amount("reserve:entry=a@v1"), 30)
        self.assertEqual(pool.free, 70)
        self.assertEqual(pool.release_hold("reserve:entry=a@v1"), 30)
        self.assertEqual(pool.free, 100)

    def test_duplicate_hold_tag_rejected(self):
        pool = MemoryPool(100)
        pool.hold("temp:req=r1", 10)
        with self.assertRaises(KeyError):
            pool.hold("temp:req=r1", 5)

    def test_invariant_enforced(self):
        pool = MemoryPool(10)
        with self.assertRaises(OutOfMemoryError):
            pool.commit_segment("s1", 11)
        pool.assert_invariants()


if __name__ == "__main__":
    unittest.main()
