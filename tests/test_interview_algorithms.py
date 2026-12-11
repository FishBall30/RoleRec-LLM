import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rolerec.interview_algorithms import (ListNode, reverse_k_group, max_subarray, max_product_subarray,
    longest_palindrome, merge_k_lists, coin_change, rob_houses, longest_common_subsequence,
    daily_temperatures, largest_rectangle)


def nodes(values):
    head = None
    for value in reversed(values):
        head = ListNode(value, head)
    return head


def values(head):
    result, seen = [], set()
    while head:
        if id(head) in seen:
            raise AssertionError("output cycle")
        seen.add(id(head))
        result.append(head.value)
        head = head.next
    return result


class AlgorithmTests(unittest.TestCase):
    def test_reverse_groups_oracle(self):
        for length in range(9):
            for k in range(1, 11):
                source = list(range(length))
                expected = sum([source[i:i + k][::-1] if i + k <= length else source[i:i + k]
                                for i in range(0, length, k)], [])
                self.assertEqual(values(reverse_k_group(nodes(source), k)), expected)

    def test_heap_merge_oracle_and_alias_rejection(self):
        options = [[], [1], [1, 1], [-2, 3]]
        for parts in itertools.product(options, repeat=3):
            self.assertEqual(values(merge_k_lists([nodes(x) for x in parts])), sorted(sum(list(parts), [])))
        head = nodes([1, 2])
        with self.assertRaises(ValueError):
            merge_k_lists([head, head])
        with self.assertRaises(ValueError):
            merge_k_lists([nodes([2, 1])])
        head.next.next = head
        with self.assertRaises(ValueError):
            reverse_k_group(head, 2)

    def test_interval_dp_exhaustive(self):
        for length in range(1, 6):
            for source in itertools.product((-2, 0, 3), repeat=length):
                intervals = [source[i:j] for i in range(length) for j in range(i + 1, length + 1)]
                self.assertEqual(max_subarray(source), max(map(sum, intervals)))
                self.assertEqual(max_product_subarray(source), max(map(math.prod, intervals)))

    def test_palindrome_exhaustive(self):
        for length in range(7):
            for chars in itertools.product('ab', repeat=length):
                text = ''.join(chars)
                candidates = [(j - i, -i, text[i:j]) for i in range(length + 1)
                              for j in range(i, length + 1) if text[i:j] == text[i:j][::-1]]
                self.assertEqual(longest_palindrome(text), max(candidates)[2])

    def test_coin_change_breadth_first_oracle(self):
        for coins in ([], [1], [2, 3], [2, 2, 5], [3, 7]):
            for amount in range(20):
                frontier, seen, depth, expected = {0}, {0}, 0, -1
                while frontier:
                    if amount in frontier:
                        expected = depth
                        break
                    next_values = {x + c for x in frontier for c in coins if x + c <= amount} - seen
                    seen |= next_values
                    frontier, depth = next_values, depth + 1
                self.assertEqual(coin_change(coins, amount), expected)

    def test_rob_exhaustive_subset_oracle(self):
        for length in range(6):
            for source in itertools.product((0, 1, 4), repeat=length):
                expected = max((sum(v for i, v in enumerate(source) if mask >> i & 1)
                                for mask in range(1 << length) if not (mask & (mask << 1))), default=0)
                self.assertEqual(rob_houses(source), expected)

    def test_lcs_subsequence_enumeration(self):
        texts = [''.join(x) for n in range(4) for x in itertools.product('ab', repeat=n)]
        def subs(text):
            return {''.join(c for i, c in enumerate(text) if mask >> i & 1) for mask in range(1 << len(text))}
        for a in texts:
            for b in texts:
                self.assertEqual(longest_common_subsequence(a, b), max(map(len, subs(a) & subs(b))))

    def test_monotone_stacks_exhaustive(self):
        for n in range(6):
            for source in itertools.product((0, 1, 3), repeat=n):
                expected = [next((j - i for j in range(i + 1, n) if source[j] > source[i]), 0) for i in range(n)]
                self.assertEqual(daily_temperatures(source), expected)
                area = max((min(source[i:j]) * (j - i) for i in range(n) for j in range(i + 1, n + 1)), default=0)
                self.assertEqual(largest_rectangle(source), area)

    def test_invalid_and_empty_contracts(self):
        for fn in (max_subarray, max_product_subarray):
            with self.assertRaises(ValueError): fn([])
        for fn in (max_subarray, max_product_subarray, rob_houses, daily_temperatures, largest_rectangle):
            with self.assertRaises(ValueError): fn([True])
        for coins, amount in (([0], 1), ([-1], 3), ([1], -1), ([1], True)):
            with self.assertRaises(ValueError): coin_change(coins, amount)
        with self.assertRaises(ValueError): largest_rectangle([-1])
        self.assertEqual(longest_palindrome(''), '')
        self.assertEqual(rob_houses([]), 0)
        self.assertEqual(largest_rectangle([]), 0)
        self.assertEqual(merge_k_lists([]), None)


if __name__ == '__main__':
    unittest.main()
