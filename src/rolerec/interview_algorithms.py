"""Original reference solutions for the ten Day6/7 practice topics.

These are AI-assisted references, not evidence that the learner solved them.
Inputs are validated; bool is not treated as an integer. No problem statements
or platform solutions are copied.
"""
from dataclasses import dataclass
import heapq


def _ints(values, *, nonnegative=False):
    if type(values) not in (list, tuple) or any(type(v) is not int for v in values):
        raise ValueError("expected a list/tuple of non-bool integers")
    if nonnegative and any(v < 0 for v in values):
        raise ValueError("expected nonnegative values")
    return values


@dataclass(eq=False)
class ListNode:
    value: int
    next: "ListNode | None" = None


def _validate_nodes(head, seen=None, *, sorted_values=False):
    seen = set() if seen is None else seen
    last = None
    while head is not None:
        if type(head) is not ListNode or type(head.value) is not int or id(head) in seen:
            raise ValueError("invalid/cyclic/shared linked nodes")
        seen.add(id(head))
        if sorted_values and last is not None and head.value < last:
            raise ValueError("input list is not sorted")
        last, head = head.value, head.next
    return seen


def reverse_k_group(head, k):
    """LC25 topic: rewire complete k-node groups; leave incomplete suffix."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive non-bool integer")
    _validate_nodes(head)
    sentinel = ListNode(0, head)
    before = sentinel
    while True:
        end = before
        for _ in range(k):
            end = end.next
            if end is None:
                return sentinel.next
        after = end.next
        previous, current = after, before.next
        while current is not after:
            following = current.next
            current.next = previous
            previous, current = current, following
        first = before.next
        before.next = end
        before = first


def max_subarray(values):
    """LC53 topic: maximum sum over nonempty contiguous intervals."""
    _ints(values)
    if not values:
        raise ValueError("a nonempty sequence is required")
    ending = best = values[0]
    for value in values[1:]:
        ending = max(value, ending + value)
        best = max(best, ending)
    return best


def max_product_subarray(values):
    """LC152 topic: track both signs, because a negative exchanges extrema."""
    _ints(values)
    if not values:
        raise ValueError("a nonempty sequence is required")
    low = high = best = values[0]
    for value in values[1:]:
        candidates = (value, low * value, high * value)
        low, high = min(candidates), max(candidates)
        best = max(best, high)
    return best


def longest_palindrome(text):
    """LC5 topic: expand odd/even centers; earliest start breaks length ties."""
    if type(text) is not str:
        raise ValueError("text must be str")
    best_start = best_length = 0
    for center in range(len(text)):
        for right in (center, center + 1):
            left = center
            while left >= 0 and right < len(text) and text[left] == text[right]:
                length = right - left + 1
                if length > best_length or (length == best_length and left < best_start):
                    best_start, best_length = left, length
                left -= 1
                right += 1
    return text[best_start:best_start + best_length]


def merge_k_lists(heads):
    """LC23 topic: heap merge sorted disjoint lists, reusing their nodes."""
    if type(heads) not in (list, tuple):
        raise ValueError("heads must be list/tuple")
    seen, heap = set(), []
    for index, head in enumerate(heads):
        _validate_nodes(head, seen, sorted_values=True)
        if head is not None:
            heapq.heappush(heap, (head.value, index, head))
    sentinel = tail = ListNode(0)
    while heap:
        _, index, node = heapq.heappop(heap)
        following = node.next
        tail.next, tail = node, node
        if following is not None:
            heapq.heappush(heap, (following.value, index, following))
    tail.next = None
    return sentinel.next


def coin_change(coins, amount):
    """LC322 topic: unlimited positive denominations; duplicates normalized."""
    _ints(coins)
    if any(c <= 0 for c in coins) or type(amount) is not int or amount < 0:
        raise ValueError("positive coin values and a nonnegative amount are required")
    dp = [0] + [amount + 1] * amount
    denominations = sorted(set(coins))
    for value in range(1, amount + 1):
        for coin in denominations:
            if coin > value:
                break
            dp[value] = min(dp[value], dp[value - coin] + 1)
    return dp[amount] if dp[amount] <= amount else -1


def rob_houses(values):
    """LC198 topic: best sum with no adjacent selected position; empty -> 0."""
    _ints(values, nonnegative=True)
    previous, current = 0, 0
    for value in values:
        previous, current = current, max(current, previous + value)
    return current


def longest_common_subsequence(first, second):
    """LC1143 topic: rolling dynamic programming, O(min(m,n)) memory."""
    if type(first) is not str or type(second) is not str:
        raise ValueError("both arguments must be strings")
    if len(second) > len(first):
        first, second = second, first
    dp = [0] * (len(second) + 1)
    for a in first:
        diagonal = 0
        for index, b in enumerate(second, 1):
            old = dp[index]
            dp[index] = diagonal + 1 if a == b else max(dp[index], dp[index - 1])
            diagonal = old
    return dp[-1]


def daily_temperatures(values):
    """LC739 topic: distance to next strictly higher value, else zero."""
    _ints(values)
    result, stack = [0] * len(values), []
    for index, value in enumerate(values):
        while stack and values[stack[-1]] < value:
            earlier = stack.pop()
            result[earlier] = index - earlier
        stack.append(index)
    return result


def largest_rectangle(heights):
    """LC84 topic: largest rectangle over unit-width nonnegative bars."""
    _ints(heights, nonnegative=True)
    stack, best = [], 0
    for right in range(len(heights) + 1):
        value = heights[right] if right < len(heights) else 0
        start = right
        while stack and stack[-1][1] > value:
            start, height = stack.pop()
            best = max(best, height * (right - start))
        if not stack or stack[-1][1] < value:
            stack.append((start, value))
    return best
