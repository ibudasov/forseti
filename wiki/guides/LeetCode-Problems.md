# LeetCode Problems

## 1. Stateful Systems, Caches & Stream Design

1. [#146 — LRU Cache](https://leetcode.com/problems/lru-cache/) (Medium) — Cache eviction (`HashMap` + doubly linked list).
2. [#981 — Time Based Key-Value Store](https://leetcode.com/problems/time-based-key-value-store/) (Medium) — Versioned/timestamped state lookup (`HashMap` + binary search).
3. [#1146 — Snapshot Array](https://leetcode.com/problems/snapshot-array/) (Medium) — Space-efficient point-in-time state snapshots.
4. [#2034 — Stock Price Fluctuation](https://leetcode.com/problems/stock-price-fluctuation/) (Medium) — Out-of-order stream updates and corrections.
5. [#341 — Flatten Nested List Iterator](https://leetcode.com/problems/flatten-nested-list-iterator/) (Medium) — Lazy traversal of nested lists with a stack.
6. [#208 — Implement Trie (Prefix Tree)](https://leetcode.com/problems/implement-trie-prefix-tree/) (Medium) — Prefix routing and dictionary lookup.
7. [#380 — Insert Delete GetRandom O(1)](https://leetcode.com/problems/insert-delete-getrandom-o1/) (Medium) — Uniform random sampling with $O(1)$ updates.
8. [#1472 — Design Browser History](https://leetcode.com/problems/design-browser-history/) (Medium) — Stateful cursor and navigation API design.
9. [#703 — Kth Largest Element in a Stream](https://leetcode.com/problems/kth-largest-element-in-a-stream/) (Easy) — Bounded min-heap over an unbounded stream.
10. [#295 — Find Median from Data Stream](https://leetcode.com/problems/find-median-from-data-stream/) (Hard) — Live streaming median using two heaps.

## 2. Log Parsing, Strings, Hashing & Stacks

11. [#49 — Group Anagrams](https://leetcode.com/problems/group-anagrams/) (Medium) — Canonical hash keys for record bucketing.
12. [#937 — Reorder Data in Log Files](https://leetcode.com/problems/reorder-data-in-log-files/) (Medium) — Structured log parsing and custom comparators.
13. [#71 — Simplify Path](https://leetcode.com/problems/simplify-path/) (Medium) — File-path normalization with a stack.
14. [#394 — Decode String](https://leetcode.com/problems/decode-string/) (Medium) — Nested string expansion using stacks.
15. [#20 — Valid Parentheses](https://leetcode.com/problems/valid-parentheses/) (Easy) — Delimiter matching with a stack.
16. [#150 — Evaluate Reverse Polish Notation](https://leetcode.com/problems/evaluate-reverse-polish-notation/) (Medium) — Token-stream evaluation and operator dispatch.
17. [#539 — Minimum Time Difference](https://leetcode.com/problems/minimum-time-difference/) (Medium) — Timestamp parsing and circular wrap-around handling.
18. [#128 — Longest Consecutive Sequence](https://leetcode.com/problems/longest-consecutive-sequence/) (Medium) — $O(N)$ set-based streak detection.
19. [#68 — Text Justification](https://leetcode.com/problems/text-justification/) (Hard) — Line-width packing and whitespace formatting.

## 3. Sliding Windows & Intervals

20. [#3 — Longest Substring Without Repeating Characters](https://leetcode.com/problems/longest-substring-without-repeating-characters/) (Medium) — Dynamic sliding window.
21. [#424 — Longest Repeating Character Replacement](https://leetcode.com/problems/longest-repeating-character-replacement/) (Medium) — Sliding window with replacement budget.
22. [#76 — Minimum Window Substring](https://leetcode.com/problems/minimum-window-substring/) (Hard) — Frequency-matched sliding window.
23. [#239 — Sliding Window Maximum](https://leetcode.com/problems/sliding-window-maximum/) (Hard) — Monotonic deque for rolling-window maxima.
24. [#56 — Merge Intervals](https://leetcode.com/problems/merge-intervals/) (Medium) — Consolidating overlapping intervals.
25. [#57 — Insert Interval](https://leetcode.com/problems/insert-interval/) (Medium) — Incremental interval insertion without full re-sort.
26. [#986 — Interval List Intersections](https://leetcode.com/problems/interval-list-intersections/) (Medium) — Two-pointer intersection across sorted interval lists.
27. [#435 — Non-overlapping Intervals](https://leetcode.com/problems/non-overlapping-intervals/) (Medium) — Greedy interval conflict removal.
28. [#2406 — Divide Intervals Into Minimum Number of Groups](https://leetcode.com/problems/divide-intervals-into-minimum-number-of-groups/) (Medium) — Peak overlap / minimum concurrent groups (min-heap or line sweep).

## 4. Heaps, Top-K Analytics & Task Queues

29. [#347 — Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium) — Min-heap or bucket sort for frequency ranking.
30. [#692 — Top K Frequent Words](https://leetcode.com/problems/top-k-frequent-words/) (Medium) — Top-$K$ ranking with lexicographical tie-breaking.
31. [#215 — Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/) (Medium) — Bounded min-heap or Quickselect.
32. [#621 — Task Scheduler](https://leetcode.com/problems/task-scheduler/) (Medium) — Throttled scheduling with cooldown intervals.
33. [#1834 — Single-Threaded CPU](https://leetcode.com/problems/single-threaded-cpu/) (Medium) — Event-loop task queue simulation (arrival sort + min-heap).
34. [#23 — Merge k Sorted Lists](https://leetcode.com/problems/merge-k-sorted-lists/) (Hard) — Merging $K$ sorted streams with a min-heap.

## 5. Graphs — Dependencies, Entity Resolution & Routing

35. [#200 — Number of Islands](https://leetcode.com/problems/number-of-islands/) (Medium) — Grid connected-components traversal (BFS/DFS).
36. [#994 — Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) (Medium) — Multi-source BFS propagation.
37. [#1091 — Shortest Path in Binary Matrix](https://leetcode.com/problems/shortest-path-in-binary-matrix/) (Medium) — Unweighted 8-directional grid BFS.
38. [#1293 — Shortest Path in a Grid with Obstacles Elimination](https://leetcode.com/problems/shortest-path-in-a-grid-with-obstacles-elimination/) (Hard) — State-augmented BFS `(row, col, remaining_budget)`.
39. [#207 — Course Schedule](https://leetcode.com/problems/course-schedule/) (Medium) — Cycle detection in a directed graph.
40. [#210 — Course Schedule II](https://leetcode.com/problems/course-schedule-ii/) (Medium) — Topological sort of a dependency DAG.
41. [#2115 — Find All Possible Recipes from Given Supplies](https://leetcode.com/problems/find-all-possible-recipes-from-given-supplies/) (Medium) — Multi-stage dependency resolution (Kahn's algorithm / DFS).
42. [#721 — Accounts Merge](https://leetcode.com/problems/accounts-merge/) (Medium) — Entity resolution across shared attributes (Union-Find or DFS).
43. [#399 — Evaluate Division](https://leetcode.com/problems/evaluate-division/) (Medium) — Weighted graph ratio queries.
44. [#743 — Network Delay Time](https://leetcode.com/problems/network-delay-time/) (Medium) — Single-source shortest path (Dijkstra's algorithm).
45. [#787 — Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/) (Medium) — Hop-constrained shortest path.
46. [#815 — Bus Routes](https://leetcode.com/problems/bus-routes/) (Hard) — Bipartite route-stop graph for minimum-hop BFS.

## 6. Trees, Hierarchies & Wildcard Search

47. [#102 — Binary Tree Level Order Traversal](https://leetcode.com/problems/binary-tree-level-order-traversal/) (Medium) — Level-by-level BFS traversal.
48. [#98 — Validate Binary Search Tree](https://leetcode.com/problems/validate-binary-search-tree/) (Medium) — Recursive bound propagation.
49. [#236 — Lowest Common Ancestor of a Binary Tree](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-tree/) (Medium) — Bottom-up lowest common ancestor lookup.
50. [#2096 — Step-By-Step Directions From a Binary Tree Node to Another](https://leetcode.com/problems/step-by-step-directions-from-a-binary-tree-node-to-another/) (Medium) — Lowest common ancestor and path reconstruction.
51. [#211 — Design Add and Search Words Data Structure](https://leetcode.com/problems/design-add-and-search-words-data-structure/) (Medium) — Trie with wildcard (`.`) DFS search.
52. [#297 — Serialize and Deserialize Binary Tree](https://leetcode.com/problems/serialize-and-deserialize-binary-tree/) (Hard) — Lossless tree serialization and parsing.

## 7. Binary Search on Thresholds & Capacity

53. [#278 — First Bad Version](https://leetcode.com/problems/first-bad-version/) (Easy) — Monotonic predicate binary search.
54. [#33 — Search in Rotated Sorted Array](https://leetcode.com/problems/search-in-rotated-sorted-array/) (Medium) — Modified binary search on a rotated array.
55. [#875 — Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/) (Medium) — Binary search on processing rate.
56. [#1011 — Capacity To Ship Packages Within D Days](https://leetcode.com/problems/capacity-to-ship-packages-within-d-days/) (Medium) — Binary search on batch capacity.

## 8. Dynamic Programming, Memoization & Backtracking

57. [#79 — Word Search](https://leetcode.com/problems/word-search/) (Medium) — Grid DFS backtracking with state restoration.
58. [#139 — Word Break](https://leetcode.com/problems/word-break/) (Medium) — Dictionary string segmentation (1D DP or BFS + memoization).
59. [#72 — Edit Distance](https://leetcode.com/problems/edit-distance/) (Medium) — Levenshtein edit distance (2D DP).
60. [#329 — Longest Increasing Path in a Matrix](https://leetcode.com/problems/longest-increasing-path-in-a-matrix/) (Hard) — DFS + memoization on an implicit DAG.
