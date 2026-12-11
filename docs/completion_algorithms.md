# 原计划 Day6–7 十题的实现与个人练习

对应原计划五组/天、共十个实现，代码见 [interview_algorithms.py](../src/rolerec/interview_algorithms.py)，独立枚举/性质检验见 [test_interview_algorithms.py](../tests/test_interview_algorithms.py)。这是 AI 协助实现并执行的工程证据，不能作为用户闭卷完成或面试掌握的证明。

| 主题 | 函数 | 核心不变量 | 时间 / 额外空间 |
|---|---|---|---|
| LC25 K组反转链表 | reverse_k_group | 只反转已确认完整的 k 段，尾部不足 k 保留 | O(n) / 校验访问集合 O(n) |
| LC53 最大子数组 | max_subarray | 当前状态必须以本元素结束 | O(n) / O(1) |
| LC152 最大乘积子数组 | max_product_subarray | 同时维护以当前位置结束的最大、最小积 | O(n) / O(1) |
| LC5 最长回文子串 | longest_palindrome | 枚举奇偶中心扩张；同长保留较早开始位置 | O(n²) / O(1)，返回子串另计 |
| LC23 合并K有序链表 | merge_k_lists | heap 是各未消费链表的最小头 | O(n log k) / heap O(k)，别名/环校验 O(n) |
| LC322 零钱兑换 | coin_change | dp[a] 是组成 a 的最少硬币数 | O(a c + c log c) / O(a+c) |
| LC198 非相邻最大和 | rob_houses | 选当前只能加前两位最优 | O(n) / O(1) |
| LC1143 最长公共子序列 | longest_common_subsequence | 滚动行保留左、上、左上 | O(mn) / O(min(m,n)) |
| LC739 每日温度 | daily_temperatures | 栈中尚未找到更高温度的索引单调不增 | O(n) / O(n) |
| LC84 柱状图最大矩形 | largest_rectangle | 弹栈时当前位置给出右边界 | O(n) / O(n) |

合同：整型排除 bool；硬币必须正数并去重；房屋金额/柱高非负；非空子数组问题对空输入报错。链表入口拒绝环和跨链表共享节点，避免原地改链造成隐藏破坏。字符串接受 Python Unicode 字符，不擅自把字符当字节。

手推练习按“定义状态→写转移/不变量→找反例→复杂度→闭卷重写”做，记录个人开始/结束时间和错误，不复制运行日志当个人成绩。建议分别手推：k=3 且尾部2节点、全负数组、包含负数和零的乘积、偶数回文、多个链表相同值、不可达零钱、空房屋、重复字符 LCS、相同温度、相同高度柱。已有测试通过不替代此过程。

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -p test_interview_algorithms.py -v
```

个人练习记录：日期/题目/是否闭卷/耗时/第一次失败输入/解释不变量/复盘结论，均由本人实际填写；当前没有预填个人通过率。
