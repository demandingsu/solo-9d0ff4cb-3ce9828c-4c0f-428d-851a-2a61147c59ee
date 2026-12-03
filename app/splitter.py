"""自动拆页的切线求解。

馆员给出每刀的“预定列”和“可移动区间”，求解器要在这些窗口内选出
一组从左到右严格递增的切线，使：

1. 每一页宽度（首尾页含图边）都不小于 ``min_page_width``；
2. 任何已登记引文的**内部**不被切线穿过。切线贴着引文左/右边缘是允许的
   （半开框 ``[x0, x1)`` 的内部列为 ``x0+1 .. x1-1``）；
3. 在全部合规方案中，``sum(|published_i - planned_i|)`` 最小。

同一代价下取更靠左的解（后刀同代价时优先更靠左的前刀），结果确定可复现。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class CutWindow:
    """一刀的预定列与闭区间可移动范围。"""

    planned: int
    lo: int
    hi: int


class NoFeasibleSplit(Exception):
    """在给定约束下不存在合规切线组合。"""


def forbidden_columns(boxes: Iterable[Sequence[int]], width: int) -> bytearray:
    """标记被引文内部占用的像素列（1 = 不可落刀）。

    引文半开框 ``[x0, x1)`` 占列 ``x0 .. x1-1``；切线 c 落在列 ``c-1`` 与
    ``c`` 之间，所以只有严格内部的列 ``x0+1 .. x1-1`` 禁止落刀，``c=x0``
    （贴左缘）与 ``c=x1``（贴右缘）都合法。
    """
    forbidden = bytearray(width)
    for box in boxes:
        x0, _, x1, _ = box
        start = max(int(x0) + 1, 0)
        end = min(int(x1), width)
        if start < end:
            forbidden[start:end] = b"\x01" * (end - start)
    return forbidden


def _window_forbidden_reason(index: int, window: CutWindow, width: int) -> str:
    return (
        f"第 {index + 1} 刀（预定列 {window.planned}，可移动区间 "
        f"[{window.lo}, {window.hi}]）在剔除引文内部与图边后没有任何可用列"
    )


def solve_cuts(
    width: int,
    min_page_width: int,
    windows: Sequence[CutWindow],
    forbidden: bytearray,
) -> List[int]:
    """求解使总移动列数最小的合规切线；无解抛 :class:`NoFeasibleSplit`。

    允许的可落刀列：``[1, width-1] ∩ [lo, hi]``，且不落在禁止列（引文内部）。
    页宽约束（含首尾页贴图边）：
    ``cut0 >= min_page_width``、``cut_{i+1} - cut_i >= min_page_width``、
    ``width - cut_{n-1} >= min_page_width``。
    同总代价时依次优先：更靠左的第一刀、更靠左的后续刀（结果确定）。
    """
    if min_page_width < 1:
        raise ValueError("min_page_width 必须是正整数")
    n = len(windows)
    if n == 0:
        if width < min_page_width:
            raise NoFeasibleSplit(
                f"最小页宽 {min_page_width} 大于旋转后图宽 {width}，单页也不达标"
            )
        return []
    if (n + 1) * min_page_width > width:
        raise NoFeasibleSplit(
            f"{n + 1} 页各需至少 {min_page_width} 列，合计 {(n + 1) * min_page_width} 列，"
            f"超过旋转后图宽 {width} 列"
        )

    # 每一刀在自身窗口内的全部合法候选（尚不考虑刀间距）。
    candidate_lists: List[List[int]] = []
    for i, w in enumerate(windows):
        low = max(w.lo, 1)
        high = min(w.hi, width - 1)
        if i == 0:
            low = max(low, min_page_width)  # 首页贴左图边
        candidates = [c for c in range(low, high + 1) if not forbidden[c]]
        if not candidates:
            raise NoFeasibleSplit(_window_forbidden_reason(i, w, width))
        candidate_lists.append(candidates)

    # 动态规划：dp[i][c] = 前 i 刀落在 c 时的最小累计移动量；
    # 记录同代价下更靠左的前驱，保证确定性。
    dp: Dict[int, int] = {c: abs(c - windows[0].planned) for c in candidate_lists[0]}
    back: List[Dict[int, int]] = []

    for i in range(1, n):
        prev_positions = sorted(dp)
        cur: Dict[int, int] = {}
        cur_back: Dict[int, int] = {}
        best_cost = None
        best_pos = None
        ptr = 0
        for c in candidate_lists[i]:
            limit = c - min_page_width
            while ptr < len(prev_positions) and prev_positions[ptr] <= limit:
                p = prev_positions[ptr]
                cost = dp[p]
                if (
                    best_cost is None
                    or cost < best_cost
                    or (cost == best_cost and p < best_pos)
                ):
                    best_cost, best_pos = cost, p
                ptr += 1
            if best_cost is None:
                continue
            cur[c] = best_cost + abs(c - windows[i].planned)
            cur_back[c] = best_pos
        if not cur:
            raise NoFeasibleSplit(
                f"第 {i + 1} 刀找不到能与前 {i} 刀同时满足最小页宽 "
                f"{min_page_width} 列的落点；请放宽可移动区间或减小最小页宽"
            )
        dp = cur
        back.append(cur_back)

    # 末刀须留足右侧页宽。
    finals = [c for c in dp if width - c >= min_page_width]
    if not finals:
        raise NoFeasibleSplit(
            f"末刀落点都使最后一页不足最小页宽 {min_page_width} 列；"
            "请放宽窗口上界或减小最小页宽"
        )
    last = min(finals, key=lambda c: (dp[c], c))
    cuts: List[int] = [last]
    for i in range(n - 1, 0, -1):
        last = back[i - 1][last]
        cuts.append(last)
    cuts.reverse()
    return cuts
