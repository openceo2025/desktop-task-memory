"""ペットの絵 — 16×16 のドット絵。顔は気分ごとに替わる。

絵は文字の格子で書く（1 文字が 1 ドット）。``.`` は透明。体は共通で、
目・口・アンテナの色だけを気分ごとに差し替える。描くのは Tk の Canvas に
四角を並べるだけなので、画像のファイルも新しい依存も要らない。
"""

from __future__ import annotations

PALETTE = {
    "k": "#2b2d42",  # 輪郭
    "b": "#4f8cff",  # 体（r10 の青）
    "B": "#3a6fd8",  # 体の影
    "w": "#fbf8ef",  # 顔
    "e": "#2b2d42",  # 目
    "p": "#ff9fb5",  # ほっぺ
    "r": "#e5484d",  # ネクタイ
    "m": "#c2410c",  # 口
    "s": "#ffffff",  # 目の光
}

# アンテナの先の色（気分ごと）
LIGHT = {
    "idle": "#8bd3ff",
    "think": "#ffd166",
    "act": "#2ec46a",
    "listen": "#e5484d",
    "ask": "#f5a524",
    "happy": "#ff7ab6",
    "oops": "#e5484d",
    "sleep": "#a78bfa",
    "load": "#94a3b8",
}

BODY = [
    "................",
    "................",
    "....kkkkkkkk....",
    "...kbbbbbbbbk...",
    "..kbwwwwwwwwbk..",
    "..kbwwwwwwwwbk..",
    "..kbwwwwwwwwbk..",
    "..kbwwwwwwwwbk..",
    "..kbwwwwwwwwbk..",
    "..kbwwwwwwwwbk..",
    "...kbbbbbbbbk...",
    "....kkbrrbkk....",
    "...kbbbrrbbbk...",
    "..kbBbbrrbbBbk..",
    "..kbBbbbbbbBbk..",
    "...kkk....kkk...",
]

# 顔の部品（行, 列, 文字）。顔の白い所は 4〜11 列・4〜9 行。
EYES = {
    "open": [(6, 5, "e"), (7, 5, "e"), (6, 10, "e"), (7, 10, "e")],
    "blink": [(7, 5, "e"), (7, 6, "e"), (7, 9, "e"), (7, 10, "e")],
    "up": [(5, 6, "e"), (6, 6, "e"), (5, 10, "e"), (6, 10, "e")],
    "focus": [(6, 5, "e"), (6, 6, "e"), (7, 6, "e"), (6, 9, "e"), (6, 10, "e"), (7, 9, "e")],
    "wide": [(5, 5, "s"), (5, 6, "e"), (6, 5, "e"), (6, 6, "e"),
             (5, 9, "s"), (5, 10, "e"), (6, 9, "e"), (6, 10, "e")],
    "smile": [(6, 4, "e"), (5, 5, "e"), (6, 6, "e"), (6, 9, "e"), (5, 10, "e"), (6, 11, "e")],
    "cross": [(5, 4, "e"), (5, 6, "e"), (6, 5, "e"), (7, 4, "e"), (7, 6, "e"),
              (5, 9, "e"), (5, 11, "e"), (6, 10, "e"), (7, 9, "e"), (7, 11, "e")],
    "shut": [(7, 5, "e"), (7, 6, "e"), (7, 9, "e"), (7, 10, "e")],
}
MOUTHS = {
    "flat": [(9, 7, "m"), (9, 8, "m")],
    "smile": [(8, 6, "m"), (9, 7, "m"), (9, 8, "m"), (8, 9, "m")],
    "open": [(8, 7, "m"), (8, 8, "m"), (9, 7, "m"), (9, 8, "m")],
    "small": [(9, 7, "m")],
    "wavy": [(9, 6, "m"), (8, 7, "m"), (9, 8, "m"), (8, 9, "m")],
}
CHEEKS = [(8, 4, "p"), (8, 11, "p")]

MOODS = {
    #        目       口       ほっぺ  揺れ
    "idle": ("open", "small", True, False),
    "think": ("up", "flat", False, True),
    "act": ("focus", "flat", False, True),
    "listen": ("wide", "open", False, False),
    "ask": ("wide", "small", True, False),
    "happy": ("smile", "smile", True, True),
    "oops": ("cross", "wavy", False, False),
    "sleep": ("shut", "small", True, False),
    "load": ("shut", "flat", False, False),
}


def frame(mood: str, tick: int = 0) -> tuple[list[str], int]:
    """``mood`` の ``tick`` 番目の絵（文字の格子）と、上下の揺れ（ドット）。"""
    eyes, mouth, cheeks, bobs = MOODS.get(mood, MOODS["idle"])
    if mood == "idle" and tick % 14 == 13:
        eyes = "blink"
    grid = [list(row) for row in BODY]
    parts = list(EYES[eyes]) + list(MOUTHS[mouth]) + (CHEEKS if cheeks else [])
    for row, col, mark in parts:
        grid[row][col] = mark
    # アンテナ: 0 行目に光、1 行目に棒
    grid[1][7] = grid[1][8] = "k"
    grid[0][7] = grid[0][8] = "L"
    bob = (tick // 2) % 2 if bobs else 0
    return ["".join(row) for row in grid], bob


def light(mood: str, tick: int = 0) -> str:
    """アンテナの色。考えている・聞いているときは点滅する。"""
    colour = LIGHT.get(mood, LIGHT["idle"])
    if mood in ("think", "listen", "load") and tick % 2:
        return "#ffffff"
    return colour
