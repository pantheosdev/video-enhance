from pathlib import Path

scope = {}
exec(Path(__file__).with_name("gate.txt").read_text(), scope)
eligible = scope["eligible_size"]


def check(sizes, expected, j=1, slots=(0, 1, 2)):
    assert eligible(sizes, list(range(len(sizes))), slots, j, 12) == expected


check([11.6, 12.002, 11.6], False)
check([11.6, 11.995, 11.6], False)
check([11.6, 12.5, 11.6], True)
check([12, 12.002, 11.6], True)
check([11, 12.002, 12], True)
check([11, 12.002, 11], True, slots=(0, 2, 3))
check([11, 12.002, 11], True, slots=(0, 1, 3))
check([12, 11], True, j=0)
check([11, 12], True)
check([12], True, j=0)
check([13, 11.999, 13], False)
print("11 threshold checks passed")
