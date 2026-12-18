import json

for k in [0, 1]:
    a, b = [json.load(open(f"{mode}-{k}.json")) for mode in ["gpu", "ne"]]
    print(
        "common",
        k,
        [sum(len(f["plan"]) for f in x[:40]) for x in [a, b]],
        "identical",
        a == b,
    )
    for i, (x, y) in enumerate(zip(a, b)):
        if len(x["plan"]) != len(y["plan"]):
            print(360 + i, x["candidates"], y["candidates"])
