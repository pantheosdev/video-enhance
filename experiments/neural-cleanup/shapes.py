import sys, re, coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
from coremltools.models.compute_device import MLNeuralEngineComputeDevice as NE
path = sys.argv[1]
plan = MLComputePlan.load_from_path(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
mil = open(path + "/model.mil").read().split("\n")
bad = []
for op in plan.model_structure.program.functions["main"].block.operations:
    u = plan.get_compute_device_usage_for_mlprogram_operation(op)
    if u and not any(isinstance(d, NE) for d in u.supported_compute_devices):
        bad.append(op.outputs[0].name)
print(len(bad), "rejected")
shown = set()
for name in bad[:60]:
    for line in mil:
        if re.search(r"\b%s = " % re.escape(name), line):
            s = re.sub(r"\s+", " ", line.strip())
            k = re.sub(r"\d+", "#", s)[:90]
            if k not in shown:
                shown.add(k); print(s[:260])
            break
