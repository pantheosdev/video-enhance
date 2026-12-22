import sys, collections, coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
from coremltools.models.compute_device import MLNeuralEngineComputeDevice, MLGPUComputeDevice, MLCPUComputeDevice
path, units = sys.argv[1], getattr(ct.ComputeUnit, sys.argv[2])
plan = MLComputePlan.load_from_path(path, compute_units=units)
prog = plan.model_structure.program
fn = prog.functions["main"]
count, cost = collections.Counter(), collections.Counter()
where = collections.defaultdict(collections.Counter)
def name(d):
    return "NE" if isinstance(d, MLNeuralEngineComputeDevice) else "GPU" if isinstance(d, MLGPUComputeDevice) else "CPU" if isinstance(d, MLCPUComputeDevice) else "-"
for op in fn.block.operations:
    u = plan.get_compute_device_usage_for_mlprogram_operation(op)
    c = plan.get_estimated_cost_for_mlprogram_operation(op)
    d = name(u.preferred_compute_device) if u else "-"
    count[d] += 1; cost[d] += c.weight if c else 0
    where[op.operator_name][d] += 1
print("ops by device:", dict(count)); print("estimated cost share:", {k: round(v, 3) for k, v in cost.items()})
for k, v in where.items():
    if v.get("CPU") or v.get("GPU"):
        print(f"  {k}: {dict(v)}")
