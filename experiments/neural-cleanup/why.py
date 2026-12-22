import sys, collections, coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
plan = MLComputePlan.load_from_path(sys.argv[1], compute_units=ct.ComputeUnit.CPU_AND_NE)
ops = plan.model_structure.program.functions["main"].block.operations
seen = collections.Counter()
for op in ops:
    u = plan.get_compute_device_usage_for_mlprogram_operation(op)
    if not u: continue
    sup = [type(d).__name__ for d in u.supported_compute_devices]
    key = (op.operator_name, tuple(sorted(sup)))
    seen[key] += 1
for k, v in seen.most_common(): print(v, k)
