# Follow-up for the one run that was still near the triangle at tau = 1280 (beta = -2/3, n = 12, eps = 0.1).
# It uses the functions of the program without a change. Only the list of checkpoints is longer.
import importlib.util, sys
spec = importlib.util.spec_from_file_location("fce", sys.argv[1])
fce = importlib.util.module_from_spec(spec); spec.loader.exec_module(fce)
fce.LOCAL_TAU = fce.LOCAL_TAU + [2560.0, 5120.0, 10240.0]
n, eps, bname = 12, 0.1, "m23"
seed = fce.SEED + 7919 * n + int(round(1e6 * eps)) + 31 * list(fce.BETAS).index(bname)
for row in fce.local_run(fce.BETAS[bname], n, 1000, eps, 0.5, seed):
    print("tau %7.1f  remaining %4d  left %4d  of these synchronized %4d  at the triangle %d  median rho/eps %.3g  cos(3 phi) < 0 for %d" % row)
