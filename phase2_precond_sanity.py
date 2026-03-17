import time
import numpy as np


class SimpleOp:
    def __init__(self, nz, n, precision=np.complex128):
        self.nz = nz
        self.n = n
        self.precision = precision
        z = np.arange(nz)
        x = np.arange(n)
        z0 = nz // 2
        x0 = n // 2
        sigma_z = max(2, nz // 10)
        sigma_x = max(2, n // 10)
        kz = np.exp(-((z - z0) ** 2) / (2 * sigma_z**2))
        kx = np.exp(-((x - x0) ** 2) / (2 * sigma_x**2))
        kernel = np.outer(kz, kx).astype(self.precision)
        kernel /= np.linalg.norm(kernel)
        self.kernel_hat = np.fft.fft2(kernel)

    def apply_kernel(self, u, output, adj=False, add=False):
        if not add:
            output[:] = 0
        kernel_hat = np.conj(self.kernel_hat) if adj else self.kernel_hat
        out = np.fft.ifft2(np.fft.fft2(u) * kernel_hat)
        output[:] += out


def init_real_op():
    # TODO: create TruncatedKernelGeneralVz2d op here.
    # Example (fill in your real parameters):
    # from Solver.TruncatedKernelGeneralVz2d import TruncatedKernelGeneralVz2d
    # op = TruncatedKernelGeneralVz2d(
    #     nz=..., n=..., omega=..., vel=..., green=..., pml=..., precision=...
    # )
    # return op
    raise NotImplementedError("init_real_op() is a placeholder. Fill in real op params.")


def init_op(mode="toy"):
    if mode == "toy":
        return SimpleOp(nz=64, n=65)
    if mode == "real":
        return init_real_op()
    raise ValueError(f"Unknown mode: {mode}")


def make_patch_offsets(rz, rx):
    return [(dz, dx) for dz in range(-rz, rz + 1) for dx in range(-rx, rx + 1)]


def extract_patch(u, z0, x0, offsets):
    nz, n = u.shape
    out = np.zeros(len(offsets), dtype=u.dtype)
    for k, (dz, dx) in enumerate(offsets):
        zz = z0 + dz
        if 0 <= zz < nz:
            xx = (x0 + dx) % n
            out[k] = u[zz, xx]
    return out


def build_far_mask(nz, n, z0, x0, rz, rx, buffer_z, buffer_x):
    mask = np.ones((nz, n), dtype=bool)
    for z in range(nz):
        dz = abs(z - z0)
        if dz <= rz + buffer_z:
            for x in range(n):
                dx = abs(x - x0)
                dx = min(dx, n - dx)
                if dx <= rx + buffer_x:
                    mask[z, x] = False
    return mask


def sample_far_source(mask, num_points, rng, dtype=np.complex128):
    nz, n = mask.shape
    idx = np.flatnonzero(mask.ravel())
    if idx.size == 0:
        raise ValueError("No valid far-field points to sample.")
    num_points = min(num_points, idx.size)
    pick = rng.choice(idx, size=num_points, replace=False)
    q = np.zeros((nz, n), dtype=dtype)
    amps = (rng.standard_normal(num_points) + 1j * rng.standard_normal(num_points)).astype(dtype)
    amps /= np.linalg.norm(amps)
    q.flat[pick] = amps
    return q


def compute_P_for_layer(op, z0, x0, offsets, M, mask_params, source_params, verbose=False):
    nz, n = source_params["shape"]
    mask = build_far_mask(nz, n, z0, x0, **mask_params)
    rng = np.random.default_rng(source_params.get("seed", 0))
    num_points = source_params.get("num_points", 32)
    dtype = source_params.get("dtype", np.complex128)
    P = np.zeros((len(offsets), M), dtype=dtype)
    for m in range(M):
        q = sample_far_source(mask, num_points, rng, dtype=dtype)
        u = q * 0
        op.apply_kernel(u=q, output=u, adj=False, add=False)
        P[:, m] = extract_patch(u, z0, x0, offsets)
        if verbose and (m == 0 or (m + 1) % max(1, M // 5) == 0):
            print(f"[P] Completed {m + 1}/{M}")
    return P


def solve_alpha_from_P(P):
    U, S, Vh = np.linalg.svd(P, full_matrices=False)
    return U[:, -1]


def compute_Kmumu(op, z0, x0, offsets, dtype):
    nz, n = op.nz, op.n
    Kmumu = np.zeros((len(offsets), len(offsets)), dtype=dtype)
    for j, (dz, dx) in enumerate(offsets):
        q = np.zeros((nz, n), dtype=dtype)
        zz = z0 + dz
        if 0 <= zz < nz:
            xx = (x0 + dx) % n
            q[zz, xx] = 1.0
        u = q * 0
        op.apply_kernel(u=q, output=u, adj=False, add=False)
        Kmumu[:, j] = extract_patch(u, z0, x0, offsets)
    return Kmumu


def compute_beta(Kmumu, alpha):
    return Kmumu.conj().T @ alpha


def embed_patch(vec, z0, x0, offsets, shape, dtype):
    nz, n = shape
    w = np.zeros((nz, n), dtype=dtype)
    for k, (dz, dx) in enumerate(offsets):
        zz = z0 + dz
        if 0 <= zz < nz:
            xx = (x0 + dx) % n
            w[zz, xx] += vec[k]
    return w


def phase2_closed_loop_sanity(
    op,
    z0,
    x0,
    rz,
    rx,
    M_train,
    num_points,
    buffer_z,
    buffer_x,
    seed_train,
    seed_test_base,
    num_tests,
):
    dtype = getattr(op, "precision", np.complex128)
    offsets = make_patch_offsets(rz, rx)
    center_idx = offsets.index((0, 0))
    mask_params = dict(rz=rz, rx=rx, buffer_z=buffer_z, buffer_x=buffer_x)

    t0 = time.perf_counter()
    P_train = compute_P_for_layer(
        op,
        z0,
        x0,
        offsets,
        M_train,
        mask_params,
        dict(shape=(op.nz, op.n), num_points=num_points, seed=seed_train, dtype=dtype),
        verbose=False,
    )
    tP_train = time.perf_counter() - t0

    if np.linalg.norm(P_train) < 1e-12:
        raise RuntimeError(
            "P_train is degenerate: ||P_train|| too small. Increase kernel sigma or num_points."
        )

    t1 = time.perf_counter()
    alpha = solve_alpha_from_P(P_train)
    tSVD = time.perf_counter() - t1

    a0 = alpha[center_idx]
    if abs(a0) < 1e-12:
        raise RuntimeError("alpha center is too small. Adjust parameters.")
    alpha = alpha / a0

    t2 = time.perf_counter()
    Kmumu = compute_Kmumu(op, z0, x0, offsets, dtype)
    beta = compute_beta(Kmumu, alpha)
    tKmumu = time.perf_counter() - t2

    print("=== Phase2 Sanity: training stage ===")
    print(f"tP_train={tP_train:.3f}s, tSVD={tSVD:.3f}s, tKmumu={tKmumu:.3f}s")
    print(f"alpha_center={alpha[center_idx]}")

    ratios = []
    energy_ratios = []
    for i in range(num_tests):
        rng = np.random.default_rng(seed_test_base + i)
        mask = build_far_mask(op.nz, op.n, z0, x0, rz, rx, buffer_z, buffer_x)
        q_test = sample_far_source(mask, num_points, rng, dtype=dtype)
        u = q_test * 0
        op.apply_kernel(u=q_test, output=u, adj=False, add=False)
        u_mu = extract_patch(u, z0, x0, offsets)
        s = np.vdot(alpha, u_mu)
        w_mu = beta * s
        w = embed_patch(w_mu, z0, x0, offsets, (op.nz, op.n), dtype)
        u2 = w * 0
        op.apply_kernel(u=w, output=u2, adj=False, add=False)
        u2_mu = extract_patch(u2, z0, x0, offsets)
        u_mu_new = u_mu - u2_mu

        before = abs(np.vdot(alpha, u_mu))
        after = abs(np.vdot(alpha, u_mu_new))
        ratio = after / before if before > 0 else np.nan
        ratios.append(ratio)
        energy_ratios.append(np.linalg.norm(u_mu_new) / np.linalg.norm(u_mu))

        if i == 0:
            print("=== Phase2 Sanity: single closed-loop ===")
            print(f"before |alpha^H u_mu| = {before:.3e}")
            print(f"after  |alpha^H u_mu_new| = {after:.3e}")
            print(f"reduction ratio = {ratio:.3e}")
            print(f"||u_mu_new||/||u_mu|| = {energy_ratios[-1]:.3e}")

    ratios = np.array(ratios)
    print("=== Phase2 Sanity: statistics ===")
    print(f"ratio mean={np.nanmean(ratios):.3e}, median={np.nanmedian(ratios):.3e}")
    print(f"ratio min={np.nanmin(ratios):.3e}, max={np.nanmax(ratios):.3e}")

    return {
        "tP_train": tP_train,
        "tSVD": tSVD,
        "tKmumu": tKmumu,
        "ratios": ratios,
        "energy_ratios": np.array(energy_ratios),
        "alpha": alpha,
        "beta": beta,
    }


def main():
    mode = "toy"
    rz = 1
    rx = 1
    M_train = 60
    num_points = 32
    buffer_z = 2
    buffer_x = 4
    num_tests = 20
    seed_train = 0
    seed_test_base = 10000

    op = init_op(mode=mode)
    dtype = getattr(op, "precision", np.complex128)
    nz, n = op.nz, op.n
    z0 = nz // 2
    x0 = n // 2

    print("=== Phase2 Preconditioner Sanity Test ===")
    print(f"mode={mode}, dtype={dtype}")
    print(f"z0={z0}, x0={x0}, patch_size={(2 * rz + 1) * (2 * rx + 1)}")

    # Single apply_kernel timing
    rng = np.random.default_rng(123)
    q = np.zeros((op.nz, op.n), dtype=dtype)
    q.flat[rng.integers(0, q.size)] = 1.0
    u = q * 0
    t0 = time.perf_counter()
    op.apply_kernel(u=q, output=u, adj=False, add=False)
    t_apply = time.perf_counter() - t0
    print(f"single apply_kernel time = {t_apply:.6f}s")

    print("apply_kernel calls: train=M, Kmumu=9, test(each)=2")
    results = phase2_closed_loop_sanity(
        op,
        z0,
        x0,
        rz,
        rx,
        M_train,
        num_points,
        buffer_z,
        buffer_x,
        seed_train,
        seed_test_base,
        num_tests,
    )

    try:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.hist(results["ratios"], bins=10)
        plt.title("reduction ratio histogram")
        plt.xlabel("after/before")
        plt.ylabel("count")
        plt.show()
    except Exception:
        print("[plot] matplotlib not available, skip plot")


if __name__ == "__main__":
    main()

