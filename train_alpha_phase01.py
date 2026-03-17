import time
import numpy as np


class SimpleOp:
    def __init__(self, nz, n, precision=np.complex128):
        self.nz = nz
        self.n = n
        self.precision = precision
        # Global periodic kernel (toy), so far-field influences patch.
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
    # Offsets inside the patch: dz outer loop, dx inner loop
    return [(dz, dx) for dz in range(-rz, rz + 1) for dx in range(-rx, rx + 1)]


def extract_patch(u, z0, x0, offsets):
    # Extract patch centered at (z0, x0): u|_mu
    nz, n = u.shape
    out = np.zeros(len(offsets), dtype=u.dtype)
    for k, (dz, dx) in enumerate(offsets):
        zz = z0 + dz
        if 0 <= zz < nz:
            xx = (x0 + dx) % n
            out[k] = u[zz, xx]
    return out


def build_far_mask(nz, n, z0, x0, rz, rx, buffer_z, buffer_x):
    # Far-field mask: patch + buffer are False, others True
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
    # Random sparse far-field sources q_m (complex Gaussian), normalized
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
    # Build P = [p_1,...,p_M], p_m = (K q_m)|_mu
    nz, n = source_params["shape"]
    mask = build_far_mask(nz, n, z0, x0, **mask_params)
    rng = np.random.default_rng(source_params.get("seed", 0))
    num_points = source_params.get("num_points", 32)
    dtype = source_params.get("dtype", np.complex128)
    P = np.zeros((len(offsets), M), dtype=dtype)
    if verbose:
        print(f"[P] Building training matrix: M={M}, far-field points={num_points}")
    for m in range(M):
        q = sample_far_source(mask, num_points, rng, dtype=dtype)
        u = q * 0
        op.apply_kernel(u=q, output=u, adj=False, add=False)
        P[:, m] = extract_patch(u, z0, x0, offsets)
        if verbose and (m == 0 or (m + 1) % max(1, M // 5) == 0):
            print(f"[P] Completed {m + 1}/{M}")
    return P


def solve_alpha_from_P(P):
    # (11) alpha = argmin ||alpha^* P||, ||alpha||=1
    U, S, Vh = np.linalg.svd(P, full_matrices=False)
    alpha = U[:, -1]
    return alpha


def compute_Kmumu(op, z0, x0, offsets, dtype):
    # Build K_{mu,mu}: apply K to each patch basis e_j and extract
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
    # (12) beta = K_{mu,mu}^* alpha
    return Kmumu.conj().T @ alpha


def train_alpha_single_layer(
    op,
    z0,
    x0,
    rz,
    rx,
    M,
    num_points,
    buffer_z,
    buffer_x,
    seed_train,
    seed_test,
    compute_beta=False,
    verbose=False,
):
    dtype = getattr(op, "precision", np.complex128)
    offsets = make_patch_offsets(rz, rx)
    mask_params = dict(rz=rz, rx=rx, buffer_z=buffer_z, buffer_x=buffer_x)

    if seed_train == seed_test:
        raise ValueError("seed_train and seed_test must be different")

    stats = {}
    t0 = time.perf_counter()
    P_train = compute_P_for_layer(
        op,
        z0,
        x0,
        offsets,
        M,
        mask_params,
        dict(shape=(op.nz, op.n), num_points=num_points, seed=seed_train, dtype=dtype),
        verbose=verbose,
    )
    stats["tP_train"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    alpha = solve_alpha_from_P(P_train)
    stats["tSVD"] = time.perf_counter() - t1

    center_idx = offsets.index((0, 0))
    a0 = alpha[center_idx]
    stats["a0"] = a0
    if abs(a0) > 1e-12:
        alpha = alpha / a0
    else:
        stats["bad_layer"] = True
        stats["alpha_center_before_norm"] = a0
        stats["alpha_center_after_norm"] = a0
        stats["resid_train"] = np.nan
        stats["resid_test"] = np.nan
        stats["tP_test"] = 0.0
        stats["tKmumu"] = 0.0
        stats["num_apply_kernel_calls_train"] = M
        stats["num_apply_kernel_calls_test"] = M
        stats["num_apply_kernel_calls_kmumu"] = 0
        stats["t_total"] = time.perf_counter() - t0
        return None, None, stats
    stats["alpha_center_before_norm"] = a0
    stats["alpha_center_after_norm"] = alpha[center_idx]

    vals = alpha.conj().T @ P_train
    print("[vals] first 10 entries of alpha^* P_train:", vals[:10])

    stats["resid_train"] = np.linalg.norm(vals) / (
        np.linalg.norm(P_train) * np.linalg.norm(alpha)
    )

    beta = None
    if compute_beta:
        t2 = time.perf_counter()
        Kmumu = compute_Kmumu(op, z0, x0, offsets, dtype)
        beta = compute_beta(Kmumu, alpha)
        stats["tKmumu"] = time.perf_counter() - t2
    else:
        stats["tKmumu"] = 0.0

    t3 = time.perf_counter()
    P_test = compute_P_for_layer(
        op,
        z0,
        x0,
        offsets,
        M,
        mask_params,
        dict(shape=(op.nz, op.n), num_points=num_points, seed=seed_test, dtype=dtype),
        verbose=verbose,
    )
    stats["tP_test"] = time.perf_counter() - t3

    stats["resid_test"] = np.linalg.norm(alpha.conj().T @ P_test) / (
        np.linalg.norm(P_test) * np.linalg.norm(alpha)
    )
    stats["num_apply_kernel_calls_train"] = M
    stats["num_apply_kernel_calls_test"] = M
    stats["num_apply_kernel_calls_kmumu"] = len(offsets) if compute_beta else 0
    stats["t_total"] = time.perf_counter() - t0

    return alpha, beta, stats


def alpha_similarity(a, b):
    return abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


def interpolate_alpha(z, zL, zR, alphaL, alphaR):
    if zL == zR:
        return alphaL
    wL = (zR - z) / (zR - zL)
    wR = (z - zL) / (zR - zL)
    return wL * alphaL + wR * alphaR


def main():
    mode = "toy"
    rz = 1
    rx = 1
    M = 60
    num_points = 32
    buffer_z = 2
    buffer_x = 4
    layer_stride = 8
    K_test_layers = 5
    compute_beta = False
    base_seed = 2026

    op = init_op(mode=mode)
    dtype = getattr(op, "precision", np.complex128)
    nz, n = op.nz, op.n
    x0 = n // 2

    print("=== Phase0: single-layer pipeline & timing ===")
    z0 = nz // 2
    alpha, beta, stats = train_alpha_single_layer(
        op,
        z0,
        x0,
        rz,
        rx,
        M,
        num_points,
        buffer_z,
        buffer_x,
        seed_train=base_seed,
        seed_test=base_seed + 100000,
        compute_beta=compute_beta,
        verbose=True,
    )
    patch_size = (2 * rz + 1) * (2 * rx + 1)
    n_apply_train = M
    n_apply_test = M
    n_apply_kmumu = patch_size if compute_beta else 0
    print("\n[Phase0 Summary]")
    print(f"z0={z0}, patch_size={patch_size}, dtype={dtype}")
    print(f"tP_train={stats['tP_train']:.3f}s")
    print(f"tSVD={stats['tSVD']:.3f}s")
    print(f"tKmumu={stats['tKmumu']:.3f}s")
    print(f"tP_test={stats['tP_test']:.3f}s")
    print(f"t_total={stats['t_total']:.3f}s")
    print(f"apply_kernel calls: P_train={n_apply_train}, P_test={n_apply_test}, Kmumu={n_apply_kmumu}")
    print(f"resid_train={stats['resid_train']:.3e}, resid_test={stats['resid_test']:.3e}")
    print(
        f"alpha_center_before={stats['alpha_center_before_norm']}, "
        f"alpha_center_after={stats['alpha_center_after_norm']}"
    )

    print("\n=== Phase1: sparse-layer training + interpolation ===")
    z_min = rz + buffer_z
    z_max = (nz - 1) - (rz + buffer_z)
    Z_train = list(range(z_min, z_max + 1, layer_stride))
    alphas_train = {}
    for z in Z_train:
        print(f"\n[Train] z={z}")
        alpha_z, _, stats_z = train_alpha_single_layer(
            op,
            z,
            x0,
            rz,
            rx,
            M,
            num_points,
            buffer_z,
            buffer_x,
            seed_train=base_seed + z,
            seed_test=base_seed + 100000 + z,
            compute_beta=False,
            verbose=False,
        )
        if stats_z.get("bad_layer"):
            print(f"[warn] degenerate layer z={z}, skip")
            continue
        alphas_train[z] = alpha_z

    rho_list = []
    for i in range(len(Z_train) - 1):
        zA, zB = Z_train[i], Z_train[i + 1]
        rho = alpha_similarity(alphas_train[zA], alphas_train[zB])
        rho_list.append(rho)
    if rho_list:
        print("\n[rho] adjacent trained-layer similarity:", rho_list)
        print(f"[rho] min={min(rho_list):.4f}, mean={np.mean(rho_list):.4f}")
    else:
        print("[rho] not enough trained layers, skip similarity")

    alphas_interp = {}
    offsets = make_patch_offsets(rz, rx)
    center_idx = offsets.index((0, 0))
    for z in range(z_min, z_max + 1):
        if z in alphas_train:
            alphas_interp[z] = alphas_train[z]
            continue
        zL = max([zz for zz in Z_train if zz < z], default=Z_train[0])
        zR = min([zz for zz in Z_train if zz > z], default=Z_train[-1])
        alpha_z = interpolate_alpha(z, zL, zR, alphas_train[zL], alphas_train[zR])
        if abs(alpha_z[center_idx]) > 1e-12:
            alpha_z = alpha_z / alpha_z[center_idx]
        alphas_interp[z] = alpha_z

    rng = np.random.default_rng(base_seed)
    Z_candidates = [z for z in range(z_min, z_max + 1) if z not in Z_train]
    Z_test = list(rng.choice(Z_candidates, size=min(K_test_layers, len(Z_candidates)), replace=False))
    print("\n[Interp Test] random test layers:", Z_test)

    resid_interp = {}
    for z in Z_test:
        mask_params = dict(rz=rz, rx=rx, buffer_z=buffer_z, buffer_x=buffer_x)
        P = compute_P_for_layer(
            op,
            z,
            x0,
            offsets,
            M,
            mask_params,
            dict(shape=(op.nz, op.n), num_points=num_points, seed=base_seed + 200000 + z, dtype=dtype),
            verbose=False,
        )
        alpha_z = alphas_interp[z]
        resid = np.linalg.norm(alpha_z.conj().T @ P) / (np.linalg.norm(P) * np.linalg.norm(alpha_z))
        resid_interp[z] = resid
        print(f"[Interp Test] z={z}, resid_interp={resid:.3e}")

    print("\n[Compare] interpolation vs true training (1-2 layers)")
    for z in Z_test[:2]:
        alpha_true, _, stats_true = train_alpha_single_layer(
            op,
            z,
            x0,
            rz,
            rx,
            M,
            num_points,
            buffer_z,
            buffer_x,
            seed_train=base_seed + z,
            seed_test=base_seed + 100000 + z,
            compute_beta=False,
            verbose=False,
        )
        alpha_interp = alphas_interp[z]
        angle = alpha_similarity(alpha_true, alpha_interp)
        print(
            f"z={z}: angle={angle:.4f}, resid_true={stats_true['resid_test']:.3e}, "
            f"resid_interp={resid_interp[z]:.3e}"
        )

    try:
        import matplotlib.pyplot as plt

        if rho_list:
            plt.figure()
            plt.plot(list(range(len(rho_list))), rho_list, marker="o")
            plt.title("rho vs adjacent trained layers")
            plt.xlabel("k")
            plt.ylabel("rho")

        if resid_interp:
            plt.figure()
            zs = sorted(resid_interp.keys())
            rs = [resid_interp[z] for z in zs]
            plt.plot(zs, rs, marker="o")
            plt.title("resid_interp vs z_test")
            plt.xlabel("z")
            plt.ylabel("resid_interp")

        plt.show()
    except Exception:
        print("[plot] matplotlib not available, skip plots")


if __name__ == "__main__":
    main()

