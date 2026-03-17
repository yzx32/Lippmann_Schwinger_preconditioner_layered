import numpy as np


class SimpleOp:
    def __init__(self, nz, n):
        self.nz = nz
        self.n = n
        # Global, periodic convolution kernel (toy model).
        # This makes far-field sources influence the patch.
        z = np.arange(nz)
        x = np.arange(n)
        z0 = nz // 2
        x0 = n // 2
        sigma_z = max(2, nz // 10)
        sigma_x = max(2, n // 10)
        kz = np.exp(-((z - z0) ** 2) / (2 * sigma_z**2))
        kx = np.exp(-((x - x0) ** 2) / (2 * sigma_x**2))
        kernel = np.outer(kz, kx).astype(np.complex128)
        kernel /= np.linalg.norm(kernel)
        self.kernel_hat = np.fft.fft2(kernel)

    def apply_kernel(self, u, output, adj=False, add=False):
        if not add:
            output[:] = 0
        kernel_hat = np.conj(self.kernel_hat) if adj else self.kernel_hat
        out = np.fft.ifft2(np.fft.fft2(u) * kernel_hat)
        output[:] += out

op = SimpleOp(nz=64, n=65)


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


def compute_Kmumu(op, z0, x0, offsets, verbose=False):
    # Build K_{mu,mu}: apply K to each patch basis e_j and extract
    nz, n = op.nz, op.n
    dtype = np.complex128
    Kmumu = np.zeros((len(offsets), len(offsets)), dtype=dtype)
    if verbose:
        print(f"[Kmu,mu] Building local submatrix, shape {Kmumu.shape}")
    for j, (dz, dx) in enumerate(offsets):
        q = np.zeros((nz, n), dtype=dtype)
        zz = z0 + dz
        if 0 <= zz < nz:
            xx = (x0 + dx) % n
            q[zz, xx] = 1.0
        u = q * 0
        op.apply_kernel(u=q, output=u, adj=False, add=False)
        Kmumu[:, j] = extract_patch(u, z0, x0, offsets)
        if verbose and (j == 0 or (j + 1) % max(1, len(offsets) // 3) == 0):
            print(f"[Kmu,mu] Completed {j + 1}/{len(offsets)}")
    return Kmumu


def compute_beta(Kmumu, alpha):
    # (12) beta = K_{mu,mu}^* alpha
    return Kmumu.conj().T @ alpha


def main():
    global op
    if op is None:
        raise RuntimeError("Please initialize op at the top of this file.")

    nz, n = op.nz, op.n
    rz, rx = 1, 1
    x0 = n // 2
    offsets = make_patch_offsets(rz, rx)

    print("=== Minimal multi-layer alpha training ===")
    print(f"Grid size: nz={nz}, n={n}")
    print("Layers: all z")
    print(f"Patch radius: rz={rz}, rx={rx} -> size={len(offsets)}")

    M = 60
    mask_params = dict(rz=rz, rx=rx, buffer_z=2, buffer_x=4)
    source_params = dict(shape=(nz, n), num_points=32, seed=0, dtype=np.complex128)

    alphas = []
    betas = []
    for z0 in range(nz):
        print(f"\n--- Processing layer z0={z0} ---")
        P = compute_P_for_layer(op, z0, x0, offsets, M, mask_params, source_params, verbose=True)
        alpha = solve_alpha_from_P(P)
        print("[alpha] SVD gives smallest left singular vector (Eq. 11)")

        Kmumu = compute_Kmumu(op, z0, x0, offsets, verbose=True)
        beta = compute_beta(Kmumu, alpha)
        print("[beta] Computed via K_{mu,mu}^* alpha (Eq. 12)")

        center_idx = offsets.index((0, 0))
        resid = np.linalg.norm(alpha.conj().T @ P) / (np.linalg.norm(P) * np.linalg.norm(alpha))
        print("train residual ||a^*P||/(||P|| ||a||):", resid)
        print("alpha center:", alpha[center_idx])

        source_params["seed"] = 123
        P_test = compute_P_for_layer(op, z0, x0, offsets, M, mask_params, source_params, verbose=True)
        resid_test = np.linalg.norm(alpha.conj().T @ P_test) / (
            np.linalg.norm(P_test) * np.linalg.norm(alpha)
        )
        print("test residual ||a^*P||/(||P|| ||a||):", resid_test)

        alphas.append(alpha)
        betas.append(beta)

    _ = (alphas, betas)  # avoid unused


if __name__ == "__main__":
    main()

