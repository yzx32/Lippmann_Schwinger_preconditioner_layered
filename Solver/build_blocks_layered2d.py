import os
import numpy as np

from Solver.ScatteringIntegralGeneralVzLayered import TruncatedKernelGeneralVz2d


def load_or_compute_green(params):
    green_dir = params["green_func_dir"]
    os.makedirs(green_dir, exist_ok=True)
    green_file = os.path.join(green_dir, "green_func.npz")

    if os.path.exists(green_file):
        try:
            op = TruncatedKernelGeneralVz2d(
                n=params["n"],
                nz=params["nz"],
                a=params["a"],
                b=params["b"],
                k=params["omega"],
                vz=params["vz"],
                m=params["m"],
                sigma=params["sigma"],
                precision=params["precision"],
                green_func_dir=green_dir,
                num_threads=params["threads"],
                no_mpi=params["no_mpi"],
                verbose=params["verbose"],
                light_mode=True
            )
            op.set_parameters(
                n=params["n"],
                nz=params["nz"],
                a=params["a"],
                b=params["b"],
                k=params["omega"],
                vz=params["vz"],
                m=params["m"],
                sigma=params["sigma"],
                precision=params["precision"],
                green_func_dir=green_dir,
                num_threads=params["threads"],
                green_func_set=True,
                no_mpi=params["no_mpi"],
                verbose=params["verbose"]
            )
            G = op.greens_func
        except TypeError:
            op = TruncatedKernelGeneralVz2d(
                n=params["n"],
                nz=params["nz"],
                a=params["a"],
                b=params["b"],
                k=params["omega"],
                vz=params["vz"],
                m=params["m"],
                sigma=params["sigma"],
                precision=params["precision"],
                green_func_dir=green_dir,
                num_threads=params["threads"],
                no_mpi=params["no_mpi"],
                verbose=params["verbose"],
                light_mode=False
            )
            G = op.greens_func
    else:
        op = TruncatedKernelGeneralVz2d(
            n=params["n"],
            nz=params["nz"],
            a=params["a"],
            b=params["b"],
            k=params["omega"],
            vz=params["vz"],
            m=params["m"],
            sigma=params["sigma"],
            precision=params["precision"],
            green_func_dir=green_dir,
            num_threads=params["threads"],
            no_mpi=params["no_mpi"],
            verbose=params["verbose"],
            light_mode=False
        )
        G = op.greens_func

    dz = (params["b"] - params["a"]) / (params["nz"] - 1)
    mu_z = np.ones(shape=(params["nz"],), dtype=np.float32)
    mu_z[0] = 0.5
    mu_z[-1] = 0.5
    return G, dz, mu_z


def load_marmousi_vz(vz_path, nz, a, b):
    if not os.path.exists(vz_path):
        raise FileNotFoundError("Marmousi background file not found: {}".format(vz_path))

    with np.load(vz_path) as data:
        vz_raw = data["arr_0"]
    vz_1d = np.reshape(vz_raw, newshape=(-1,))
    return vz_1d.astype(np.float32).reshape(nz, 1)


def build_mu_points(z0, x0, mu_radius, nz, n):
    offsets = [
        (dz, dx)
        for dz in range(-mu_radius, mu_radius + 1)
        for dx in range(-mu_radius, mu_radius + 1)
    ]
    mu_points = []

    for dz, dx in offsets:
        z = z0 + dz
        x = x0 + dx
        mu_points.append((z, x))

    return mu_points


def build_c_points(mu_points, nz, n):
    mask = np.ones(shape=(nz, n), dtype=np.bool_)
    for z, x in set(mu_points):
        if 0 <= z < nz and 0 <= x < n:
            mask[z, x] = False
    c_points = list(zip(*np.where(mask)))
    return c_points, mask


def kernel_entry(G, dx, dz, mu_z, zt, xt, zs, xs, n, periodic_x=True):
    """
    Parameters (math meaning):
      G: Green table, G(zt, zs, dx), where dx = xt - xs
      dz: z-grid spacing for integration
      mu_z: trapezoidal z-weights (0.5 at ends, 1.0 in interior)
      zt, xt: target indices (z, x)
      zs, xs: source indices (z, x)
      n: number of x samples (odd, so center index is zero offset)
      periodic_x: if True use periodic wrap for dx, else zero outside range

    Returns:
      K(zt,xt;zs,xs) ≈ dx * dz * mu_z[zs] * G(zt, zs, dx)
    """
    nz = mu_z.shape[0]
    if zt < 0 or zt >= nz or zs < 0 or zs >= nz:
        return 0.0 + 0.0j
    if xt < 0 or xt >= n or xs < 0 or xs >= n:
        return 0.0 + 0.0j
    center = (n - 1) // 2
    if periodic_x:
        dx = (xt - xs) % n
        if dx > center:
            dx -= n
    else:
        dx = xt - xs
        if dx < -center or dx > center:
            return 0.0 + 0.0j
    dx_index = center + dx
    return dx * dz * mu_z[zs] * G[zt, zs, dx_index]


def build_Kmm(G, dx, dz, mu_z, mu_points, n, periodic_x=True):
    size = len(mu_points)
    Kmm = np.zeros(shape=(size, size), dtype=G.dtype)
    for i, (zt, xt) in enumerate(mu_points):
        for j, (zs, xs) in enumerate(mu_points):
            Kmm[i, j] = kernel_entry(G, dx, dz, mu_z, zt, xt, zs, xs, n, periodic_x=periodic_x)
    return Kmm


def build_Kmc(G, dx, dz, mu_z, mu_points, c_points, n, periodic_x=True, use_translation=True):
    num_mu = len(mu_points)
    num_c = len(c_points)
    Kmc = np.zeros(shape=(num_mu, num_c), dtype=G.dtype)

    if use_translation:
        center = (n - 1) // 2
        nz = mu_z.shape[0]
        for i, (zt, xt) in enumerate(mu_points):
            if zt < 0 or zt >= nz or xt < 0 or xt >= n:
                continue
            for j, (zs, xs) in enumerate(c_points):
                if zs < 0 or zs >= nz or xs < 0 or xs >= n:
                    continue
                if periodic_x:
                    dx = (xt - xs) % n
                    if dx > center:
                        dx -= n
                else:
                    dx = xt - xs
                    if dx < -center or dx > center:
                        continue
                dx_index = center + dx
                Kmc[i, j] = dx * dz * mu_z[zs] * G[zt, zs, dx_index]
    else:
        for i, (zt, xt) in enumerate(mu_points):
            for j, (zs, xs) in enumerate(c_points):
                Kmc[i, j] = kernel_entry(G, dx, dz, mu_z, zt, xt, zs, xs, n, periodic_x=periodic_x)

    return Kmc


def compute_alpha_beta(Kmm, Kmc):
    A = Kmc
    U, S, Vh = np.linalg.svd(A, full_matrices=False)
    alpha = U[:, -1]
    alpha = alpha / (np.linalg.norm(alpha) + 1e-30)
    residual_vec = alpha.conj().T @ A
    residual_l2 = np.linalg.norm(residual_vec)
    residual_rel = residual_l2 / (np.linalg.norm(A, ord="fro") + 1e-30)
    beta_conjT = alpha.conj().T @ Kmm
    return alpha, beta_conjT, S, residual_l2, residual_rel


def save_blocks(out_dir, Kmm, Kmc, meta_dict, mu_points, c_points, c_mask, extra_fields=None):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "Kmm_Kmc.npz")
    payload = dict(
        Kmm=Kmm,
        Kmc=Kmc,
        mu_points=np.array(mu_points, dtype=np.int32),
        c_points=np.array(c_points, dtype=np.int32),
        c_mask=c_mask.astype(np.uint8),
        meta=meta_dict
    )
    if extra_fields:
        payload.update(extra_fields)
    np.savez_compressed(
        out_path,
        **payload
    )
    np.savez_compressed(os.path.join(out_dir, "Kmm.npz"), Kmm=Kmm)
    np.savez_compressed(os.path.join(out_dir, "Kmc.npz"), Kmc=Kmc)
    return out_path


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    n = 101
    nz = 174
    a = 0.0
    b = a + (1.0 / (n - 1)) * (nz - 1)
    freq = 10.0
    omega = 2.0 * np.pi * freq
    m = 5
    sigma = 0.004
    precision = np.complex64
    green_dir = os.path.join(project_root, "Lippmann-Schwinger", "Test", "Data")
    out_dir = os.path.join(project_root, "output_blocks")
    threads = 4
    mu_radius = 1
    periodic_x = False
    mode = "load_if_exists"
    no_mpi = False
    verbose = False

    seed = 0
    c_subsample = None

    os.makedirs(out_dir, exist_ok=True)
    marmousi_vz_path = os.path.join(project_root, "Data", "marmousi-vp-vz.npz")
    vz = load_marmousi_vz(marmousi_vz_path, nz=nz, a=a, b=b)
    params = {
        "n": n,
        "nz": nz,
        "a": a,
        "b": b,
        "omega": omega,
        "vz": vz,
        "m": m,
        "sigma": sigma,
        "precision": precision,
        "green_func_dir": green_dir,
        "threads": threads,
        "mode": mode,
        "no_mpi": no_mpi,
        "verbose": verbose
    }

    G, dz, mu_z = load_or_compute_green(params)
    dx = 1.0 / (n - 1)

    rng = np.random.default_rng(seed)
    z_choices = np.arange(0, nz)
    center = (n - 1) // 2
    records = []
    last_mu_points_domain = None

    sample_idx = 0
    x0_t = center
    x0_centered = 0
    total_samples = int(z_choices.size)
    for z0_t in z_choices:
        mu_points = build_mu_points(
            z0=z0_t,
            x0=x0_t,
            mu_radius=mu_radius,
            nz=nz,
            n=n
        )

        c_points, c_mask = build_c_points(mu_points, nz, n)

        if c_subsample is not None and c_subsample < len(c_points):
            idx = rng.choice(len(c_points), size=int(c_subsample), replace=False)
            c_points = [c_points[ii] for ii in idx]
            c_mask = None

        Kmm = build_Kmm(G, dx, dz, mu_z, mu_points, n, periodic_x=periodic_x)
        Kmc = build_Kmc(
            G, dx, dz, mu_z, mu_points, c_points, n,
            periodic_x=periodic_x,
            use_translation=True
        )

        alpha, beta_star, S, residual_l2, residual_rel = compute_alpha_beta(Kmm, Kmc)

        records.append({
            "z0": int(z0_t),
            "x0": int(x0_t),
            "x0_centered": x0_centered,
            "mu_radius": mu_radius,
            "mu_points": np.array(mu_points, dtype=np.int32),
            "sigma_min": float(S[-1]),
            "residual_l2": float(residual_l2),
            "residual_rel": float(residual_rel),
            "alpha": alpha,
            "beta_star": beta_star,
            "singular_values": S
        })
        last_mu_points_domain = mu_points
        sample_idx += 1

        print(f"[{sample_idx:05d}/{total_samples:05d}] z0={int(z0_t):3d} sigma_min={S[-1]:.3e} rel={residual_rel:.3e}")

    # save
    out_path = os.path.join(out_dir, "alpha_random_samples.npz")
    meta = dict(
        n=n, nz=nz, a=a, b=b, freq=freq, omega=omega,
        m=m, sigma=sigma, precision=str(precision),
        green_dir=green_dir, threads=threads,
        mu_radius=mu_radius, periodic_x=periodic_x,
        mode=mode,
        num_samples=total_samples, seed=seed,
        c_subsample=c_subsample
    )
    np.savez_compressed(out_path, records=np.array(records, dtype=object), meta=meta)
    print("Saved random alpha samples to:", out_path)

if __name__ == "__main__":
    main()

