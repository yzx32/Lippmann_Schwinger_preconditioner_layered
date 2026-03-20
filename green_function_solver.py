import os
import time
import numpy as np
from scipy.sparse.linalg import splu

from Solver.HelmholtzOperators import create_helmholtz2d_matrix_even


"""
Compute G[zt, zs, dx] with shape (nz, nz, n), indexed as
G[target_z, source_z, x_offset].
"""

def _extend_vz_1d(vz_1d, pad_cells):
    nz_in, _ = vz_1d.shape
    nz_out = nz_in + 2 * pad_cells
    vz_out = np.zeros((nz_out, 1), dtype=vz_1d.dtype)
    vz_out[pad_cells:pad_cells + nz_in, 0] = vz_1d[:, 0]
    vz_out[0:pad_cells, 0] = vz_out[pad_cells, 0]
    vz_out[pad_cells + nz_in:nz_out, 0] = vz_out[pad_cells + nz_in - 1, 0]
    return vz_out


def _upsample_vz_1d(vz_1d, nz_out):
    nz_in = vz_1d.shape[0]
    if nz_in == nz_out:
        return vz_1d.reshape(nz_out, 1)
    z_in = np.linspace(0.0, 1.0, nz_in, endpoint=True)
    z_out = np.linspace(0.0, 1.0, nz_out, endpoint=True)
    vz_out = np.interp(z_out, z_in, vz_1d.reshape(-1))
    return vz_out.astype(vz_1d.dtype).reshape(nz_out, 1)


def _make_velocity_field(vz_1d, nz, nx):
    return np.tile(vz_1d.reshape(nz, 1), (1, nx))


def compute_green_function(
    n,
    nz,
    a,
    b,
    k,
    vz,
    m=5,
    sigma=0.004,
    precision=np.complex64,
    pml_damping=50.0,
    num_extra_cells_z=10,
    num_extra_cells_x=None,
    verbose=True,
    batch_solve=False,
    return_timing=False,
):
    """
    Compute the spatial Green's function for the 2D layered Helmholtz equation:
        (Δ + k^2 / v(z)^2) u = δ
    on z in [a,b] and x in [-0.5, 0.5].

    Returns:
        G with shape (nz, nz, n), indexed as G[target_z, source_z, x_offset].
    """
    if num_extra_cells_x is None:
        num_extra_cells_x = max(10, m)
    if vz.shape != (nz, 1):
        raise ValueError(f"vz must have shape {(nz, 1)}")

    # Step 1 — grid setup
    hx = 1.0 / (n - 1)
    hz = (b - a) / (nz - 1)
    # Step 2 — fine grid
    hx_fine = hx / m
    hz_fine = hz / m

    # Step 3 — extend domain with padding + PML
    vmax = float(np.max(vz))
    # Heuristic: if v is in m/s, convert to km/s for Helmholtz scaling.

    # error detection
    if vmax > 50.0:
        vmax = vmax / 1000.0
    pml_width = 2.0 * np.pi * vmax / k
    pml_cells_x = int(np.ceil(pml_width / hx_fine))
    pml_cells_z = int(np.ceil(pml_width / hz_fine))

    # Half-space x in [0, 0.5], then add extra cells and PML.
    x_half_extent = 1.2
    num_cells_x = int(np.ceil(x_half_extent / hx_fine)) + num_extra_cells_x + pml_cells_x
    num_cells_z = m * (nz - 1) + 2 * (num_extra_cells_z + pml_cells_z)

    extent_x = hx_fine * num_cells_x
    extent_z = hz_fine * num_cells_z

    # Step 4 — build velocity field v(z,x) from v(z)
    vz_fine_1d = _upsample_vz_1d(vz_1d=vz, nz_out=m * (nz - 1) + 1)
    vz_fine = _make_velocity_field(vz_1d=vz_fine_1d, nz=m * (nz - 1) + 1, nx=1)
    vz_fine = _extend_vz_1d(vz_fine, pad_cells=num_extra_cells_z + pml_cells_z)
    vel = _make_velocity_field(vz_1d=vz_fine, nz=num_cells_z + 1, nx=num_cells_x + 1)

    timing = {}
    t_total_start = time.perf_counter()

    if verbose:
        print("Building Helmholtz matrix...")
    # Step 5 — build Helmholtz matrix on half-space
    mat = create_helmholtz2d_matrix_even(
        a1=extent_z,
        a2=extent_x,
        pad1=pml_cells_z,
        pad2=pml_cells_x,
        omega=k,
        precision=precision,
        vel=vel,
        pml_damping=pml_damping,
        adj=False,
        warnings=True,
    )
    timing["build_matrix_s"] = time.perf_counter() - t_total_start

    if verbose:
        print("Factorizing Helmholtz matrix...")
    # Step 6 — factorization
    mat_lu = splu(mat)
    timing["factorize_s"] = time.perf_counter() - t_total_start - timing["build_matrix_s"]

    # Step 7 — build sources (Gaussian delta) and solve
    grid_z = np.linspace(0.0, extent_z, num_cells_z + 1)
    grid_x = np.linspace(0.0, extent_x, num_cells_x + 1)
    z1, x1 = np.meshgrid(grid_z, grid_x, indexing="ij")
    sources = np.zeros((nz, num_cells_z + 1, num_cells_x + 1), dtype=np.float32)
    start_index_z = num_extra_cells_z + pml_cells_z
    for num_slice in range(nz):
        center_z = (start_index_z + num_slice * m) * hz_fine
        sources[num_slice] = np.exp(
            -0.5 * ((z1 - center_z) ** 2 + x1 ** 2) / (sigma ** 2)
        )
    sources = sources / (2 * np.pi * sigma * sigma)
    sources = sources.astype(precision)
    timing["build_sources_s"] = (
        time.perf_counter()
        - t_total_start
        - timing["build_matrix_s"]
        - timing["factorize_s"]
    )

    # Step 8/9 — crop to physical grid and mirror to full x
    G = np.zeros((nz, nz, n), dtype=precision)
    center_index = (n - 1) // 2
    # G(zt, zs, dx) = G(zt, zs, |dx|)
    # n=101, center_index=50, x_index_map=[50,49,48,...,0,1,2,...,49,50]
    x_index_map = np.abs(np.arange(n) - center_index)

    if verbose:
        print("Solving for Green's function...")
    t_solve_start = time.perf_counter()
    end_index_z = m * (nz - 1) + start_index_z

    if batch_solve:
        rhs_stack = sources.reshape(nz, -1).T
        sol_stack = mat_lu.solve(rhs_stack)
        sol_stack = sol_stack.reshape(num_cells_z + 1, num_cells_x + 1, nz)

        for ii in range(nz):
            if verbose:
                print(f"  slice {ii + 1}/{nz}")
            sol = sol_stack[:, :, ii]
            sol_slice = sol[start_index_z:end_index_z + 1:m, ::m]

            max_x = sol_slice.shape[1]
            if not np.all(x_index_map < max_x):
                raise ValueError(
                    "cutoff too small: sol_slice does not cover required dx range"
                )
            G[:, ii, :] = sol_slice[:, x_index_map]
    else:
        for ii in range(nz):
            if verbose:
                print(f"  slice {ii + 1}/{nz}")
            rhs = sources[ii].reshape((num_cells_z + 1) * (num_cells_x + 1), 1)
            sol = mat_lu.solve(rhs).reshape(num_cells_z + 1, num_cells_x + 1)

            sol_slice = sol[start_index_z:end_index_z + 1:m, ::m]
            max_x = sol_slice.shape[1]
            if not np.all(x_index_map < max_x):
                raise ValueError(
                    "cutoff too small: sol_slice does not cover required dx range"
                )
            G[:, ii, :] = sol_slice[:, x_index_map]

    timing["solve_and_map_s"] = time.perf_counter() - t_solve_start
    timing["total_s"] = time.perf_counter() - t_total_start

    if verbose:
        print(
            "Timing (s): build_matrix={:.3f}, factorize={:.3f}, "
            "build_sources={:.3f}, solve_map={:.3f}, total={:.3f}".format(
                timing["build_matrix_s"],
                timing["factorize_s"],
                timing["build_sources_s"],
                timing["solve_and_map_s"],
                timing["total_s"],
            )
        )

    if return_timing:
        return G, timing
    return G


def load_vz_1d(vz_path, nz):
    if not os.path.exists(vz_path):
        raise FileNotFoundError(f"Missing velocity file: {vz_path}")
    with np.load(vz_path) as data:
        vz_raw = data["arr_0"]
    vz_1d = np.reshape(vz_raw, newshape=(-1,))
    if vz_1d.shape[0] != nz:
        z_in = np.linspace(0.0, 1.0, vz_1d.shape[0], endpoint=True)
        z_out = np.linspace(0.0, 1.0, nz, endpoint=True)
        vz_1d = np.interp(z_out, z_in, vz_1d)
    return vz_1d.astype(np.float32).reshape(nz, 1)


if __name__ == "__main__":
    n = 51
    nz = 51
    a = 0.0
    b = a + (1.0 / (n - 1)) * (nz - 1)
    freq = 10.0
    k = 2.0 * np.pi * freq
    m = 2
    sigma = 0.004
    precision = np.complex64

    project_root = os.path.dirname(os.path.abspath(__file__))
    vz_path = os.path.join(project_root, "Data", "marmousi-vp-vz.npz")
    vz = load_vz_1d(vz_path, nz=nz)

    G = compute_green_function(
        n=n,
        nz=nz,
        a=a,
        b=b,
        k=k,
        vz=vz,
        m=m,
        sigma=sigma,
        precision=precision,
        verbose=True,
    )
    print("G.shape =", G.shape)
