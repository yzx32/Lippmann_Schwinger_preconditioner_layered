import numpy as np
from scipy import interpolate
from scipy.sparse.linalg import splu

from Solver.HelmholtzOperators import create_helmholtz2d_matrix_even


def extend_vel_trace_1d(vz, pad_cells):
    nz_in, _ = vz.shape
    nz_out = nz_in + 2 * pad_cells
    vz_out = np.zeros(shape=(nz_out, 1), dtype=np.float32)
    vz_out[pad_cells: pad_cells + nz_in, 0] = vz.flatten()
    vz_out[0: pad_cells, 0] = vz_out[pad_cells, 0]
    vz_out[pad_cells + nz_in: nz_out, 0] = vz_out[pad_cells + nz_in - 1, 0]
    return vz_out


def make_velocity_from_trace(vz, nz, nx):
    nz_in, _ = vz.shape
    coord_in = np.linspace(start=0.0, stop=nz_in, num=nz_in, endpoint=True)
    val_in = np.reshape(vz, newshape=(nz_in,))
    f = interpolate.interp1d(coord_in, val_in, kind="linear")
    coord_out = np.linspace(start=0.0, stop=nz_in, num=nz, endpoint=True)
    val_out = np.reshape(f(coord_out), newshape=(nz, 1))
    vel = np.zeros(shape=(nz, nx), dtype=np.float32)
    for ii in range(nz):
        vel[ii, :] = val_out[ii, 0]
    return vel


def create_sources_for_helmholtz(z1, x1, num_slices, start_index_z, dz, m, sigma, precision):
    sources = np.zeros(shape=(num_slices, z1.shape[0], z1.shape[1]), dtype=precision)
    for num_slice in range(num_slices):
        gaussian_center_z = (start_index_z + num_slice * m) * dz
        sources[num_slice, :, :] += np.exp(
            -0.5 * ((z1 - gaussian_center_z) ** 2.0 + x1 ** 2.0) / (sigma ** 2.0)
        )
    sources /= 2 * np.pi * sigma * sigma
    return sources


def extract_kernel_from_solution(sol, start_index_z, end_index_z, m, n, precision):
    green_func_slice = sol[start_index_z:end_index_z + 1:m, ::m]
    nz_new = green_func_slice.shape[0]
    center_index = (n - 1) // 2
    x_index_map = np.abs(np.arange(n) - center_index)
    green_func_slice_spatial = np.zeros(shape=(nz_new, n), dtype=precision)
    valid_mask = x_index_map < green_func_slice.shape[1]
    green_func_slice_spatial[:, valid_mask] = green_func_slice[:, x_index_map[valid_mask]]
    return green_func_slice_spatial


def compute_greens_function(n, nz, a, b, k, vz, m, sigma, precision=np.complex64):
    """
    Simplified layered Green's function computation.
    Keeps the same numerical algorithm as the original implementation.
    """
    # ------------------------------------------------------------
    # Extended domain + PML settings
    num_extra_cells_z = 10
    num_extra_cells_x = max(10, m)

    d = 1.0 / (n - 1)
    dz = (b - a) / (nz - 1)
    pml_width = 2 * np.pi * np.max(vz) / k
    pml_cells_x = int(np.ceil(pml_width / (d / m)))
    pml_cells_z = int(np.ceil(pml_width / (dz / m)))

    num_cells_x = int(np.ceil(1.1 / (d / m))) + num_extra_cells_x + pml_cells_x
    num_cells_z = m * (nz - 1) + 2 * (num_extra_cells_z + pml_cells_z)

    extent_x = (d / m) * num_cells_x
    extent_z = (dz / m) * num_cells_z

    # ------------------------------------------------------------
    # Velocity preparation (decimated fine grid)
    vz_extend = make_velocity_from_trace(vz=vz, nz=m * (nz - 1) + 1, nx=1)
    vz_extend = extend_vel_trace_1d(vz=vz_extend, pad_cells=num_extra_cells_z + pml_cells_z)
    vel = make_velocity_from_trace(vz=vz_extend, nz=num_cells_z + 1, nx=num_cells_x + 1)

    # ------------------------------------------------------------
    # Build Helmholtz matrix and factorize once
    mat = create_helmholtz2d_matrix_even(
        a1=extent_z,
        a2=extent_x,
        pad1=pml_cells_z,
        pad2=pml_cells_x,
        omega=k,
        precision=precision,
        vel=vel,
        pml_damping=50.0,
        adj=False,
        warnings=True,
    )
    mat_lu = splu(mat)

    # ------------------------------------------------------------
    # Create sources on the fine grid (even symmetry, x >= 0)
    grid_z = np.linspace(start=0, stop=extent_z, num=num_cells_z + 1, endpoint=True)
    grid_x = np.linspace(start=0, stop=extent_x, num=num_cells_x + 1, endpoint=True)
    z1, x1 = np.meshgrid(grid_z, grid_x, indexing="ij")

    sources = create_sources_for_helmholtz(
        z1=z1,
        x1=x1,
        num_slices=nz,
        start_index_z=num_extra_cells_z + pml_cells_z,
        dz=dz / m,
        m=m,
        sigma=sigma,
        precision=precision,
    )

    # ------------------------------------------------------------
    # Solve Helmholtz equation for each depth slice
    G = np.zeros(shape=(nz, nz, n), dtype=precision)
    start_index_z = num_extra_cells_z + pml_cells_z
    end_index_z = m * (nz - 1) + num_extra_cells_z + pml_cells_z

    for i in range(nz):
        sol1 = mat_lu.solve(
            np.reshape(sources[i, :, :], newshape=((num_cells_z + 1) * (num_cells_x + 1), 1))
        )
        sol = np.reshape(sol1, newshape=(num_cells_z + 1, num_cells_x + 1))
        G[:, i, :] = extract_kernel_from_solution(
            sol=sol,
            start_index_z=start_index_z,
            end_index_z=end_index_z,
            m=m,
            n=n,
            precision=precision,
        )

    return G, dz


def main():
    # Example parameters (replace with your own)
    n = 101
    nz = 101
    a = 0.0
    b = a + (1.0 / (n - 1)) * (nz - 1)
    freq = 10.0
    omega = 2 * np.pi * freq
    m = 5
    sigma = 0.004
    precision = np.complex64
    vz = np.zeros(shape=(nz, 1), dtype=np.float32) + 1.0

    G, dz = compute_greens_function(
        n=n,
        nz=nz,
        a=a,
        b=b,
        k=omega,
        vz=vz,
        m=m,
        sigma=sigma,
        precision=precision,
    )

    print("G shape:", G.shape)
    print("dz:", dz)


if __name__ == "__main__":
    main()
