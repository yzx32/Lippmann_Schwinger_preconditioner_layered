import os
import sys
import time
import numpy as np
from numpy import ndarray
import scipy.fft as scfft
from scipy import interpolate
from scipy.sparse.linalg import splu
import numba
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Pool
from multiprocessing.shared_memory import SharedMemory
from multiprocessing.managers import SharedMemoryManager
from .HelmholtzOperators import create_helmholtz2d_matrix_even
from Utilities import TypeChecker, FourierTools
import matplotlib.pyplot as plt


def func_helper2D(params):
    """
    Helper function to solve Helmholtz equation in 2D.
    Extract spatial-domain Green's function on the coarse grid.

    :param params:
        params[0]: (2D numpy.ndarray)
            Solved Green's functions for the depth slice
        params[1]: (np.complex64 or np.complex128)
            precision
        params[2]: (int)
            Index for starting extraction in z direction
        params[3]: (int)
            Index for ending extraction in z direction
        params[4]: (int)
            self._m (decimation factor)
        params[5]: (np.ndarray)
            self._cutoff_func_coarse_grid (unused in spatial mode)
        params[6]: (float)
            fine grid spacing along x (unused in spatial mode)
        params[7]: (int)
            depth slice number (source slice)
        params[8]: (int)
            number of physical x samples (n)
        params[9]: (str)
            shared memory object name holding the Green's function
        params[10]: (bool)
            verbose flag
    """

    t_start = time.time()

    # ------------------------------------------------------------
    # Read in parameters

    green_func = params[0]
    precision = params[1]
    start_index_z = params[2]
    end_index_z = params[3]
    m = params[4]
    num_slice = params[7]
    n = params[8]
    sm_name = params[9]
    verbose = params[10]

    # ------------------------------------------------------------
    # Extract solution

    t1 = time.time()

    green_func_slice = green_func[start_index_z:end_index_z + 1:m, ::m]

    nz_new = green_func_slice.shape[0]
    center_index = (n - 1) // 2
    x_index_map = np.abs(np.arange(n) - center_index)

    # Map even-symmetry solver output (x >= 0) to physical grid x in [-0.5, 0.5].
    # Kernel is stored as G[target_z, source_z, x_index] with x_index centered at 0.
    green_func_slice_spatial = np.zeros(shape=(nz_new, n), dtype=precision)
    valid_mask = x_index_map < green_func_slice.shape[1]
    green_func_slice_spatial[:, valid_mask] = green_func_slice[:, x_index_map[valid_mask]]

    t2 = time.time()
    if verbose:
        print(
            "Thread num: ", num_slice, ", Extraction done  in",
            "{:6.2f}".format(t2 - t1), " s"
        )

    # ------------------------------------------------------------
    # Copy result to shared memory

    sm = SharedMemory(sm_name)
    data = ndarray(shape=(nz_new, nz_new, n), dtype=precision, buffer=sm.buf)
    data[:, num_slice, :] += green_func_slice_spatial
    sm.close()

    t_end = time.time()
    if verbose:
        print("Thread num", num_slice, "finished in", "{:6.2f}".format(t_end - t_start), "s")


class TruncatedKernelGeneralVz2d:

    def __init__(self, n, nz, a, b, k, vz, m, sigma, precision, green_func_dir, num_threads, no_mpi=False, verbose=False, light_mode=False):
        """
        The Helmholtz equation reads (lap + k^2 / vz^2)u = f, on the domain [a,b] x [-0.5, 0.5].

        :param n: The field will have shape n x nz, with n odd. This means that the cube
        [-0.5, 0.5] is gridded into n points. The points have coordinates {-0.5 + k/(n-1) : 0 <= k <= n-1}.
        :param nz: The field will have shape n x nz, with n odd. This means that the interval [a, b] is gridded
        into nz points. The points have coordinates {a + (b-a)k/(nz-1) : 0 <= k <= nz-1}.
        :param a: The domain in z direction is [a, b] with 0 < a < b.
        :param b: The domain in z direction is [a, b] with 0 < a < b.
        :param k: The frequency k.
        :param vz: The 1D vz velocity profile. Must be ndarray of shape (nz, 1).
        :param m: Decimation factor for calculating Green's function on a fine grid.
        :param sigma: The standard deviation of delta to inject for Green's function calculation.
        :param precision: np.complex64 or np.complex128
        :param green_func_dir: Name of directory where to read / write Green's function from.
        :param num_threads: Maximum number of threads to use
        :param no_mpi: bool (if False do not use multiprocessing)
        :param verbose: bool (if True print messages during Green's function calculation).
        :param light_mode: bool (if True an empty class is initialized)
        """

        TypeChecker.check(x=light_mode, expected_type=(bool,))
        self._initialized_flag = not light_mode
        self._green_func_set_flag = not light_mode

        if not light_mode:

            print("\n\nInitializing the class")

            TypeChecker.check(x=n, expected_type=(int,))
            if n % 2 != 1 or n < 3:
                raise ValueError("n must be an odd integer >= 3")

            TypeChecker.check(x=nz, expected_type=(int,))
            if nz < 2:
                raise ValueError("n must be an integer >= 2")

            TypeChecker.check(x=a, expected_type=(float,))
            TypeChecker.check_float_strict_lower_bound(x=b, lb=a)
            TypeChecker.check_float_positive(k)

            # Minimum velocity of 0.1 km/s
            TypeChecker.check_ndarray(x=vz, shape=(nz, 1), dtypes=(np.float32,), lb=0.1)
            TypeChecker.check_int_positive(m)

            TypeChecker.check_float_positive(x=sigma)

            if precision not in [np.complex64, np.complex128]:
                raise TypeError("Only precision types numpy.complex64 or numpy.complex128 are supported")

            TypeChecker.check(x=green_func_dir, expected_type=(str,))
            if not os.path.exists(green_func_dir):
                os.makedirs(green_func_dir)

            TypeChecker.check_int_positive(x=num_threads)
            TypeChecker.check(x=no_mpi, expected_type=(bool,))
            TypeChecker.check(x=verbose, expected_type=(bool,))

            self._n = n
            self._nz = nz
            self._k = k
            self._a = a
            self._b = b
            self._vz = vz
            self._m = m
            self._sigma = sigma
            self._precision = precision
            self._green_func_dir = green_func_dir
            self._num_threads = num_threads
            self._no_mpi = no_mpi
            self._verbose = verbose

            self._cutoff1 = 1.0
            self._cutoff2 = 1.1

            # Run class initializer
            self.__initialize_class()

    def set_parameters(self, n, nz, a, b, k, vz, m, sigma, precision, green_func_dir, num_threads, green_func_set=True, no_mpi=False, verbose=False):
        """
        The Helmholtz equation reads (lap + k^2 / vz^2)u = f, on the domain [a,b] x [-0.5, 0.5].

        :param n: The field will have shape n x nz, with n odd. This means that the cube
        [-0.5, 0.5] is gridded into n points. The points have coordinates {-0.5 + k/(n-1) : 0 <= k <= n-1}.
        :param nz: The field will have shape n x nz, with n odd. This means that the interval [a, b] is gridded
        into nz points. The points have coordinates {a + (b-a)k/(nz-1) : 0 <= k <= nz-1}.
        :param a: The domain in z direction is [a, b] with 0 < a < b.
        :param b: The domain in z direction is [a, b] with 0 < a < b.
        :param k: The frequency k.
        :param vz: The 1D vz velocity profile. Must be ndarray of shape (nz, 1).
        :param m: Decimation factor for calculating Green's function on a fine grid.
        :param sigma: The standard deviation of delta to inject for Green's function calculation.
        :param precision: np.complex64 or np.complex128
        :param green_func_dir: Name of directory where to read / write Green's function from.
        :param num_threads: Maximum number of threads to use
        :param green_func_set: bool (if False do not set Green's function)
        :param no_mpi: bool (if False do not use multiprocessing)
        :param verbose: bool (if True print messages during Green's function calculation).
        """

        print("\n\nInitializing the class")

        TypeChecker.check(x=n, expected_type=(int,))
        if n % 2 != 1 or n < 3:
            raise ValueError("n must be an odd integer >= 3")

        TypeChecker.check(x=nz, expected_type=(int,))
        if nz < 2:
            raise ValueError("n must be an integer >= 2")

        TypeChecker.check(x=a, expected_type=(float,))
        TypeChecker.check_float_strict_lower_bound(x=b, lb=a)
        TypeChecker.check_float_positive(k)

        # Minimum velocity of 0.1 km/s
        TypeChecker.check_ndarray(x=vz, shape=(nz, 1), dtypes=(np.float32,), lb=0.1)
        TypeChecker.check_int_positive(m)

        TypeChecker.check_float_positive(x=sigma)

        if precision not in [np.complex64, np.complex128]:
            raise TypeError("Only precision types numpy.complex64 or numpy.complex128 are supported")

        TypeChecker.check(x=green_func_dir, expected_type=(str,))
        if not os.path.exists(green_func_dir):
            print("\n")
            print("Green's function directory does not exist or is empty.")
            print("Class set_parameters method failed. Exiting without changes to class.")
            print("\n")
            return

        file_name = os.path.join(green_func_dir, "green_func.npz")
        if not os.path.exists(file_name):
            print("\n")
            print("Green's function file does not exist.")
            print("Class set_parameters method failed. Exiting without changes to class.")
            print("\n")

        TypeChecker.check_int_positive(x=num_threads)
        TypeChecker.check(x=green_func_set, expected_type=(bool,))
        TypeChecker.check(x=no_mpi, expected_type=(bool,))
        TypeChecker.check(x=verbose, expected_type=(bool,))

        self._n = n
        self._nz = nz
        self._k = k
        self._a = a
        self._b = b
        self._vz = vz
        self._m = m
        self._sigma = sigma
        self._precision = precision
        self._green_func_dir = green_func_dir
        self._num_threads = num_threads
        self._no_mpi = no_mpi
        self._verbose = verbose

        self._cutoff1 = 1.0
        self._cutoff2 = 1.2

        self.__initialize_class(green_func_flag=False)
        if green_func_set:
            self.__read_green_func()
        self._initialized_flag = True
        self._green_func_set_flag = green_func_set

    
    def write_green_func(self, green_func_dir=None):
        """
        :param green_func_dir: Directory to save green's function to. If None, use value from class.
        """
        if not self._green_func_set_flag:
            raise ValueError("Class initialized in light mode or Green's function not set, cannot perform operation.")

        else:
            file_dir = self._green_func_dir
            if green_func_dir is not None:
                TypeChecker.check(x=green_func_dir, expected_type=(str,))
                if not os.path.exists(green_func_dir):
                    os.makedirs(green_func_dir)
                file_dir = green_func_dir

            np.savez(os.path.join(file_dir, "green_func.npz"), self._green_func)

    @property
    def greens_func(self):
        if not self._green_func_set_flag:
            raise ValueError("Class initialized in light mode or Green's function not set, cannot perform operation.")
        else:
            return self._green_func

    @greens_func.setter
    # Change 1
    def greens_func(self, green_func):

        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")

        TypeChecker.check_ndarray(
            x=green_func,
            dtypes=(self._precision,),
            shape=(self._nz, self._nz, self._n)
        )

        self._green_func = green_func
        self._green_func_set_flag = True

    @property
    def green_func_bytes(self):

        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")

        # Calculate number of bytes
        num_bytes = self._nz * self._nz * self._n
        if self._precision == np.complex64:
            num_bytes *= 8
        if self._precision == np.complex128:
            num_bytes *= 16

        return num_bytes

    @property
    def green_func_shape(self):

        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")

        return (self._nz, self._nz, self._n)

    @property
    def n(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._n

    @property
    def nz(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._nz

    @property
    def k(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._k

    @property
    def a(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._a

    @property
    def b(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._b

    @property
    def vz(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._vz

    @property
    def m(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._m

    @property
    def sigma(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._sigma

    @property
    def precision(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._precision

    @property
    def green_func_dir(self):
        if not self._initialized_flag:
            raise ValueError("Class initialized in light mode, cannot perform operation.")
        else:
            return self._green_func_dir

    def __calculate_green_func(self):

        t11 = time.time()
        print("\nStarting Green's Function calculation ")

        # Extra cells to deal with Helmholtz solver issues on top & bottom
        num_extra_cells_z = 10
        num_extra_cells_x = max(10, self._m)

        # Calculate parameters for 2D even Helmholtz solver
        # Use extra space
        d = self._d / self._m
        dz = self._dz / self._m
        pml_width = 2 * np.pi * np.max(self._vz) / self._k
        pml_cells_x = int(np.ceil(pml_width / d))
        pml_cells_z = int(np.ceil(pml_width / dz))

        num_cells_x = int(np.ceil(self._cutoff2 / d)) + num_extra_cells_x + pml_cells_x
        num_cells_z = self._m * (self._nz - 1) + 2 * (num_extra_cells_z + pml_cells_z)

        extent_x = d * num_cells_x
        extent_z = dz * num_cells_z

        # Prepare velocity
        vz_extend = self.__make_velocity_from_trace(
            vz=self._vz,
            nz=self._m * (self._nz - 1) + 1,
            nx=1
        )

        vz_extend = self.__extend_vel_trace_1d(
            vz=vz_extend,
            pad_cells=num_extra_cells_z + pml_cells_z
        )

        vel = self.__make_velocity_from_trace(
            vz=vz_extend,
            nz=num_cells_z + 1,
            nx=num_cells_x + 1
        )

        # ----------------------------------------------------------------------
        # Solve Helmholtz equation for Green's function for all depth levels

        # Create Helmholtz matrix
        print("---------------------------------------------------")
        print("Creating helmholtz matrix and factorizing it...")
        t1 = time.time()
        mat = create_helmholtz2d_matrix_even(
            a1=extent_z,
            a2=extent_x,
            pad1=pml_cells_z,
            pad2=pml_cells_x,
            omega=self._k,
            precision=self._precision,
            vel=vel,
            pml_damping=50.0,
            adj=False,
            warnings=True
        )
        mat_lu = splu(mat)
        t2 = time.time()
        print("Helmholtz matrix created and factorized in ", "{:6.2f}".format(t2 - t1), " s")
        print("\n")

        # Source creation in parallel using numba
        print("---------------------------------------------------")
        print("Creating sources for Helmholtz solves...")
        t1 = time.time()

        grid_z = np.linspace(start=0, stop=extent_z, num=num_cells_z + 1, endpoint=True)
        grid_x = np.linspace(start=0, stop=extent_x, num=num_cells_x + 1, endpoint=True)
        z1, x1 = np.meshgrid(grid_z, grid_x, indexing="ij")
        sources = np.zeros(shape=(self._nz, num_cells_z + 1, num_cells_x + 1), dtype=np.float32)

        self.__create_sources_for_helmholtz(
            sources,
            z1=z1,
            x1=x1,
            num_slices=self._nz,
            start_index_z=num_extra_cells_z + pml_cells_z,
            dz=dz,
            m=self._m,
            sigma=self._sigma
        )
        sources = sources.astype(self._precision)

        t2 = time.time()
        print("\nSources created in ", "{:6.2f}".format(t2 - t1), " s")
        print("\n")

        # Solve the Helmholtz equation for all rhs
        print("---------------------------------------------------")
        print("Starting Helmholtz solves...")
        t1 = time.time()

        sol = sources * 0.0
        for i in range(self._nz):
            print("Solving for depth slice ", i)
            sol1 = mat_lu.solve(
                np.reshape(
                    sources[i, :, :], newshape=((num_cells_z + 1) * (num_cells_x + 1), 1)
                )
            )
            sol[i, :, :] += np.reshape(sol1, newshape=(num_cells_z + 1, num_cells_x + 1))

        t2 = time.time()
        print("\nHelmholtz solves completed in ", "{:6.2f}".format(t2 - t1), " s")
        print("\n")

        # ----------------------------------------------------------------------
        # Compute spatial-domain kernel
        # Change 2
        # Parallelize using multiprocessing
        if not self._no_mpi:

            # Calculate number of bytes
            # TODO: Check if this is correct
            num_bytes = self._nz * self._nz * self._n
            if self._precision == np.complex64:
                num_bytes *= 8
            if self._precision == np.complex128:
                num_bytes *= 16

            # Read in multiprocessing mode
            with SharedMemoryManager() as smm:

                # Create shared memory
                sm = smm.SharedMemory(size=num_bytes)
                temp = ndarray(
                    shape=(self._nz, self._nz, self._n),
                    dtype=self._precision,
                    buffer=sm.buf
                )
                temp *= 0

                param_tuple_list = [
                    (
                        sol[ii, :, :],
                        self._precision,
                        num_extra_cells_z + pml_cells_z,
                        self._m * (self._nz - 1) + num_extra_cells_z + pml_cells_z,
                        self._m,
                        self._cutoff_func_coarse_grid,
                        d,
                        ii,
                        self._n,
                        sm.name,
                        self._verbose
                    ) for ii in range(self._nz)
                ]

                with Pool(min(len(param_tuple_list), mp.cpu_count(), self._num_threads)) as pool:
                    max_ = len(param_tuple_list)

                    with tqdm(total=max_) as pbar:
                        for _ in pool.imap_unordered(func_helper2D, param_tuple_list):
                            pbar.update()

                self._green_func = temp * 1.0

            # Write Green's function to disk
            self.write_green_func()

        # Do not parallelize
        else:
            pass


        t22 = time.time()
        print("\nComputing 2d Green's function took ", "{:6.2f}".format(t22 - t11), " s\n")
        print("\nGreen's Function size in memory (Mb) : ", "{:6.2f}".format(sys.getsizeof(self._green_func) / 1e6))
        print("\n")

    @staticmethod
    @numba.njit(parallel=True)
    def __create_sources_for_helmholtz(sources, z1, x1, num_slices, start_index_z, dz, m, sigma):

        for num_slice in numba.prange(num_slices):

            print("Computing source number ", num_slice)

            gaussian_center_z = (start_index_z + num_slice * m) * dz
            sources[num_slice, :, :] += np.exp(-0.5 * ((z1 - gaussian_center_z) ** 2.0 + x1 ** 2.0) / (sigma ** 2.0))

        sources /= 2 * np.pi * sigma * sigma

    @staticmethod
    @numba.njit
    def __extend_vel_trace_1d(vz, pad_cells):
        """
        :param vz: velocity values as a 1D numpy array of shape [nz_in, 1], assumed dtype = np.float32
        :param pad_cells: number of cells to pad along each end
        """

        nz_in, _ = vz.shape
        nz_out = nz_in + 2 * pad_cells

        vz_out = np.zeros(shape=(nz_out, 1), dtype=np.float32)
        vz_out[pad_cells: pad_cells + nz_in, 0] = vz.flatten()
        vz_out[0: pad_cells, 0] = vz_out[pad_cells, 0]
        vz_out[pad_cells + nz_in: nz_out, 0] = vz_out[pad_cells + nz_in - 1, 0]

        return vz_out

    @staticmethod
    def __make_velocity_from_trace(vz, nz, nx):
        """
        :param vz: velocity values as a 2D numpy array of shape [N, 1], assumed dtype = np.float32
        :param nz: points along z direction
        :param nx: points along x direction

        The trace is first interpolated to a grid with nz points in z direction (same vertical extent).
        Then it is copied nx times in x direction.
        Result is returned as a numpy array or shape (nz, nx).
        """

        nz_in, _ = vz.shape

        z_start = 0.0
        z_end = nz_in

        coord_in = np.linspace(start=z_start, stop=z_end, num=nz_in, endpoint=True)
        val_in = np.reshape(vz, newshape=(nz_in,))

        f = interpolate.interp1d(coord_in, val_in, kind="linear")

        coord_out = np.linspace(start=z_start, stop=z_end, num=nz, endpoint=True)
        val_out = np.reshape(f(coord_out), newshape=(nz, 1))

        vel = np.zeros(shape=(nz, nx), dtype=np.float32)

        for ii in range(nz):
            vel[ii, :] = val_out[ii, 0]

        return vel

    def __check_grid_size(self):

        vmin = np.min(self._vz)
        lambda_min = 2 * np.pi * vmin / self._k
        grid_min = min(self._d, self._dz)

        if grid_min >= lambda_min / 5.0:
            raise ValueError("Minimum grid spacing condition violated")

        if grid_min >= lambda_min / 10.0:
            print("\nWarning: Recommended minimum grid spacing is 10 times smallest wave length.")
            print("Recommended minimum grid spacing", lambda_min / 10.0)
            print("Grid spacing detected", grid_min)

    def __read_green_func(self):

        file_name = os.path.join(self._green_func_dir, "green_func.npz")
        with np.load(file_name) as f:
            data = f["arr_0"]

        TypeChecker.check_ndarray(
            x=data,
            dtypes=(self._precision,),
            shape=(self._nz, self._nz, self._n)
        )

        self._green_func = data * 1.0

    def __calculate_cutoff_func(self):
        """
        Calculate cutoff function for use in Green's func calculation.
        Calculate for both fine and coarse grid, which starts at x=0.0, stops at x=2.0.
        The grid spacing for fine grid is self._d * self._m
        The grid spacing for coarse grid is self._d

        The function has the following formula:
            for all x <= self._cutoff1:
                f(x) = 1,
            for all x >= self._cutoff2:
                f(x) = 0,
            for all other x:
                f(x) = (e^(-1.0 / (self._cutoff2 - x))) /
                (e^(-1.0 / (self._cutoff2 - x)) + e^(-1.0 / (x - self._cutoff1)))
        """

        cutoff_func_coarse_grid = np.zeros(shape=(self._num_bins_non_neg,), dtype=np.float32)

        # Coarse grid calculation
        for ii in range(self._num_bins_non_neg):
            x = ii * self._d
            if x <= self._cutoff1:
                cutoff_func_coarse_grid[ii] = 1.0
            elif x >= self._cutoff2:
                cutoff_func_coarse_grid[ii] = 0.0
            else:
                t1 = np.exp(-1.0 / (self._cutoff2 - x))
                t2 = np.exp(-1.0 / (x - self._cutoff1))
                cutoff_func_coarse_grid[ii] = t1 / (t1 + t2)

        return cutoff_func_coarse_grid

    def __initialize_class(self, green_func_flag=True):

        # Calculate number of grid points for the domain [-2, 2] along one horizontal axis,
        # and index to crop the physical domain [-0.5, 0.5]
        self._num_bins = 4 * (self._n - 1)
        self._start_index = 3 * int((self._n - 1) / 2)
        self._end_index = 5 * int((self._n - 1) / 2)

        # Calculate horizontal grid spacing d
        # Calculate horizontal grid of wave numbers for any 1 dimension
        self._d = 1.0 / (self._n - 1)
        self._kgrid = 2 * np.pi * scfft.fftshift(scfft.fftfreq(n=self._num_bins, d=self._d))

        # Store only non-negative wave numbers
        self._num_bins_non_neg = 2 * (self._n - 1) + 1
        self._kgrid_non_neg = np.abs(self._kgrid[0:self._num_bins_non_neg][::-1])

        # Calculate z grid spacing d
        # Calculate z grid coordinates
        self._dz = (self._b - self._a) / (self._nz - 1)
        self._zgrid = np.linspace(start=self._a, stop=self._b, num=self._nz, endpoint=True)

        # Check grid size
        self.__check_grid_size()

        # Calculate cutoff functions
        self._cutoff_func_coarse_grid = self.__calculate_cutoff_func()

        # Calculate FT of Truncated Green's Function and apply fftshift
        if green_func_flag:
            self.__calculate_green_func()

        # Calculate integration weights
        self._mu = np.zeros(shape=(self._nz, 1), dtype=np.float32) + 1.0
        self._mu[0, 0] = 0.5
        self._mu[self._nz - 1, 0] = 0.5


if __name__ == "__main__":

    # ----------------------------------------------
    # 2d Test

    n_ = 101
    nz_ = 174
    a_ = 0.
    b_ = a_ + (1.0 / (n_ - 1)) * (nz_ - 1)
    freq_ = 10.0
    omega_ = 2 * np.pi * freq_
    m_ = 5
    sigma_ = 0.004
    precision_ = np.complex64
    green_func_dir_ = "Lippmann-Schwinger/Test/Data"
    num_threads_ = 4
    vz_ = np.zeros(shape=(nz_, 1), dtype=np.float32) + 1.0

    op = TruncatedKernelGeneralVz2d(
        n=n_,
        nz=nz_,
        a=a_,
        b=b_,
        k=omega_,
        vz=vz_,
        m=m_,
        sigma=sigma_,
        precision=precision_,
        green_func_dir=green_func_dir_,
        num_threads=num_threads_,
        verbose=False,
        light_mode=False
    )

    green_func_ = op.greens_func
    print("green_func shape:", green_func_.shape, "dtype:", green_func_.dtype)
    print("green_func |max|:", np.max(np.abs(green_func_)))
    print("green_func[0,0,0:5]:", green_func_[0, 0, 0:5])


