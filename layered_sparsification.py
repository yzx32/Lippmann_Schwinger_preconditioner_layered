import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ============================================================
# 0) Utilities
# ============================================================

def periodic_dx(i, j, nx):
    """Return (i-j) modulo nx as an integer in [0, nx-1]."""
    return (i - j) % nx

def gaussian_delta_2d(nx, nz, dx, dz, x0, z0, sigma_x, sigma_z):
    """
    Discrete Gaussian delta approx on grid with normalization:
    sum(delta)*dx*dz = 1
    """
    xs = (np.arange(nx) * dx)
    zs = (np.arange(nz) * dz)
    X, Z = np.meshgrid(xs, zs, indexing="xy")  # X: (nz,nx)
    # Note: We'll interpret x periodic by wrapping distance around half domain
    Lx = nx * dx
    # periodic distance to x0:
    dX = np.minimum(np.abs(X - x0), Lx - np.abs(X - x0))
    dZ = (Z - z0)
    w = np.exp(-0.5 * (dX / sigma_x) ** 2 - 0.5 * (dZ / sigma_z) ** 2)
    # normalize to unit integral
    w_sum = np.sum(w) * dx * dz
    return (w / w_sum).astype(np.complex128)  # shape (nz,nx)


# ============================================================
# 1) Background operator L0 = Δ + ω^2 m0(z)
#    - x periodic
#    - z Dirichlet (or add an absorbing layer yourself)
# ============================================================

class LayeredBackground:
    def __init__(self, nx, nz, dx, dz, omega, m0_z, bc_z="dirichlet"):
        """
        m0_z: array shape (nz,), background coefficient m0(z)
        bc_z: "dirichlet" implemented via one-sided boundary rows
        """
        self.nx, self.nz = nx, nz
        self.dx, self.dz = dx, dz
        self.omega = omega
        self.m0_z = np.asarray(m0_z, dtype=np.complex128)
        assert self.m0_z.shape == (nz,)
        self.bc_z = bc_z

        self.N = nx * nz
        self.L0 = self._build_L0()

    def _idx(self, ix, iz):
        return iz * self.nx + ix

    def _build_L0(self):
        nx, nz = self.nx, self.nz
        dx, dz = self.dx, self.dz
        w2 = (self.omega ** 2)

        rows, cols, vals = [], [], []

        inv_dx2 = 1.0 / (dx * dx)
        inv_dz2 = 1.0 / (dz * dz)

        for iz in range(nz):
            for ix in range(nx):
                p = self._idx(ix, iz)

                # Dirichlet boundary in z: enforce u=0 at iz=0, iz=nz-1
                if self.bc_z == "dirichlet" and (iz == 0 or iz == nz - 1):
                    rows.append(p); cols.append(p); vals.append(1.0)
                    continue

                # 2D Laplacian with x periodic
                center = 0.0

                # x neighbors (periodic)
                ixm = (ix - 1) % nx
                ixp = (ix + 1) % nx
                pm = self._idx(ixm, iz)
                pp = self._idx(ixp, iz)

                rows += [p, p]
                cols += [pm, pp]
                vals += [inv_dx2, inv_dx2]
                center += -2.0 * inv_dx2

                # z neighbors (non-periodic)
                izm = iz - 1
                izp = iz + 1
                if 0 <= izm < nz:
                    pmz = self._idx(ix, izm)
                    rows.append(p); cols.append(pmz); vals.append(inv_dz2)
                    center += -inv_dz2
                if 0 <= izp < nz:
                    ppz = self._idx(ix, izp)
                    rows.append(p); cols.append(ppz); vals.append(inv_dz2)
                    center += -inv_dz2

                # + ω^2 m0(z)
                center += w2 * self.m0_z[iz]
                rows.append(p); cols.append(p); vals.append(center)

        A = sp.csr_matrix((np.array(vals, dtype=np.complex128),
                           (np.array(rows), np.array(cols))),
                          shape=(self.N, self.N))
        return A

    def solve_L0(self, rhs):
        """
        Solve L0 u = rhs. rhs shape (nz,nx) or (N,)
        """
        if rhs.ndim == 2:
            b = rhs.reshape(-1)
        else:
            b = rhs
        # direct solve for precompute; you can switch to factorized for speed
        u = spla.spsolve(self.L0, b)
        return u.reshape(self.nz, self.nx)

    def precompute_green_table(self, sigma_x, sigma_z, x0=0.0, z_sources=None):
        """
        Compute G[m, m', ell] where ell indexes x offset.
        Output:
          G: complex array (nz, nz, nx) with G[target_z, source_z, dx_index]
        """
        nx, nz = self.nx, self.nz
        dx, dz = self.dx, self.dz

        if z_sources is None:
            z_sources = np.arange(nz)

        G = np.zeros((nz, nz, nx), dtype=np.complex128)

        # physical z coords
        z_coords = np.arange(nz) * dz

        for mprime in z_sources:
            z0 = z_coords[mprime]
            delta = gaussian_delta_2d(nx, nz, dx, dz, x0=x0, z0=z0,
                                      sigma_x=sigma_x, sigma_z=sigma_z)
            g = self.solve_L0(delta)  # shape (nz,nx)

            # Store G[m, m', ell] = g(z_m, x_ell) with source at x=0
            for m in range(nz):
                G[m, mprime, :] = g[m, :]

        return G


# ============================================================
# 2) ApplyK using Green table and x-translation invariance
#    u(i,m) = dx dz * sum_{m'} sum_j G[m,m', i-j] q(j,m')
#    Efficient via FFT in x.
# ============================================================

class GreenOperator:
    def __init__(self, G, dx, dz):
        """
        G shape (nz, nz, nx): G[target_z, source_z, dx]
        We'll precompute FFT over dx for each (m,m').
        """
        self.G = np.asarray(G, dtype=np.complex128)
        self.nz, _, self.nx = self.G.shape
        self.dx = dx
        self.dz = dz

        # FFT along dx dimension
        self.Ghat = np.fft.fft(self.G, axis=2)  # (nz,nz,nx)

    def applyK(self, q):
        """
        q shape (nz,nx) complex
        return u shape (nz,nx) complex
        """
        q = np.asarray(q, dtype=np.complex128)
        assert q.shape == (self.nz, self.nx)

        # FFT in x for each source_z
        qhat = np.fft.fft(q, axis=1)  # (nz,nx)

        uhat = np.zeros((self.nz, self.nx), dtype=np.complex128)
        for m in range(self.nz):
            # uhat[m,:] += dx*dz * sum_{m'} Ghat[m,m',:] * qhat[m',:]
            uhat_m = np.zeros((self.nx,), dtype=np.complex128)
            for mp in range(self.nz):
                uhat_m += self.Ghat[m, mp, :] * qhat[mp, :]
            uhat[m, :] = (self.dx * self.dz) * uhat_m

        u = np.fft.ifft(uhat, axis=1)
        return u


# ============================================================
# 3) Patch definitions and training (alpha, beta)
# ============================================================

def patch_indices(nx, nz, x_start, x_len, z_list):
    """
    Return list of (iz, ix) indices belonging to a patch.
    - x interval: [x_start, x_start+x_len) modulo nx
    - z_list: list/array of z indices included
    """
    idxs = []
    for iz in z_list:
        for t in range(x_len):
            ix = (x_start + t) % nx
            idxs.append((iz, ix))
    return idxs

def mask_from_indices(nx, nz, idxs):
    mask = np.zeros((nz, nx), dtype=bool)
    for iz, ix in idxs:
        mask[iz, ix] = True
    return mask

def vec_restrict(u, idxs):
    """Extract u|_mu as a vector (|mu|,). u shape (nz,nx)."""
    return np.array([u[iz, ix] for (iz, ix) in idxs], dtype=np.complex128)

def vec_scatter(v, nx, nz, idxs):
    """Create full grid array with v placed on idxs, zeros elsewhere."""
    a = np.zeros((nz, nx), dtype=np.complex128)
    for k, (iz, ix) in enumerate(idxs):
        a[iz, ix] = v[k]
    return a

def random_outside_source(nx, nz, outside_mask, rng):
    """
    Create random complex source supported on outside_mask.
    """
    q = np.zeros((nz, nx), dtype=np.complex128)
    # i.i.d complex gaussian on outside
    re = rng.standard_normal((nz, nx))
    im = rng.standard_normal((nz, nx))
    q[outside_mask] = (re[outside_mask] + 1j * im[outside_mask])
    # normalize energy
    norm = np.linalg.norm(q.ravel())
    if norm > 0:
        q /= norm
    return q

class PatchPreconditioner:
    def __init__(self, green_op: GreenOperator, nx, nz):
        self.K = green_op
        self.nx, self.nz = nx, nz
        self.patches = []  # list of dicts: {"idxs":..., "alpha":..., "beta":...}

    def train_patch(self, mu_idxs, nu_mask, r=200, seed=0, gain_normalize=True):
        """
        mu_idxs: list of (iz,ix) in patch mu
        nu_mask: boolean mask for buffer nu (True inside nu)
        r: number of outside samples
        """
        rng = np.random.default_rng(seed)
        nz, nx = self.nz, self.nx

        mu_mask = mask_from_indices(nx, nz, mu_idxs)
        outside_mask = ~nu_mask  # sources only in nu^c

        # Build P = [ (K q^k)|_mu ]
        P = np.zeros((len(mu_idxs), r), dtype=np.complex128)
        for k in range(r):
            qk = random_outside_source(nx, nz, outside_mask, rng)
            uk = self.K.applyK(qk)
            pk = vec_restrict(uk, mu_idxs)
            P[:, k] = pk

        # SVD: alpha = left singular vector for smallest singular value
        # Use economy SVD on P (|mu| x r). If |mu| small, full SVD fine.
        U, S, Vh = np.linalg.svd(P, full_matrices=False)
        alpha = U[:, -1]
        alpha /= np.linalg.norm(alpha)

        # beta = (K_{mu,mu})^* alpha
        # In our symmetric-ish construction, we use: beta = (K a)|_mu with a supported on mu and values alpha
        # (This matches your "build a, ApplyK, restrict" recipe.)
        a = vec_scatter(alpha, nx, nz, mu_idxs)
        b = self.K.applyK(a)
        beta = vec_restrict(b, mu_idxs)

        if gain_normalize:
            denom = np.vdot(alpha, beta)  # alpha^* beta
            if np.abs(denom) > 1e-14:
                beta = beta / denom  # enforce alpha^* beta = 1

        self.patches.append({"idxs": mu_idxs, "alpha": alpha, "beta": beta})

    def apply(self, u):
        """
        Apply rank-1 patch corrections: u|_mu <- u|_mu - beta (alpha^* u|_mu)
        """
        u = np.array(u, dtype=np.complex128, copy=True)
        for P in self.patches:
            idxs = P["idxs"]
            alpha = P["alpha"]
            beta = P["beta"]
            u_mu = vec_restrict(u, idxs)
            s = np.vdot(alpha, u_mu)  # alpha^* u_mu
            u_mu_new = u_mu - beta * s
            # scatter back
            for k, (iz, ix) in enumerate(idxs):
                u[iz, ix] = u_mu_new[k]
        return u


# ============================================================
# 4) Lippmann–Schwinger operator and GMRES solve
#     (I - ω^2 K M_eta) φ = K f
# ============================================================

class LippmannSchwingerSolver:
    def __init__(self, K: GreenOperator, omega, eta):
        """
        eta: perturbation η(y), shape (nz,nx)
        """
        self.K = K
        self.omega = omega
        self.eta = np.asarray(eta, dtype=np.complex128)
        self.nz, self.nx = self.eta.shape

    def apply_A(self, phi):
        """
        A(phi) = phi - ω^2 K( eta * phi )
        """
        phi = np.asarray(phi, dtype=np.complex128).reshape(self.nz, self.nx)
        tmp = self.eta * phi
        Ktmp = self.K.applyK(tmp)
        return phi - (self.omega ** 2) * Ktmp

    def solve(self, f, precond: PatchPreconditioner = None, tol=1e-8, maxiter=200):
        """
        Solve (I - ω^2 K M_eta) φ = K f using GMRES.
        Right-hand side b = K f.
        If precond provided, use right preconditioning: solve A(P(y))=b, φ=P(y).
        """
        f = np.asarray(f, dtype=np.complex128).reshape(self.nz, self.nx)
        b = self.K.applyK(f)

        N = self.nx * self.nz

        def matvec(y_flat):
            y = y_flat.reshape(self.nz, self.nx)
            if precond is not None:
                py = precond.apply(y)
                Ay = self.apply_A(py)
                return Ay.reshape(-1)
            else:
                Ay = self.apply_A(y)
                return Ay.reshape(-1)

        Aop = spla.LinearOperator((N, N), matvec=matvec, dtype=np.complex128)

        b_flat = b.reshape(-1)

        # Initial guess zero
        x0 = np.zeros_like(b_flat)

        sol, info = spla.gmres(Aop, b_flat, x0=x0, tol=tol, restart=50, maxiter=maxiter)

        y = sol.reshape(self.nz, self.nx)
        phi = precond.apply(y) if precond is not None else y
        return phi, info


# ============================================================
# 5) Example: end-to-end run
# ============================================================

if __name__ == "__main__":
    # Grid
    nx, nz = 64, 48
    Lx, Lz = 1.0, 1.0
    dx, dz = Lx / nx, Lz / nz

    omega = 80.0  # choose your frequency

    # Layered background m0(z): example
    z = np.arange(nz) * dz
    m0 = 1.0 + 0.5 * (z > 0.5)  # two layers
    bg = LayeredBackground(nx, nz, dx, dz, omega, m0, bc_z="dirichlet")

    # Green table
    sigma_x = 1.5 * dx
    sigma_z = 1.5 * dz
    G = bg.precompute_green_table(sigma_x=sigma_x, sigma_z=sigma_z, x0=0.0)

    K = GreenOperator(G, dx=dx, dz=dz)

    # Perturbation eta(y): localized bump
    X, Z = np.meshgrid(np.arange(nx) * dx, np.arange(nz) * dz, indexing="xy")
    eta = 0.2 * np.exp(-((X - 0.5) ** 2 + (Z - 0.6) ** 2) / (2 * 0.05 ** 2))

    # RHS f: localized source
    f = np.exp(-((X - 0.3) ** 2 + (Z - 0.4) ** 2) / (2 * 0.03 ** 2)).astype(np.complex128)

    # Train patch preconditioner
    prec = PatchPreconditioner(K, nx=nx, nz=nz)

    # Define a patch on a few z layers
    mu = patch_indices(nx, nz, x_start=10, x_len=12, z_list=[20, 21, 22])  # patch μ
    # Define buffer ν (thicker region around μ)
    nu_mask = np.zeros((nz, nx), dtype=bool)
    # simple rectangular buffer around patch in x and z
    for iz in range(18, 25):
        if 0 <= iz < nz:
            for ix in range(6, 28):
                nu_mask[iz, ix % nx] = True

    prec.train_patch(mu_idxs=mu, nu_mask=nu_mask, r=200, seed=0, gain_normalize=True)

    # Solve LS with GMRES + right preconditioning
    ls = LippmannSchwingerSolver(K, omega=omega, eta=eta)
    phi, info = ls.solve(f, precond=prec, tol=1e-6, maxiter=100)

    print("GMRES info:", info)
    print("phi norm:", np.linalg.norm(phi))
