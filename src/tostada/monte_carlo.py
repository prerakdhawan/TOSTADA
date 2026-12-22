"""
Metropolis Monte-Carlo sampling of point distributions in 2D and 3D.

Generates an equilibrium configuration of interacting particles under an arbitrary isotropic pair potential u(r) and an optional external field, and returns a tostada.PointDistribution.
The dimensionality is read from the PointDistribution (BoxSize and the spread of the z-coordinate) and the boundary conditions follow the same convention as PointDistribution.build_tree():
`is_periodic` controls x and y, `z_periodicity` controls z. A 3D run that is periodic in x and y but open in z, a confined monolayer held by an external trap, is therefore is_periodic=True, z_periodicity=False.

TOSTADA builds one neighbour list per sweep instead of rebuilding a cKDTree after every accepted move. The list is built with a radius of r_cut + 2*|step|, which
keeps it exact for a whole sweep: every particle is displaced at most once per sweep and by at most |step|, a particle is still at
its listed position when its own move is attempted, so a pair further apart than r_cut + 2*|step| at build time cannot come within r_cut of a trial position. 
"""

import numpy as np
from scipy.spatial import cKDTree
from tostada.PointDistribution import PointDistribution

def minimum_image(vec, L, periodic):
    """
    Periodize separation vectors back into the box, along the periodic axes only.

    Helper function for :class:`~tostada.monte_carlo.MonteCarlo`, not meant to be called directly.

    Particles in the bulk are unaffected; only pairs straddling a periodic boundary are shifted.
    Open axes are left alone.

    Parameters
    ----------
    vec : ~numpy.ndarray
        Separation vectors. Array of shape ``(..., ndim)``.

    L : ~numpy.ndarray
        Box length along each axis. Array of shape ``(ndim,)``.

    periodic : ~numpy.ndarray
        Whether each axis obeys periodic boundaries. Boolean array of shape ``(ndim,)``.

    Returns
    -------
    ~numpy.ndarray
        Shifted separation vectors, same shape as ``vec``.
    """
    out = np.array(vec, dtype=float, copy=True)
    p = np.asarray(periodic, dtype=bool)
    if p.any():
        Lp = np.asarray(L, dtype=float)[p]
        out[..., p] -= Lp * np.round(out[..., p] / Lp)
    return out

def wrap_coordinates(vec, L, periodic):
    """
    Wrap coordinates back into the box along the periodic axes only, so that a particle leaving one edge reappears at the opposite one.

    Helper function for :class:`~tostada.monte_carlo.MonteCarlo`, not meant to be called directly.

    Coordinates along a periodic axis end up in ``[0, L)``, as ``cKDTree`` requires.
    Open axes are left alone and may be negative.

    Parameters
    ----------
    vec : ~numpy.ndarray
        Positions. Array of shape ``(..., ndim)``.

    L : ~numpy.ndarray
        Box length along each axis. Array of shape ``(ndim,)``.

    periodic : ~numpy.ndarray
        Whether each axis obeys periodic boundaries. Boolean array of shape ``(ndim,)``.

    Returns
    -------
    ~numpy.ndarray
        Wrapped coordinates, same shape as ``vec``.
    """
    out = np.array(vec, dtype=float, copy=True)
    p = np.asarray(periodic, dtype=bool)
    if p.any():
        Lp = np.asarray(L, dtype=float)[p]
        w = np.mod(out[..., p], Lp)
        # np.mod of a tiny negative number rounds up to exactly L in floating
        # point, which cKDTree rejects
        out[..., p] = np.where(w >= Lp, 0.0, w)
    return out


class MonteCarlo:
    r"""
    NVT Metropolis Monte-Carlo sampler for a :class:`~tostada.PointDistribution.PointDistribution` in 2D/3D.

    Samples the Boltzmann distribution of N particles at fixed number, volume and temperature, interacting through an isotropic pair potential :math:`u(r)` and an
    optional external field. Single-particle displacement moves only. The sampler generates an equilibrium configuration and :meth:`run` returns a :class:`~tostada.PointDistribution.PointDistribution`.

    The probability for a trial move of a particle to be accepted is given by:

    .. math::

        P_\mathrm{accept} = \begin{cases}
        1, & \Delta E \le 0\\
        \exp(-\Delta E / k_B T), & \Delta E > 0
        \end{cases}

    The dimensionality is read (if not specified) from the :class:`~tostada.PointDistribution.PointDistribution` (``BoxSize`` and the spread of the z-coordinate)
    and the boundary conditions follow the same convention as :meth:`~tostada.PointDistribution.PointDistribution.build_tree`:
    ``is_periodic`` controls x and y, ``z_periodicity`` controls z. A 3D run that is periodic in x and y but open in z, a confined monolayer held by an external trap,
    is therefore ``is_periodic = True``, ``z_periodicity = False``.

    Parameters
    ----------
    distribution : :class:`~tostada.PointDistribution.PointDistribution`
        Initial configuration. Its ``BoxSize`` sets the simulation domain and its ``dmean`` sets the length scale of the trial displacements.

    potential : callable
        Pair potential ``u(r, **potential_kwargs)`` returning an energy for an array of pair distances r. 
        Any function of this shape works. The following potentials are provided in :mod:`~tostada.Statistics`:

        - :meth:`~tostada.Statistics.yukawa_potential_hard`

        - :meth:`~tostada.Statistics.inverse_power_potential`

        - :meth:`~tostada.Statistics.wca_potential`

        - :meth:`~tostada.Statistics.hertzian_potential`

        - :meth:`~tostada.Statistics.lennard_jones_potential`

        - :meth:`~tostada.Statistics.square_well_potential`

        - :meth:`~tostada.Statistics.tabulated_potential`

    kT : float
        Temperature in units of the potential's energy scale (:math:`k_B = 1`). Large ``kT`` corresponds to disordered configurations, small ``kT`` to ordered ones.

    r_cut : float
        Interaction range. Pairs beyond ``r_cut`` are ignored, so ``r_cut`` must be large enough that ``u(r_cut)`` is negligible. The minimum-image convention
        requires ``r_cut <= L/2`` along every periodic axis, otherwise a particle may interact with two images of the same neighbour.

    potential_kwargs : dict, optional
        Parameters forwarded to ``potential``, e.g. ``dict(eps=5, kappa=0.5, ...)``.

    external : callable, optional
        External field ``u_ext(pos, **external_kwargs)`` acting on a single particle,
        where ``pos`` is a length-3 position. If ``None``, no external field is applied.

    external_kwargs : dict, optional
        Parameters forwarded to ``external``.

    is_periodic : bool, optional
        Periodic boundaries along x and y. Default is ``True``.

    z_periodicity : bool, optional
        Periodic boundaries along z. Set ``False`` for a slab or a confined
        monolayer held by an external trap. Ignored in 2D. Default is ``False``.

    ndim : int, optional
        Force 2D or 3D. If ``None``, inferred as 3 when ``BoxSize[2] > 0`` or the
        z-coordinates have a finite spread. Worth setting explicitly when a 2D
        distribution has been given z-coordinates by hand after construction.

    seed : int, optional
        Seed for reproducibility.

    Attributes
    ----------
    E : float
        Running total energy, updated by the accepted moves. Is ``None`` until :meth:`run` is called.
        
    energies : list of float
        Total energy after each production sweep. Length ``n_sweeps``.

    acceptance : list of float
        Acceptance ratio of each sweep, including the equilibration sweeps. Length ``n_equil + n_sweeps``.

    samples : list of :class:`~tostada.PointDistribution.PointDistribution`
        Configurations collected during the production run when ``stride`` is set in :meth:`run`.
        Length ``n_sweeps // stride``. Used for ensemble averages of :math:`S(q)` or :math:`g(r)`.

    Notes
    -----
    TOSTADA builds one neighbour list per :meth:`sweep` instead of rebuilding a ``cKDTree`` after every accepted move.
    The list is built with a radius of ``r_cut + 2*|step|``, which keeps it exact for a whole :meth:`sweep`:
    every particle is displaced at most once per :meth:`sweep` and by at most ``|step|``, a particle is still at
    its listed position when its own move is attempted, so a pair further apart than ``r_cut + 2*|step|`` at build time
    cannot come within ``r_cut`` of a trial position.
    """
    def __init__(self, distribution, potential, kT, r_cut,
                 potential_kwargs=None, external=None, external_kwargs=None,
                 is_periodic=True, z_periodicity=False, ndim=None, seed=None):
        self.distribution = distribution
        box = np.asarray(distribution.BoxSize, dtype=float)
        if ndim is None:
            ndim = 3 if (box[2] > 0 or np.ptp(distribution.positions[:, 2]) > 0) else 2
        self.ndim = int(ndim)
        self.periodic = np.array([bool(is_periodic), bool(is_periodic),
                                  bool(z_periodicity)])[:self.ndim]
        self.L = box[:self.ndim]
        self.pos = wrap_coordinates(np.array(distribution.positions[:, :self.ndim], dtype=float),
                                    self.L, self.periodic)
        self.N = self.pos.shape[0]
        self.kT = float(kT)
        self.r_cut = float(r_cut)
        self.u = potential
        self.ukw = dict(potential_kwargs or {})
        self.ext = external
        self.extkw = dict(external_kwargs or {})
        self.rng = np.random.default_rng(seed)

        self.dmean = float(distribution.dmean)
        if not np.isfinite(self.dmean) or self.dmean <= 0:
            self.dmean = float(np.prod(np.where(self.L > 0, self.L, 1.0)) / self.N) ** (1.0 / self.ndim)

        for d in range(self.ndim):
            if self.periodic[d] and self.r_cut > 0.5 * self.L[d]:
                raise ValueError(
                    'r_cut={c} exceeds half the box length along axis {d} (L/2={h}). '
                    'The minimum-image convention requires r_cut <= L/2.'.format(
                        c=self.r_cut, d=d, h=0.5 * self.L[d]))

        self.E = None
        self.energies, self.acceptance, self.samples = [], [], []

    # ---------------------------------------------------------------- helpers-----------------------------------------------------------------------

    def _tree(self):
        """
        cKDTree over the current positions, periodic along the periodic axes.
        A zero entry in boxsize marks an open axis, as in the rest of tostada.
        """
        if self.periodic.any():
            return cKDTree(self.pos, boxsize=np.where(self.periodic, self.L, 0.0))
        return cKDTree(self.pos)

    def _ext_energy(self, pos_i):
        """External field energy of a single particle at pos_i."""
        if self.ext is None:
            return 0.0
        p = np.zeros(3)
        p[:self.ndim] = pos_i
        return float(self.ext(p, **self.extkw))

    def _pair_energy(self, i, pos_i, j):
        """Pair energy of particle i at pos_i against the neighbours j."""
        j = j[j != i]
        if j.size == 0:
            return 0.0
        r = np.linalg.norm(minimum_image(pos_i - self.pos[j], self.L, self.periodic), axis=1)
        r = r[r < self.r_cut]
        return float(np.sum(self.u(r, **self.ukw))) if r.size else 0.0

    def _delta_pair_energy(self, i, trial, j):
        """
        Change in pair energy when particle i moves to `trial`. The old and new distances are stacked so the potential is evaluated once instead of twice, which is most of the cost of a move.
        """
        if j.size == 0:
            return 0.0
        pj = self.pos[j]
        d = minimum_image(np.concatenate((self.pos[i] - pj, trial - pj)),
                          self.L, self.periodic)
        r = np.linalg.norm(d, axis=1)
        inside = r < self.r_cut
        # the potential is only ever evaluated inside its range, which keeps the
        # cost down and keeps potentials that are undefined past r_cut safe
        u = np.zeros_like(r)
        u[inside] = self.u(r[inside], **self.ukw)
        return float(u[j.size:].sum() - u[:j.size].sum())

    # --------------------------------------------------------------- energies ------------------------------------------------------------------

    def total_energy(self, chunk=4096):
        r"""
        Total energy of the current configuration, recomputed from scratch.

        .. math::

            E = \frac{1}{2} \sum_{i} \sum_{j \neq i,\, r_{ij} \le r_\mathrm{cut}} u(r_{ij}) + \sum_i u_\mathrm{ext}(\mathbf{r}_i)

        The pair terms are halved because each pair is visited twice (once from each particle).
        The external field is counted once per particle.

        Parameters
        ----------
        chunk : int, optional
            Number of particles whose neighbour lists are held in memory at once. Default is ``4096``.

        Returns
        -------
        float
            Total energy, in the energy units of ``potential``.
        """
        tree = self._tree()
        e_pair = 0.0
        for lo in range(0, self.N, chunk):
            idx = np.arange(lo, min(lo + chunk, self.N))
            nb = tree.query_ball_point(self.pos[idx], self.r_cut, workers=-1)
            for k in range(idx.size):
                e_pair += self._pair_energy(idx[k], self.pos[idx[k]],
                                            np.asarray(nb[k], dtype=int))
        e_ext = sum(self._ext_energy(self.pos[i]) for i in range(self.N))
        return 0.5 * e_pair + e_ext

    def energy_drift(self):
        """
        Difference between the running energy ``self.E`` and a fresh recomputation by :meth:`total_energy`.

        The running energy is updated incrementally by each accepted move, so rounding errors accumulate slowly.
        The drift should stay at round-off level; a growing drift indicates a bug.

        Returns
        -------
        drift : float
            ``self.E`` minus the recomputed energy.

        exact : float
            The recomputed total energy.
        """
        exact = self.total_energy()
        return self.E - exact, exact

    # ------------------------------------------------------------- simulation ----------------------------------------------------------

    def sweep(self, step, chunk=4096):
        """
        One sweep attempts ``N`` single-particle displacements in random order. 
        Each displacement is accepted with the probability given in :class:`MonteCarlo`. 
        Updates the positions of the accepted particles in place, updates the running energy ``self.E``
        and returns the acceptance ratio of this sweep.
                
        Parameters
        ----------
        step : ~numpy.ndarray
            Array of shape (ndim,) giving the half-width of the uniform trial displacement along each axis.

        chunk : int, optional
            Number of particles whose neighbour lists are held in memory at once. 
            Lower it if memory is tight for a very large N. Default is ``4096``.

        Returns
        -------
        acceptance : float
            Fraction of the N trial moves accepted in this sweep.
        """
        skin = self.r_cut + 2.0 * float(np.linalg.norm(step))
        tree = self._tree()
        order = self.rng.permutation(self.N)
        accepted = 0
        for lo in range(0, self.N, chunk):
            idx = order[lo:lo + chunk]
            nb = tree.query_ball_point(self.pos[idx], skin, workers=-1)
            # the random numbers for the whole chunk in two draws
            disp = self.rng.uniform(-1.0, 1.0, (idx.size, self.ndim)) * step
            toss = self.rng.random(idx.size)
            for k in range(idx.size):
                i = int(idx[k])
                j = np.asarray(nb[k], dtype=int)
                j = j[j != i]
                trial = wrap_coordinates(self.pos[i] + disp[k], self.L, self.periodic)
                dE = (self._delta_pair_energy(i, trial, j)
                      + self._ext_energy(trial) - self._ext_energy(self.pos[i]))
                if dE <= 0.0 or toss[k] < np.exp(max(-dE / self.kT, -700.0)):
                    self.pos[i] = trial
                    self.E += dE
                    accepted += 1
        return accepted / self.N

    def run(self, n_sweeps, n_equil=0, delta=1.0, delta_z=None, adapt=True,
            target_acceptance=0.4, stride=0, report_every=500, recenter=True,
            chunk=4096):
        """
        The run has two phases: an optional **equilibration** phase of ``n_equil`` sweeps,
        where the system relaxes from the initial configuration towards equilibrium at temperature ``kT``.
        Its configurations are discarded, and the step size is optionally adapted to reach ``target_acceptance``.

        During the **production** phase, the system is sampled for ``n_sweeps`` sweeps,
        and the energies and, optionally, every ``stride``-th configuration are collected.
        The step size is frozen during this phase and the system fluctuates around equilibrium.
        Only this phase is recorded in ``self.energies`` and ``self.samples``.

        To verify that the system has equilibrated, check that ``self.energies`` shows no systematic drift from the first production sweep on.
        If it does, increase ``n_equil``. With ``adapt=True``, ``self.acceptance`` (which also covers the equilibration sweeps)
        should settle close to ``target_acceptance``. If it does not, increase ``n_equil`` or reduce ``delta``.

        Parameters
        ----------
        n_sweeps : int
            Number of production sweeps, after equilibration.

        n_equil : int, optional
            Number of equilibration sweeps. Their configurations are discarded
            and only these sweeps are allowed to retune the step size. Default is ``0``.

        delta : float, optional
            Trial displacement in units of ``dmean/2``, along x and y, and along z
            when ``delta_z`` is ``None``. Default is ``1.0``.

        delta_z : float, optional
            Separate trial displacement along z, for confined 3D systems where
            the out-of-plane motion should be smaller. Ignored in 2D. Default is ``None``.

        adapt : bool, optional
            Retune ``delta`` during equilibration towards ``target_acceptance``. The
            step size is frozen for the production run, because a step size that
            keeps changing with the configuration would break detailed balance.
            Default is ``True``.

        target_acceptance : float, optional
            Acceptance ratio aimed for while adapting. Default is ``0.4``.

        stride : int, optional
            Store a configuration every ``stride`` production sweeps in
            ``self.samples``. Use a stride of a few correlation times so the samples
            are independent. If ``0``, nothing is stored. Default is ``0``.

        report_every : int, optional
            Print energy and acceptance every this many sweeps. ``0`` silences it. Default is ``500``.

        recenter : bool, optional
            If ``True``, return coordinates centred on the origin, matching the convention of
            :meth:`~tostada.pointprocess.Pointprocess.poisson` and the lattice generators, rather than lying
            in ``[0, L)``. Default is ``True``.

        chunk : int, optional
            Passed to :meth:`sweep`, see its documentation for details. Default is ``4096``.

        Returns
        -------
        pointconfig : :class:`~tostada.PointDistribution.PointDistribution`
            The final configuration.
        """
        step = 0.5 * self.dmean * np.full(self.ndim, float(delta))
        if self.ndim == 3 and delta_z is not None:
            step[2] = 0.5 * self.dmean * float(delta_z)
        self.E = self.total_energy(chunk=chunk)
        self.energies, self.acceptance, self.samples = [], [], []

        for s in range(1, n_equil + n_sweeps + 1):
            acc = self.sweep(step, chunk=chunk)
            self.acceptance.append(acc)
            if s <= n_equil:
                if adapt:
                    step = step * (1.1 if acc > target_acceptance else 0.9)
                    step = np.minimum(step, np.where(self.L > 0, 0.5 * self.L, np.inf))
            else:
                self.energies.append(self.E)
                if stride and np.mod(s - n_equil, stride) == 0:
                    self.samples.append(self.to_distribution(recenter))
            if report_every and np.mod(s, report_every) == 0:
                print('Sweep {s} : E = {e:.6e}, acceptance rate : {a:.1f} %'.format(
                    s=s, e=self.E, a=100 * acc))

        self.step = step
        return self.to_distribution(recenter)

    def to_distribution(self, recenter=True):
        """
        Wrap the current positions as a :class:`~tostada.PointDistribution.PointDistribution`,
        padded to three columns and keeping the ``diameter`` and ``BoxSize`` of ``self.distribution``.

        ``BoxSize[2]`` is replaced by ``1.0`` if it is zero in a 3D configuration whose z-coordinates have a finite spread.
        This is what a confined monolayer built from a flat distribution looks like.
        Without the replacement, :class:`~tostada.PointDistribution.PointDistribution` would divide by ``BoxSize[2]**is_3D`` = ``0``
        while computing its particle density. With it, the returned ``particledensity`` and ``dmean`` are per unit area,
        exactly as in ``BoxSize`` = ``[Lx, Ly, 1]``. Pass your own box to :class:`~tostada.PointDistribution.PointDistribution`
        directly if you want the thickness counted.

        Parameters
        ----------
        recenter : bool, optional
            If ``True``, return coordinates centred on the origin, matching the convention of
            :meth:`~tostada.pointprocess.Pointprocess.poisson` and the lattice generators, rather than lying
            in ``[0, L)``. Only periodic axes are shifted. Default is ``True``.

        Returns
        -------
        :class:`~tostada.PointDistribution.PointDistribution`
            The current configuration, with ``diameter`` and ``BoxSize`` taken from ``self.distribution``
            (``BoxSize[2]`` possibly replaced, see above).
        """
        p = np.zeros((self.N, 3))
        p[:, :self.ndim] = self.pos
        if recenter:
            p[:, :self.ndim] -= np.where(self.periodic, self.L / 2.0, 0.0)
        box = list(self.distribution.BoxSize)
        if self.ndim == 3 and box[2] <= 0 and np.ptp(p[:, 2]) > 0:
            box[2] = 1.0
        return PointDistribution(p, self.distribution.diameter, box)