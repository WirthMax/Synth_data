import numpy as np
from scene import n_sh


class Tape(object):
    def __init__(self, seed, size=201, K=20, n_ch_max = 20):
        self.seed = seed
        self.size = size
        self.K = K
        self.n_ch_max = n_ch_max
        
        # Initialize the generator directly (avoids method naming collision)
        self.rng = np.random.default_rng(seed=self.seed)
        self.draw()

    def draw(self, tile=256, n_cand=1500, Pool = 3, ):
        """Everything random, drawn once, before any parameter is looked at."""
        self.tile = tile
        ### Cytoplasmic
        # boundary harmonics
        self.a = self.rng.standard_normal((n_cand, self.K))
        self.b = self.rng.standard_normal((n_cand, self.K))
        # texture field (sandbox resolution, one plane per pool)
        self.noise = self.rng.standard_normal((Pool, self.size, self.size))
        # texture field at tile resolution -- sliced per patch when rendering tissue markers
        self.noise_tile = self.rng.standard_normal((Pool, tile, tile))
        ### Nuclear
        # independent nuclear dynamics
        self.a2 = self.rng.standard_normal((n_cand, self.K))
        self.b2 = self.rng.standard_normal((n_cand, self.K))
        # per-cell nucleus:cell size ratio
        self.z_nucfrac = self.rng.standard_normal(n_cand)
        # nucleus offset direction
        self.u_offdir = self.rng.random(n_cand)
        # nucleus offset magnitude
        self.u_offmag = self.rng.random(n_cand)
        
        # ### Tissue
        # candidate centres
        self.xy=self.rng.random((n_cand, 2)) * tile
        # priority mark for the hard-core rule
        self.order=self.rng.random(n_cand)
        # support field for the tissue
        self.support=self.rng.random((tile, tile))       
        # per-cell size jitter
        self.z_size=self.rng.standard_normal(n_cand)
        # per-cell orientation
        self.u_orient=self.rng.random(n_cand)
        
        
    def draw3d(self, vol=(128, 128, 128), n_cand=1500, Pool = 3, l_min = 2, L = 4):
        self.vol = tuple(vol)
        self.L = L
        self.l_min = l_min
        self.n_lm = n_sh(L, l_min)
        # Every degree l carries orders m = −l, −l+1, …, +l, which is 2l + 1 functions.
        # cellular harmoics
        self.sh = self.rng.standard_normal((n_cand, self.n_lm))
        # nuclear harmoics
        self.sh2 = self.rng.standard_normal((n_cand, self.n_lm))
        # Noise for 3D case
        self.texture_noise = self.rng.standard_normal((Pool, *self.vol)).astype(np.float32)
        self.gate_noise = self.rng.standard_normal((Pool, *self.vol)).astype(np.float32)
        
    def drawSensor(self, shape=(128, 128, 3)):
        ny, nx, nc = shape
        # photon shot noise
        self.z_shot = self.rng.standard_normal((nc, ny, nx), dtype=np.float32)
        # camera read noise
        self.z_read = self.rng.standard_normal((nc, ny, nx), dtype=np.float32)
        # autofluorescence texture
        self.w_af   = self.rng.standard_normal((nc, ny, nx), dtype=np.float32)
        # flat field texture
        self.w_ill  = self.rng.standard_normal((ny, nx), dtype=np.float32)

        # --- MACSIMA background-subtraction (the staged pipeline subtracts a separately-acquired
        # blank/bleach cycle from each marker). The blank is an INDEPENDENT acquisition of the same
        # autofluorescence, so it needs its own noise realisations; what survives subtraction is the
        # empty-tile floor the inversion model has to recognise. All of it is frozen here, once.
        # shot + read noise of the blank frame (independent of the marker frame's z_shot/z_read)
        self.z_shot_bg = self.rng.standard_normal((nc, ny, nx), dtype=np.float32)
        self.z_read_bg = self.rng.standard_normal((nc, ny, nx), dtype=np.float32)
        # hot / defective pixel draws (thresholded by DET.HOT_RATE in the detector) -- present on the
        # marker frame but not the blank, so they survive subtraction as the heavy upper tail
        self.u_hot     = self.rng.random((nc, ny, nx), dtype=np.float32)
        # per-channel registration offset (direction) of the blank's AF vs the marker's AF, and the
        # per-channel bleach/illumination drift between the two cycles -- these make the AF cancel
        # only imperfectly, the spatially-correlated part of the residual
        self.af_shift   = self.rng.standard_normal((nc, 2)).astype(np.float32)
        self.z_bg_drift = self.rng.standard_normal(nc).astype(np.float32)

    def drawTissueBg(self, shape=(128, 128)):
        """The frozen texture of the tissue background (PanelMarker.tissue_bg): one white field the
        detector low-passes to Detector.TBG_TEX_UM. Drawn from its OWN stream, keyed on the tape seed,
        so adding it leaves every draw on the main stream -- and so every older render -- bit-identical."""
        ny, nx = shape
        self.w_tbg = np.random.default_rng([int(self.seed), 7001]).standard_normal(
            (ny, nx), dtype=np.float32)

    def drawExpr(self, n_cand=1500, n_ch=64):
        """One frozen normal per (candidate cell, channel): the cell-to-cell spread of a marker
        within one type (PanelMarker.cell_cv scales it). From its OWN stream keyed on the tape
        seed, like drawTissueBg, so the main stream -- and every geometry draw -- is untouched."""
        self.z_expr = np.random.default_rng([int(self.seed), 7002]).standard_normal(
            (n_cand, n_ch)).astype(np.float32)

    def drawMatrix(self, shape=(6, 160, 160), n_field=3):
        """White fields for the extracellular matrix textures (flexible_types.sample_background),
        each paired with a gate field for cluster-type textures. Own stream, see drawExpr."""
        rng = np.random.default_rng([int(self.seed), 7003])
        self.matrix_noise = rng.standard_normal((n_field, *shape), dtype=np.float32)
        self.matrix_gate = rng.standard_normal((n_field, *shape), dtype=np.float32)

    def side_rng(self, stream):
        """A v4 side stream for this tape's seed, by name (geometry.rng.SIDE_STREAMS: "materials",
        "rbc", "stain", "brightfield", "prep", ...). The 700x pattern above, with the ids kept in
        one registry so two families can never share a stream. Never touches self.rng: every v4
        draw lives off the main stream, so every legacy render stays bit-identical."""
        from geometry.rng import side_rng
        return side_rng(self.seed, stream)

    def rng_for(self, stream, *key):
        """A generator for one STRUCTURE (a cell, a branch path, a graph element) on a v4 side
        stream: the same key always gives the same draws however many other structures theta
        creates. See geometry.rng."""
        from geometry.rng import rng_for
        return rng_for(self.seed, stream, *key)

    def drawArtifacts(self, shape=(40, 160, 160), n_cand=256, n_mark=64, n_mode=16,
                      n_t=512, n_lm=21):
        """RNG for Fussel and Aggregate"""
        nz, ny, nx = shape
        # Aggregate map: its own support field, later multiplied by the tissue's
        self.art_support3 = self.rng.standard_normal(shape, dtype=np.float32)
        self.art_xy = self.rng.random((n_cand, 2)) * np.array([nx, ny])
        self.art_order = self.rng.random(n_cand)

        # fussel: the centreline. Endpoints live on the frame perimeter, the wobble modes bend
        # the chord between them, and the along-length noise makes the staining patchy.
        self.u_fib_end = self.rng.random((n_cand, 2))
        self.z_fib_lat = self.rng.standard_normal((n_cand, n_mode))
        self.z_fib_ax = self.rng.standard_normal((n_cand, n_mode))

        # shared jitter: width / diameter, brightness, axial position
        self.z_art_size = self.rng.standard_normal(n_cand)
        self.z_art_gain = self.rng.standard_normal(n_cand)
        self.u_art_z = self.rng.random(n_cand)

        # aggregate: SH deformation (a precipitate is lumpy, not spherical) and its channel
        self.art_sh = self.rng.standard_normal((n_cand, n_lm))
        self.u_art_ch = self.rng.random(n_cand)

        # where the fibre STOPS.
        self.u_fib_span = self.rng.random((n_cand, 4))
        
        # 2D map of tissue detachment frozen field
        self.detach_field = self.rng.standard_normal((ny, nx), dtype=np.float32)
        
        
    def drawTissueDir(self, shape=(128, 128, 3), n_cand=1500, n_lm = 21, Pool = 3,
                   n_struct = 4, n_inst = 96):
        nz, ny, nx = shape
        v = self.rng.standard_normal((n_cand, 3))
        # centres, (x,y,z) in voxels
        self.xyz=self.rng.random((n_cand, 3)) * np.array([nx, ny, nz])
        # hard-core priority
        self.order=self.rng.random(n_cand)
        # tissue support field
        self.support3=self.rng.standard_normal(shape, dtype=np.float32)
        # polar / azim / roll
        self.u_orient3=self.rng.random((n_cand, 3))
        # which cell type
        self.u_type=self.rng.random(n_cand)
        self.z_size=self.rng.standard_normal(n_cand)
        self.z_nucfrac=self.rng.standard_normal(n_cand)
        # a DIRECTION needs three numbers -- one scalar normalises to 1.0 and every nucleus
        # then displaces along the same body-frame diagonal
        self.u_offdir=v / np.linalg.norm(v, axis=1, keepdims=True)
        self.u_offmag=self.rng.random(n_cand)
        self.sh=self.rng.standard_normal((n_cand, n_lm))
        self.sh2=self.rng.standard_normal((n_cand, n_lm))
        self.texture_noise=self.rng.standard_normal((Pool, *shape), dtype=np.float32)
        self.gate_noise=self.rng.standard_normal((Pool, *shape), dtype=np.float32)
        
        self.dir_a=self.rng.standard_normal(shape, dtype=np.float32)
        self.dir_b=self.rng.standard_normal(shape, dtype=np.float32)
        self.dir_c=self.rng.standard_normal(shape, dtype=np.float32)
        self.dir_d=self.rng.standard_normal(shape, dtype=np.float32)
        self.dir_e=self.rng.standard_normal(shape, dtype=np.float32)
        
        # Structure seeds as fixed blocks per structure
        self.struct_seed=self.rng.random((n_struct, n_inst, 3))
        # per-structure roughness field. It perturbs the DISTANCE field rather than the pressure,
        # so ROUGH scales it smoothly and the structure's volume still comes out exact.
        self.struct_noise=self.rng.standard_normal((n_struct, *shape), dtype=np.float32)
        # the tissue outline's own noise, smeared along the flow at carve time
        self.carve_noise=self.rng.standard_normal(shape, dtype=np.float32)
        
        
    def drawCycles(self, n_ch, group_sizes=(1, 2, 3), ref_group_size=1, ref_channel=0):
        """Imaging-cycle grouping and per-cycle offsets for AR.Cycle (cycle misregistration).

        The grouping is config + tape, NOT a parameter: `ref_channel` (DAPI, the registration
        reference) and the next ref_group_size-1 channels form cycle 0, which never moves; the
        remaining channels are shuffled and cut into consecutive cycles of 1-3 markers.
        ref_channel MUST be wherever DAPI actually sits: the flexible panels permute the channel
        order per tile, and with the reference pinned to index 0 DAPI was shifted (median 1.2 px)
        in 181 of 187 artifact tiles while its nucleus masks were not. ref_channel=0 is the old
        draw, bit-identical. eps_cycle
        is the per-cycle UNIT offset (the parameter AR.Cycle.SHIFT_PX scales it later), with cycle
        0 pinned to zero. u_edge_mode picks, per tile, whether a shifted cycle shows a black border
        (a crop from the slide edge) or a filled one (an interior crop)."""
        gs = np.asarray(group_sizes)
        cycle_of = np.zeros(n_ch, dtype=np.int64)
        # channels in "reference first" order; for ref_channel=0 this is arange(n_ch), the old stream
        others = [c for c in range(n_ch) if c != ref_channel]
        ordered = np.asarray([ref_channel] + others, dtype=np.int64)
        rest = self.rng.permutation(ordered[ref_group_size:])
        c, i = 1, 0
        while i < rest.size:
            k = int(self.rng.choice(gs))
            cycle_of[rest[i:i + k]] = c
            c += 1
            i += k
        self.cycle_of = cycle_of
        self.n_cycle = c  # cycles including cycle 0
        # one unit offset per cycle; draw the n_ch upper bound so the stream is seed-deterministic
        # regardless of how the groups fell, then slice. Cycle 0 (the reference) is pinned to zero.
        eps = self.rng.standard_normal((n_ch, 2), dtype=np.float32)
        eps[0] = 0.0
        self.eps_cycle = eps[:c]
        # per-tile edge behaviour selector (thresholded against p_black_bars by the caller)
        self.u_edge_mode = float(self.rng.random())

    # Add this method to allow bracket access
    def __getitem__(self, key):
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(f"'{key}' is not a valid attribute of Tape")