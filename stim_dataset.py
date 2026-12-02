import os
# import h5py
import numpy as np
from pathlib import Path
import pickle as pkl
from time import time
import tensorflow as tf
import lgn_model.lgn as lgn_module
from v1_model_utils import cuda_lgn
from v1_model_utils.cache_files import lgn_cache_path
from v1_model_utils.callbacks import printgpu
# from memory_profiler import profile
# from pympler.asizeof import asizeof, asized
# from time import time


def _stateless_seed_pair(seed, salt=0):
    if seed is None:
        return None
    max_int32 = 2**31 - 1
    seed_int = int(seed) % max_int32
    salt_int = int(salt) % max_int32
    return tf.constant([seed_int, (seed_int + salt_int) % max_int32], dtype=tf.int32)


def _fold_in_seed(seed_pair, value):
    return tf.random.experimental.stateless_fold_in(
        seed_pair, tf.cast(value, tf.int32)
    )


# Tags cached grating LGN probabilities with the implementation that made them:
# "lgnv2" is the CUDA op (v1_model_utils.cuda_lgn), so caches the TensorFlow
# path wrote before it are regenerated instead of silently loaded.
GRATING_LGN_VERSION = "lgnv2"
# DriftingGratingLGN's and the LGN generators' choice of LGN implementation.
LGN_BACKENDS = ('grating', 'movie', 'tensorflow')


def _stateless_bernoulli(probabilities, spike_seeds):
    """Spikes [batch, ...]: each sample's float32 stateless uniforms (seed
    spike_seeds[b]) below its float32 probabilities, as the CUDA LGN ops draw them."""
    return tf.map_fn(
        lambda sample: tf.random.stateless_uniform(
            tf.shape(sample[0]), seed=sample[1], dtype=tf.float32) < sample[0],
        (probabilities, spike_seeds), fn_output_signature=tf.bool, parallel_iterations=1)


### GENERAL FUNCTIONS ###
@tf.function(jit_compile=True)
def movies_concat(movie, pre_delay, post_delay, dtype=tf.float32):
    # add an gray screen period before and after the movie
    z1 = tf.zeros((pre_delay, movie.shape[1], movie.shape[2], movie.shape[3]), dtype=dtype)
    z2 = tf.zeros((post_delay, movie.shape[1], movie.shape[2], movie.shape[3]), dtype=dtype)
    videos = tf.concat((z1, movie, z2), 0)
    return videos

@tf.function(jit_compile=True) # using jit_compile can cause error with input shapes
def make_drifting_grating_stimulus(row_size=80, col_size=120, moving_flag=True, image_duration=100, cpd=0.05,
                                   temporal_f=2, theta=0, phase=0, contrast=1.0, dtype=tf.float32):
    '''
    Create the grating movie with the desired parameters
    :param t_min: start time in seconds
    :param t_max: end time in seconds
    :param cpd: cycles per degree
    :param temporal_f: in Hz
    :param theta: orientation angle
    :return: Movie object of grating with desired parameters
    '''
    #  Franz's code will accept something larger than 101 x 101 because of the
    #  kernel size.
    # row_size = row_size*2 # somehow, Franz's code only accept larger size; thus, i did the mulitplication
    # col_size = col_size*2
    frame_rate = tf.constant(1000, dtype=dtype)  # Hz
    # t_min = 0
    # t_max = tf.cast(image_duration, tf.float32) / 1000
    image_duration_f = tf.cast(image_duration, dtype=dtype)
    pi = tf.constant(np.pi, dtype=dtype)

    # assert contrast <= 1, "Contrast must be <= 1"
    # assert contrast > 0, "Contrast must be > 0"
    # tf.debugging.assert_less_equal(contrast, 1.0, message="Contrast must be <= 1")
    # tf.debugging.assert_greater(contrast, 0.0, message="Contrast must be > 0")

    # physical_spacing = 1. / (float(cpd) * 10)    #To make sure no aliasing occurs
    # 1 degree per pixel; LGN x/y are in pixel coords [0, size-1], so avoid linspace endpoint overshoot.
    # If you ever set physical_spacing != 1, you’ll need to rescale LGN x,y or change the stimulus grid size to keep alignment.
    # Otherwise, the movie shape and LGN coordinates will no longer match.
    physical_spacing = 1.0 # 1 degree, fixed for now. tf version lgn model need this to keep true cpd;
    # row_range = tf.cast(tf.linspace(0.0, row_size, tf.cast(row_size / physical_spacing, tf.int32)), dtype=dtype)
    # col_range = tf.cast(tf.linspace(0.0, col_size, tf.cast(col_size / physical_spacing, tf.int32)), dtype=dtype)
    row_range = tf.cast(tf.range(0.0, tf.cast(row_size, dtype=tf.int32), delta=int(physical_spacing)), dtype=dtype)
    col_range = tf.cast(tf.range(0.0, tf.cast(col_size, dtype=tf.int32), delta=int(physical_spacing)), dtype=dtype)
    # number_frames_needed = int(round(frame_rate * t_max))
    # number_frames_needed = tf.cast(tf.math.round(frame_rate * t_max), tf.int32)
    # time_range = tf.cast(tf.linspace(0.0, t_max, number_frames_needed), dtype=dtype)
    number_frames_needed = tf.cast(tf.math.round(image_duration_f), tf.int32)
    time_range = tf.cast(tf.range(number_frames_needed), dtype=dtype) / frame_rate

    tt, yy, xx = tf.meshgrid(time_range, row_range, col_range, indexing='ij')

    # theta_rad = tf.constant(np.pi * (180 - theta) / 180.0, dtype=dtype) #Add negative here to match brain observatory angles!
    # phase_rad = tf.constant(np.pi * (180 - phase) / 180.0, dtype=dtype)
    theta_rad = pi * (180 - theta) / 180  # Convert to radians
    phase_rad = pi * (180 - phase) / 180  # Convert to radians

    xy = xx * tf.cos(theta_rad) + yy * tf.sin(theta_rad)
    data = contrast * tf.sin(2 * pi * (cpd * xy + temporal_f * tt) + phase_rad)

    if moving_flag: # decide whether the gratings drift or they are static
        return data
    else:
        return tf.tile(data[0][tf.newaxis, ...], (image_duration, 1, 1))


@tf.function(jit_compile=True)
def drifting_grating_movies(theta, phase, duration, pre_delay, post_delay, row_size, col_size,
                            cpd, temporal_f, contrast, dtype=tf.float32):
    """Movies [batch, pre_delay + duration + post_delay, row_size, col_size], in
    `dtype`, of the gratings make_drifting_grating_stimulus draws (theta, phase
    [batch], in degrees), gray before and after.

    The phase 2 pi temporal_f t grows with t, so a float32 sine of the whole
    argument is off by about 1e-7, enough to move the LGN probabilities by
    2e-7. The spatial and temporal angles are split (sin(a + b) = sin a cos b +
    cos a sin b) and evaluated in float64, then rounded once to `dtype`; XLA
    fuses the products into one pass, so only the `dtype` movie is ever stored.
    """
    theta_rad = np.pi * (180 - theta) / 180
    phase_rad = np.pi * (180 - phase) / 180
    rows = tf.range(row_size, dtype=tf.float64)
    cols = tf.range(col_size, dtype=tf.float64)
    xy = (cols[None, None, :] * tf.cos(theta_rad)[:, None, None]
          + rows[None, :, None] * tf.sin(theta_rad)[:, None, None])
    space = 2 * np.pi * cpd * xy  # [batch, rows, cols]
    drift = (2 * np.pi * temporal_f * tf.range(duration, dtype=tf.float64)[None, :] / 1000
             + phase_rad[:, None])  # [batch, duration]
    movie = contrast * (tf.sin(space)[:, None] * tf.cos(drift)[:, :, None, None]
                        + tf.cos(space)[:, None] * tf.sin(drift)[:, :, None, None])
    return tf.pad(tf.cast(movie, dtype), ((0, 0), (pre_delay, post_delay), (0, 0), (0, 0)))


def _grating_sample_seeds(base_seed, sample_index):
    """Orientation, phase and spike seeds of one sample of a seeded grating stream."""
    sample_seed = _fold_in_seed(base_seed, sample_index)
    return tuple(_fold_in_seed(sample_seed, part) for part in range(3))


def _random_angle(seed, dtype):
    """An angle in [0, 360) degrees; stateless when seeded."""
    if seed is None:
        return tf.random.uniform(shape=(), minval=0, maxval=360, dtype=dtype)
    return tf.random.stateless_uniform(
        shape=(), seed=seed, minval=0, maxval=360, dtype=dtype
    )


class DriftingGratingLGN:
    """LGN response to a drifting grating: movie, spatial and temporal filters, spikes.

    One definition of a sample, shared by the host generator
    (``generate_drifting_grating_tuning``) and by training, which runs
    ``batch_spikes`` on every replica's own GPU. Built under a distribution
    strategy's scope, the LGN filters are replica-local, so no replica reads
    another GPU's copy.

    ``lgn_backend`` (one of ``LGN_BACKENDS``):
        'grating': the CUDA op of the exact grating factorization
            (cuda_lgn.GratingLGNKernel), else the movie op, else TensorFlow.
        'movie': the grating movie through the general CUDA movie op
            (lgn_model.lgn.LGN.firing_rates), else TensorFlow.
        'tensorflow': the movie through spatial_response and
            firing_rates_from_spatial, in `dtype`.
    The 'movie' backend's grating movies are in `dtype`: float16 under mixed
    precision halves them but rounds the stimulus to about 5e-4, which moves
    the probabilities by up to 2e-6 (a float32 movie: 2e-8; the float16
    TensorFlow path: 3e-4).
    All paths return float32 probabilities and draw the Bernoulli
    uniforms in float32 whatever `dtype` is: float16 uniforms have 1024 levels
    and bias the spike rate upwards. They return seeded spikes straight from
    the op; with ``return_probabilities`` the op returns the probabilities and
    TensorFlow compares them with the same float32 uniforms (the same spikes).
    """

    def __init__(self, seq_len, pre_delay, post_delay, n_input=17400,
                 data_dir='GLIF_network_nll', temporal_f=2, cpd=0.04, contrast=0.8,
                 row_size=80, col_size=120, rotation='ccw', billeh_phase=False,
                 bmtk_compat=True, dtype=tf.float32, lgn_backend='grating',
                 return_probabilities=False):
        if lgn_backend not in LGN_BACKENDS:
            raise ValueError(f"lgn_backend must be one of {LGN_BACKENDS}, got {lgn_backend!r}")
        self.lgn = lgn_module.LGN(row_size=row_size, col_size=col_size, n_input=n_input,
                                  dtype=dtype, data_dir=data_dir)
        self.seq_len = seq_len
        self.pre_delay = pre_delay
        self.post_delay = post_delay
        # seq_len = pre_delay + duration + post_delay
        self.duration = seq_len - pre_delay - post_delay
        self.n_input = n_input
        self.temporal_f = temporal_f
        self.cpd = cpd
        self.contrast = contrast
        self.row_size = row_size
        self.col_size = col_size
        self.rotation = rotation
        self.billeh_phase = billeh_phase
        self.bmtk_compat = bmtk_compat
        self.dtype = dtype
        self.return_probabilities = return_probabilities
        self.kernel = None
        if lgn_backend == 'grating' and cuda_lgn.available(cuda_lgn.GRATING):
            self.kernel = cuda_lgn.GratingLGNKernel(
                self.lgn.host_constants, seq_len=seq_len, pre_delay=pre_delay,
                post_delay=post_delay, temporal_f=temporal_f, cpd=cpd, contrast=contrast,
                rows=row_size, cols=col_size, theta_sign=1 if rotation == "cw" else -1,
                theta_offset=180 if billeh_phase else 0, bmtk_compat=bmtk_compat)
        self.use_movie_op = (self.kernel is None and lgn_backend != 'tensorflow'
                             and self.lgn.movie_kernel(bmtk_compat) is not None)
        self.backend = ('grating' if self.kernel is not None
                        else 'movie' if self.use_movie_op else 'tensorflow')
        self.uniform_dtype = tf.float32

    def _as_batch(self, theta, phase):
        """One grating's orientation and phase as the CUDA op's batch of one."""
        return tuple(tf.reshape(tf.cast(value, self.dtype), (1,)) for value in (theta, phase))

    def movie(self, theta, phase, dtype):
        """The grating movie [seq_len, row_size, col_size, 1], gray before and after."""
        mov_theta = theta if self.rotation == "cw" else -theta  # flip the sign for ccw
        if self.billeh_phase:
            mov_theta += 180
        # Ensure theta is a Tensor to avoid tf.function retracing on Python scalars.
        mov_theta = tf.cast(mov_theta, dtype)
        movie = make_drifting_grating_stimulus(
            row_size=self.row_size, col_size=self.col_size, moving_flag=True,
            image_duration=self.duration, cpd=self.cpd, temporal_f=self.temporal_f,
            theta=mov_theta, phase=tf.cast(phase, dtype), contrast=self.contrast, dtype=dtype)
        return movies_concat(tf.expand_dims(movie, axis=-1), self.pre_delay, self.post_delay,
                             dtype=dtype)

    def _batch_movie(self, theta, phase):
        """The movies [batch, seq_len, row_size, col_size] of a batch of gratings in
        `dtype`: the same frames as `movie`, rounded once from float64."""
        mov_theta = tf.cast(theta, tf.float64) * (1 if self.rotation == "cw" else -1)
        if self.billeh_phase:
            mov_theta += 180
        return drifting_grating_movies(
            mov_theta, tf.cast(phase, tf.float64), self.duration, self.pre_delay,
            self.post_delay, self.row_size, self.col_size, self.cpd, self.temporal_f,
            self.contrast, self.dtype)

    def firing_rates(self, theta, phase):
        """LGN firing rates in Hz, [seq_len, n_input], for one grating."""
        if self.kernel is not None:
            rates = self.kernel.probabilities(*self._as_batch(theta, phase), rates=True)
            return tf.cast(rates[0], self.dtype)
        if self.use_movie_op:
            return tf.cast(self.lgn.firing_rates(self._batch_movie(*self._as_batch(theta, phase)),
                                                 self.bmtk_compat)[0], self.dtype)
        spatial = self.lgn.spatial_response(self.movie(theta, phase, self.dtype), self.bmtk_compat)
        return self.lgn.firing_rates_from_spatial(*spatial)

    def _probabilities(self, theta, phase):
        """float32 spike probabilities [batch, seq_len, n_input] from a CUDA op."""
        if self.kernel is not None:
            return self.kernel.probabilities(theta, phase)
        return self.lgn.firing_rates(self._batch_movie(theta, phase), self.bmtk_compat,
                                     output='probabilities')

    def _cuda_spikes(self, theta, phase, spike_seeds):
        """Seeded spikes [batch, seq_len, n_input] from a CUDA op."""
        if self.return_probabilities:
            return _stateless_bernoulli(self._probabilities(theta, phase), spike_seeds)
        if self.kernel is not None:
            return self.kernel.spikes(theta, phase, spike_seeds, self.uniform_dtype)
        batch = theta.shape[0]
        if batch is None:  # only known at run time: one movie for the whole batch
            return self.lgn.firing_rates(self._batch_movie(theta, phase), self.bmtk_compat,
                                         output='spikes', spike_seeds=spike_seeds)
        # One chunk of movie at a time (MovieLGNKernel.spikes), not the whole batch's.
        return self.lgn.movie_kernel(self.bmtk_compat).spikes(
            lambda begin, end: self._batch_movie(theta[begin:end], phase[begin:end]),
            spike_seeds, batch=batch)

    def spikes(self, theta, phase, spike_seed=None, current_input=False):
        """LGN spikes (or the scaled spike probability for current input)."""
        if self.backend != 'tensorflow':
            theta, phase = self._as_batch(theta, phase)
            if spike_seed is not None and not current_input:
                return self._cuda_spikes(theta, phase, tf.reshape(spike_seed, (1, 2)))[0]
            probability = self._probabilities(theta, phase)[0]
            if current_input:
                return tf.cast(probability * 1.3, self.dtype)
            return tf.random.uniform(tf.shape(probability), dtype=self.uniform_dtype) < probability
        probability = self._tensorflow_probabilities(theta, phase)
        if current_input:
            return tf.cast(probability * 1.3, self.dtype)
        if spike_seed is None:
            uniform = tf.random.uniform(tf.shape(probability), dtype=self.uniform_dtype)
        else:
            uniform = tf.random.stateless_uniform(
                tf.shape(probability), seed=spike_seed, dtype=self.uniform_dtype
            )
        return uniform < probability

    def _tensorflow_probabilities(self, theta, phase):
        """FP32 spike probabilities for a 1 ms bin, after filtering in `dtype`."""
        rates = tf.cast(self.firing_rates(theta, phase), tf.float32)
        return -tf.math.expm1(-rates / 1000.0)

    def batch_probabilities(self, theta, phase):
        """Float32 spike probabilities [batch, seq_len, n_input] of gratings."""
        if self.backend != 'tensorflow':
            return self._probabilities(theta[:, 0], phase)
        return tf.map_fn(
            lambda sample: self._tensorflow_probabilities(*sample),
            (theta[:, 0], phase),
            fn_output_signature=tf.TensorSpec((self.seq_len, self.n_input), tf.float32),
            parallel_iterations=1,
        )

    def batch_spikes(self, theta, phase, spike_seeds):
        """Spikes [batch, seq_len, n_input] for a batch of seeded gratings.

        The CUDA ops compare each sample's float32 stateless uniforms with its
        probabilities in registers. Without them, one sample at a time, so the
        filtering intermediates - about 0.5 GB per sample in float16 - never
        exist for the whole batch at once.
        """
        if self.backend != 'tensorflow':
            return self._cuda_spikes(theta[:, 0], phase, spike_seeds)
        return tf.map_fn(
            lambda sample: self.spikes(*sample),
            (theta[:, 0], phase, spike_seeds),
            fn_output_signature=tf.TensorSpec((self.seq_len, self.n_input), tf.bool),
            parallel_iterations=1,
        )


class ContinuousDriftingGratingLGN:
    """Spike probabilities of one drifting grating shown from t = 0, window by window.

    The LGN rate at ms t depends only on the frames t - memory .. t, the
    support of its temporal kernels. A window [start, start + n_steps) is
    therefore filtered over the frames from max(0, start - memory), and only
    its own rows are returned. Before t = 0 the filters see the gray screen
    their causal padding stands for, so the grating switches on at t = 0 and
    consecutive windows join exactly, with no filter state carried between them.

    ``phase`` (degrees) is the phase at t = 0; the drift advances the
    ``DriftingGratingLGN`` phase by -360 temporal_f t / 1000 degrees.
    Other keyword arguments go to ``DriftingGratingLGN``.
    """

    def __init__(self, orientation=0.0, phase=0.0, **grating_kwargs):
        self.orientation, self.phase = orientation, phase
        self._grating_kwargs = grating_kwargs
        self._gratings = {}
        kernels = self._grating(1).lgn.host_constants
        self.memory = max(len(kernels["dom_temporal_kernels"]),
                          len(kernels["non_dom_temporal_kernels"])) - 1

    def _grating(self, length):
        """The ``DriftingGratingLGN`` of `length` ms, its onset at its first frame."""
        if length not in self._gratings:
            self._gratings[length] = DriftingGratingLGN(length, 0, 0, **self._grating_kwargs)
        return self._gratings[length]

    def probabilities(self, start, n_steps):
        """Float32 spike probabilities [n_steps, n_input] of the ms [start, start + n_steps)."""
        history = min(start, self.memory)
        grating = self._grating(history + n_steps)
        first_frame = start - history
        # Reduced in float64, so the phase keeps its precision over long recordings.
        phase = (self.phase - 360 * grating.temporal_f * first_frame / 1000) % 360
        theta, phase = (tf.constant([value], grating.dtype) for value in (self.orientation, phase))
        return grating.batch_probabilities(theta[:, None], phase)[0, history:]


def generate_drifting_grating_parameters(seed, dtype=tf.float32):
    """The seeded random stream of ``generate_drifting_grating_tuning``, minus the LGN.

    Yields each sample's orientation [1], phase and spike seed [2], derived
    exactly as the generator derives them, so ``DriftingGratingLGN.batch_spikes``
    reproduces the generator's samples wherever it runs (stateless random ops
    give the same values on the host and on the GPU). Pure stateless ops, so
    the whole stream runs inside tf.data with no Python generator.
    """
    if seed is None:
        raise ValueError("the grating parameter stream requires a seed")
    base_seed = _stateless_seed_pair(seed, salt=1001)

    def sample(index):
        orientation_seed, phase_seed, spike_seed = _grating_sample_seeds(base_seed, index)
        return (tf.reshape(_random_angle(orientation_seed, dtype), (1,)),
                _random_angle(phase_seed, dtype), spike_seed)

    data_options = tf.data.Options()
    data_options.deterministic = True
    return (tf.data.Dataset.range(np.iinfo(np.int64).max)
            .map(sample, num_parallel_calls=tf.data.AUTOTUNE)
            .with_options(data_options))


def stratify_angles(orientation):
    """Spread a batch of uniform [0, 360) angles one per equal-width bin.

    Each draw becomes the jitter inside its own bin of width 360 / batch, so
    every batch covers the circle evenly while the angles stay continuous.
    Computed in float32: 360 * batch overflows float16.
    """
    n_bins = tf.shape(orientation)[0]
    bins = tf.cast(tf.range(n_bins), tf.float32)[:, tf.newaxis]
    stratified = (tf.cast(orientation, tf.float32) + 360.0 * bins) / tf.cast(n_bins, tf.float32)
    return tf.cast(stratified, orientation.dtype)


def generate_drifting_grating_tuning(orientation=None, temporal_f=2, cpd=0.04, contrast=0.8,
                                     row_size=80, col_size=120,
                                     seq_len=600, pre_delay=50, post_delay=50,
                                     current_input=False, regular=False, n_input=17400, dt=1,
                                     data_dir='GLIF_network_nll',
                                     bmtk_compat=True, return_firing_rates=False, rotation='ccw', billeh_phase=False,
                                     dtype=tf.float32, seed=None, lgn_backend='grating'):
    """ make a drifting gratings stimulus for FR and OSI tuning.

    If `seed` is provided, orientation/phase/spike sampling is stateless and reproducible.
    """
    grating = DriftingGratingLGN(
        seq_len, pre_delay, post_delay, n_input=n_input, data_dir=data_dir,
        temporal_f=temporal_f, cpd=cpd, contrast=contrast, row_size=row_size,
        col_size=col_size, rotation=rotation, billeh_phase=billeh_phase,
        bmtk_compat=bmtk_compat, dtype=dtype, lgn_backend=lgn_backend)
    duration = grating.duration
    base_seed = _stateless_seed_pair(seed, salt=1001)

    def _g():
        if regular:
            theta = -45  # to make the first one 0
        sample_idx = 0
        while True:
            orientation_seed = phase_seed = spike_seed = None
            if base_seed is not None:
                orientation_seed, phase_seed, spike_seed = _grating_sample_seeds(
                    base_seed, sample_idx
                )
            if orientation is None:
                if regular:
                    theta = (theta + 45) % 360
                else:
                    theta = _random_angle(orientation_seed, dtype)
            else:
                theta = orientation
            phase = _random_angle(phase_seed, dtype)
            if return_firing_rates:
                yield grating.firing_rates(theta, phase)
            else:
                _z = grating.spikes(theta, phase, spike_seed, current_input)
                yield _z, tf.constant(theta, dtype=dtype, shape=(1,)), tf.constant(contrast, dtype=dtype, shape=(1,)), tf.constant(duration, dtype=dtype, shape=(1,))
            sample_idx += 1

    if return_firing_rates:
        output_dtypes = (dtype)
        output_shapes = (tf.TensorShape((seq_len, n_input)))
        data_set = tf.data.Dataset.from_generator(_g, output_dtypes, output_shapes=output_shapes)
        # Create the dataset using optimized map and prefetch calls
        data_set = data_set.map(lambda _a: (tf.cast(_a, dtype)), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        if current_input:
            data_dtype = dtype
        else:
            data_dtype = tf.bool

        output_dtypes = (data_dtype, dtype, dtype, dtype)
        # when using generator for dataset, it should not contain the batch dim
        output_shapes = (tf.TensorShape((seq_len, n_input)), tf.TensorShape((1)), tf.TensorShape((1)), tf.TensorShape((1)))
        data_set = tf.data.Dataset.from_generator(_g, output_dtypes, output_shapes=output_shapes).map(lambda _a, _b, _c, _d:
                    (tf.cast(_a, data_dtype), tf.cast(_b, dtype), tf.cast(_c, dtype), tf.cast(_d, dtype)), num_parallel_calls=tf.data.AUTOTUNE)

    data_options = tf.data.Options()
    data_options.deterministic = True
    data_set = data_set.with_options(data_options)

    return data_set


def _lgn_output(lgn, movie, bmtk_compat, return_firing_rates, current_input, spike_seed,
                lgn_backend):
    """One movie's [seq_len, n_input] LGN rates, scaled probability (current
    input) or spikes, through LGN.firing_rates: float32 probabilities and
    uniforms, from the CUDA movie op unless `lgn_backend` is 'tensorflow'."""
    if lgn_backend not in LGN_BACKENDS:
        raise ValueError(f"lgn_backend must be one of {LGN_BACKENDS}, got {lgn_backend!r}")
    use_cuda = lgn_backend != 'tensorflow'
    if return_firing_rates:
        return lgn.firing_rates(movie, bmtk_compat, use_cuda=use_cuda)
    if current_input:
        return lgn.firing_rates(movie, bmtk_compat, output='probabilities', use_cuda=use_cuda) * 1.3
    if spike_seed is None:  # unseeded: a fresh stateful seed per sample
        spike_seed = tf.random.uniform((2,), maxval=np.iinfo(np.int32).max, dtype=tf.int32)
    return lgn.firing_rates(movie, bmtk_compat, output='spikes', spike_seeds=spike_seed,
                            use_cuda=use_cuda)


### GRAY SCREEN STIMULUS GENERATION ###
def generate_gray_screen_stimulus(seq_len=600, row_size=80, col_size=120,
                                  current_input=False, n_input=17400, dt=1,
                                  data_dir='GLIF_network_nll',
                                  bmtk_compat=True, return_firing_rates=False,
                                  dtype=tf.float32, seed=None, lgn_backend='grating'):
    """
    Generate gray screen (spontaneous activity) stimulus for LGN.

    This function creates LGN firing rates corresponding to a gray screen with no visual stimulus,
    representing spontaneous activity.

    Args:
        seq_len: Total sequence length in milliseconds
        row_size: Height of the visual field
        col_size: Width of the visual field
        current_input: If True, return scaled probabilities instead of spike samples
        n_input: Number of LGN neurons
        dt: Time step in milliseconds
        data_dir: Directory containing LGN model data
        bmtk_compat: Use BMTK-compatible LGN model
        return_firing_rates: If True, return firing rates instead of spike samples
        dtype: TensorFlow data type
        seed: Optional integer seed for reproducible stateless spike sampling
        lgn_backend: one of LGN_BACKENDS; 'tensorflow' skips the CUDA movie op

    Returns:
        TensorFlow dataset yielding gray screen LGN activity
    """
    lgn = lgn_module.LGN(row_size=row_size, col_size=col_size, n_input=n_input, dtype=dtype, data_dir=data_dir)
    base_seed = _stateless_seed_pair(seed, salt=2001)

    def _g():
        sample_idx = 0
        while True:
            spike_seed = None
            if base_seed is not None:
                sample_seed = _fold_in_seed(base_seed, sample_idx)
                spike_seed = _fold_in_seed(sample_seed, 0)

            # A gray screen (all zeros)
            gray_screen = tf.zeros((seq_len, row_size, col_size, 1), dtype=dtype)
            yield _lgn_output(lgn, gray_screen, bmtk_compat, return_firing_rates,
                              current_input, spike_seed, lgn_backend)
            sample_idx += 1

    if return_firing_rates:
        output_dtypes = (dtype)
        output_shapes = (tf.TensorShape((seq_len, n_input)))
        data_set = tf.data.Dataset.from_generator(
            _g, output_dtypes, output_shapes=output_shapes
        ).map(lambda _a: tf.cast(_a, dtype), num_parallel_calls=tf.data.AUTOTUNE)
    else:
        if current_input:
            data_dtype = dtype
        else:
            data_dtype = tf.bool

        output_dtypes = (data_dtype)
        output_shapes = (tf.TensorShape((seq_len, n_input)))
        data_set = tf.data.Dataset.from_generator(
            _g, output_dtypes, output_shapes=output_shapes
        ).map(lambda _a: tf.cast(_a, data_dtype), num_parallel_calls=tf.data.AUTOTUNE)

    data_options = tf.data.Options()
    data_options.deterministic = True
    data_set = data_set.with_options(data_options)

    return data_set


def load_or_compute_spontaneous_lgn_probabilities(
    seq_len=600,
    n_input=17400,
    data_dir='GLIF_network_nll',
    bmtk_compat=True,
    seed=None,
    output_dtype=tf.float32,
    lgn_backend='grating',
):
    """Load cached gray-screen LGN spike probabilities or compute and cache them."""
    cache_dir = os.path.join(data_dir, "tf_data")
    cache_file = lgn_cache_path(
        data_dir,
        f"spontaneous_lgn_probabilities_n_input_{n_input}_seqlen_{seq_len}.pkl",
    )

    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            probs = pkl.load(f)
        print("Loaded cached spontaneous LGN firing rates.")
    else:
        rates = next(
            iter(
                generate_gray_screen_stimulus(
                    seq_len=seq_len,
                    n_input=n_input,
                    return_firing_rates=True,
                    data_dir=data_dir,
                    bmtk_compat=bmtk_compat,
                    dtype=tf.float32,
                    seed=seed,
                    lgn_backend=lgn_backend,
                )
            )
        )
        probs = -tf.math.expm1(-tf.cast(rates, tf.float32) / 1000.0)
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_file, "wb") as f:
            pkl.dump(probs.numpy().astype(np.float32), f)
        print("Computed and cached spontaneous LGN firing rates.")

    probs = tf.convert_to_tensor(probs)
    return tf.cast(probs, output_dtype)


def load_or_compute_osi_dsi_lgn_probabilities(
    seq_len=600,
    spont_duration=2000,
    evoked_duration=2000,
    pre_delay=None,
    post_delay=None,
    n_input=17400,
    data_dir='GLIF_network_nll',
    rotation='ccw',
    seed=None,
    output_dtype=tf.float32,
    angles=None,
    strategy=None,
    bmtk_compat=True,
    current_input=False,
    cache_prefix="osi_dsi_lgn_probabilities",
    lgn_backend='grating',
):
    """Load cached OSI/DSI LGN spike probabilities or compute and cache them.

    Returns {angle: array [osi_seq_len, n_input]} of ``output_dtype``, on the host:
    the eight angles take 2 GiB at 4000 ms, so each slice goes to the GPU only
    when it is simulated.
    """
    if angles is None:
        angles = np.arange(0, 360, 45)

    cache_dir = os.path.join(data_dir, "tf_data")
    seq_len = int(seq_len)
    if pre_delay is None:
        stim_duration = int(spont_duration) + int(evoked_duration)
        osi_seq_len = int(np.ceil(stim_duration / seq_len)) * seq_len
        pre_delay = int(spont_duration)
        post_delay = osi_seq_len - stim_duration
    else:
        osi_seq_len = seq_len
        pre_delay = int(pre_delay)
        post_delay = int(post_delay or 0)
    angle_key = "-".join(str(int(angle)) for angle in angles)
    current_key = "current" if current_input else "spikes"
    cache_file = lgn_cache_path(
        data_dir,
        f"{cache_prefix}_{GRATING_LGN_VERSION}_n_input_{n_input}_seqlen_{osi_seq_len}_"
        f"pre_{pre_delay}_post_{post_delay}_rotation_{rotation}_"
        f"seed_{seed}_{current_key}_angles_{angle_key}.pkl",
    )

    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            lgn_firing_probabilities_dict = pkl.load(f)
        print("Loaded cached OSI/DSI LGN firing rates dataset.")
    else:
        print("Creating OSI/DSI dataset...")
        lgn_firing_rates = generate_drifting_grating_tuning(
            seq_len=osi_seq_len,
            pre_delay=pre_delay,
            post_delay=post_delay,
            n_input=n_input,
            data_dir=data_dir,
            regular=True,
            bmtk_compat=bmtk_compat,
            return_firing_rates=True,
            rotation=rotation,
            dtype=tf.float32,
            seed=seed,
            lgn_backend=lgn_backend,
        )

        osi_dsi_data_set = iter(lgn_firing_rates)
        lgn_firing_probabilities_dict = {}
        for angle in angles:
            t0 = time()
            angle_lgn_firing_rates = next(osi_dsi_data_set)
            lgn_prob = -tf.math.expm1(-tf.cast(angle_lgn_firing_rates, tf.float32) / 1000.0)
            lgn_firing_probabilities_dict[int(angle)] = lgn_prob.numpy().astype(np.float32)
            print(f"Angle {angle} done.")
            print(f"    LGN running time: {time() - t0:.2f}s")
            if strategy is not None:
                for gpu_id in range(len(strategy.extended.worker_devices)):
                    printgpu(gpu_id=gpu_id)
            else:
                printgpu(gpu_id=0)


        os.makedirs(cache_dir, exist_ok=True)
        with open(cache_file, "wb") as f:
            pkl.dump(lgn_firing_probabilities_dict, f)
        print("OSI/DSI dataset created and cached successfully!")

    return {
        angle: np.asarray(probs, dtype=tf.as_dtype(output_dtype).as_numpy_dtype)
        for angle, probs in lgn_firing_probabilities_dict.items()
    }


def load_or_compute_protocol_phase_lgn_probabilities(
    seq_len,
    pre_delay,
    post_delay,
    n_input=17400,
    data_dir='GLIF_network_nll',
    rotation='ccw',
    angles=None,
    n_phases=8,
    bmtk_compat=True,
    lgn_backend='grating',
):
    """LGN spike probabilities of the validation gratings, ``n_phases`` per direction.

    Returns {angle: float32 array [n_phases, seq_len, n_input]}, on the host,
    for the phases 360 k / n_phases (k = 0 .. n_phases - 1). The phases are
    fixed, so every validation sees the same stimuli; together they cover
    the 2 Hz drift cycle that one phase per direction would see a single
    part of through the response window. Cached in ``tf_data/lgn_probabilities``.
    """
    if angles is None:
        angles = np.arange(0, 360, 45)
    angle_key = "-".join(str(int(angle)) for angle in angles)
    cache_file = lgn_cache_path(
        data_dir,
        f"protocol_phase_lgn_probabilities_{GRATING_LGN_VERSION}_n_input_{n_input}_"
        f"seqlen_{int(seq_len)}_pre_{int(pre_delay)}_post_{int(post_delay)}_"
        f"rotation_{rotation}_phases_{int(n_phases)}_angles_{angle_key}.pkl",
    )
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            probabilities = pkl.load(f)
        print("Loaded cached validation grating LGN probabilities.")
        return probabilities

    grating = DriftingGratingLGN(
        int(seq_len), int(pre_delay), int(post_delay), n_input=n_input, data_dir=data_dir,
        rotation=rotation, bmtk_compat=bmtk_compat, dtype=tf.float32, lgn_backend=lgn_backend,
    )
    phases = 360.0 * np.arange(n_phases) / n_phases
    probabilities = {}
    for angle in angles:
        t0 = time()
        probabilities[int(angle)] = np.stack([
            (-tf.math.expm1(-grating.firing_rates(float(angle), float(phase)) / 1000.0)).numpy()
            for phase in phases
        ]).astype(np.float32)
        print(f"Validation gratings at {int(angle)} deg: {time() - t0:.2f}s")
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    with open(cache_file, "wb") as f:
        pkl.dump(probabilities, f, protocol=pkl.HIGHEST_PROTOCOL)
    print("Validation grating LGN probabilities created and cached.")
    return probabilities


### NATURAL SCENES STIMULUS GENERATION ###
def load_via_allensdk(cache_dir: Path, experiment_id: int = 501498760) -> np.ndarray:
    """
    Load Brain Observatory natural-scene templates using AllenSDK.

    Args:
        cache_dir: Local AllenSDK cache directory.
        experiment_id: Ophys experiment id used to access the NWB file.

    Returns:
        ndarray with shape [n_scenes, H, W] and raw pixel values in [0, 255].
    """
    try:
        from allensdk.core.brain_observatory_cache import BrainObservatoryCache
    except ImportError as e:
        raise SystemExit(
            "Missing dependency: allensdk\n"
            "Install with: pip install allensdk"
        ) from e

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = cache_dir / "brain_observatory_manifest.json"

    boc = BrainObservatoryCache(manifest_file=str(manifest_file))
    data_set = boc.get_ophys_experiment_data(experiment_id)
    scenes = data_set.get_stimulus_template("natural_scenes")
    scenes = np.asarray(scenes)
    return scenes


def _resize_natural_scenes_to_lgn(scenes, row_size, col_size, dtype=tf.float32):
    """Resize natural scenes to LGN spatial dimensions while preserving [0, 255] scale."""
    scenes = np.asarray(scenes)
    if scenes.ndim != 3:
        raise ValueError(
            f"Expected scenes with shape [n_scenes, H, W], got shape {scenes.shape}."
        )

    scenes_tf = tf.cast(scenes[..., None], dtype=dtype)
    resized = tf.image.resize(
        scenes_tf,
        size=(row_size, col_size),
        method="bilinear",
        antialias=True,
    )
    # resized = tf.clip_by_value(resized, clip_value_min=0.0, clip_value_max=255.0) # if using lanczos5, clipping between [-1, 1] is needed after resizing
    # Normalize to [-1, 1] for LGN model compatibility
    resized = tf.cast(resized, dtype) / 255.0
    resized = resized * 2.0 - 1.0
    resized = tf.clip_by_value(resized, -1.0, 1.0)

    return resized


def generate_natural_scenes_stimulus(
    seq_len=600,
    pre_delay=50,
    post_delay=50,
    row_size=80,
    col_size=120,
    current_input=False,
    n_input=17400,
    data_dir='GLIF_network_nll',
    bmtk_compat=True,
    return_firing_rates=False,
    return_scene_id=False,
    scenes=None,
    cache_dir='.cache',
    experiment_id=501498760,
    dtype=tf.float32,
    seed=None,
    lgn_backend='grating',
):
    """
    Generate LGN responses from random natural scenes in Allen Brain Observatory.

    For each sample, one scene is drawn uniformly at random, resized to LGN
    dimensions, presented for `seq_len - pre_delay - post_delay` milliseconds,
    and padded by gray screens before/after.

    Args:
        seq_len: Total sequence length in milliseconds.
        pre_delay: Gray-screen frames before the scene.
        post_delay: Gray-screen frames after the scene.
        row_size: LGN image height.
        col_size: LGN image width.
        current_input: If True, return scaled probabilities instead of spikes.
        n_input: Number of LGN neurons.
        data_dir: Directory with LGN assets.
        bmtk_compat: Use BMTK-compatible edge normalization in spatial filtering.
        return_firing_rates: If True, return rates in Hz.
        return_scene_id: If True, include the sampled scene index in output.
        scenes: Optional preloaded scenes [n_scenes, H, W]. If None, use AllenSDK.
        cache_dir: AllenSDK cache directory when `scenes is None`.
        experiment_id: Brain Observatory ophys experiment id for scene loading.
        dtype: TensorFlow dtype for floating outputs.
        seed: Optional integer seed for reproducible scene/spike sampling.
        lgn_backend: One of LGN_BACKENDS; 'tensorflow' skips the CUDA movie op.

    Returns:
        tf.data.Dataset yielding:
        - spikes/current/firing_rates with shape [seq_len, n_input]
        - optional scene_id scalar (int32) when `return_scene_id=True`.
    """
    image_duration = seq_len - pre_delay - post_delay
    if image_duration <= 0:
        raise ValueError(
            f"`seq_len` must be larger than `pre_delay + post_delay` "
            f"(got seq_len={seq_len}, pre_delay={pre_delay}, post_delay={post_delay})."
        )

    # check if scenes exists in cache_dir; if so load from there; if not, load via allensdk and save to cache_dir for future use
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    scenes_path = cache_dir / "natural_scenes.npy"
    print(f"Loading natural scenes from {scenes_path}...")
    if scenes_path.exists():
        print("Found cached scenes, loading from disk...")
        scenes = np.load(scenes_path)
    else:
        print("No cached scenes found, loading from AllenSDK...")
        scenes = load_via_allensdk(Path(cache_dir), experiment_id=experiment_id)
        np.save(scenes_path, scenes)

    # resize scenes to LGN dimensions and convert to TensorFlow tensor; keep pixel values in [0, 1] range for LGN model compatibility
    resized_scenes = _resize_natural_scenes_to_lgn(
        scenes, row_size=row_size, col_size=col_size, dtype=dtype
    )
    n_scenes = int(np.asarray(scenes).shape[0])
    if n_scenes <= 0:
        raise ValueError("No natural scenes available to sample from.")

    lgn = lgn_module.LGN(
        row_size=row_size,
        col_size=col_size,
        n_input=n_input,
        dtype=dtype,
        data_dir=data_dir,
    )
    base_seed = _stateless_seed_pair(seed, salt=3001)

    def _g():
        sample_idx = 0
        while True:
            scene_seed = None
            spike_seed = None
            if base_seed is not None:
                sample_seed = _fold_in_seed(base_seed, sample_idx)
                scene_seed = _fold_in_seed(sample_seed, 0)
                spike_seed = _fold_in_seed(sample_seed, 1)

            if scene_seed is None:
                scene_id = tf.random.uniform(
                    shape=(), minval=0, maxval=n_scenes, dtype=tf.int32
                )
            else:
                scene_id = tf.random.stateless_uniform(
                    shape=(), seed=scene_seed, minval=0, maxval=n_scenes, dtype=tf.int32
                )
            img = tf.gather(resized_scenes, scene_id)  # [row, col, 1], values in [0, 255]
            movie = tf.tile(img[None, ...], (image_duration, 1, 1, 1))
            videos = movies_concat(movie, pre_delay=pre_delay, post_delay=post_delay, dtype=dtype)
            out = _lgn_output(lgn, videos, bmtk_compat, return_firing_rates,
                              current_input, spike_seed, lgn_backend)
            if return_firing_rates or current_input:
                out = tf.cast(out, dtype)

            if return_scene_id:
                yield out, scene_id
            else:
                yield out
            sample_idx += 1

    if return_firing_rates:
        output_dtype = dtype
    else:
        output_dtype = dtype if current_input else tf.bool

    if return_scene_id:
        output_signature = (
            tf.TensorSpec(shape=(seq_len, n_input), dtype=output_dtype),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        )
    else:
        output_signature = tf.TensorSpec(shape=(seq_len, n_input), dtype=output_dtype)

    data_set = tf.data.Dataset.from_generator(_g, output_signature=output_signature)
    data_options = tf.data.Options()
    data_options.deterministic = True
    data_set = data_set.with_options(data_options)
    return data_set


# def generate_drifting_grating(orientation=45, intensity=10, im_slice=100, pre_delay=50, post_delay=50,
#                                                          current_input=True, from_lgn=True):
#     mimc_lgn_std, mimc_lgn_mean = 0.02855, 0.02146

#     lgn = lgn_module.LGN()
#     seq_len = pre_delay + im_slice + post_delay

#     def _g():
#         while True:
#             if from_lgn:
#                 tiled_img = make_drifting_grating_stimulus(moving_flag=False, image_duration=im_slice, cpd = 0.05, temporal_f = 2, theta = orientation, phase = None, contrast = 1.0)
#                 # make it in [-intensity, intensity]
#                 tiled_img = (tiled_img[...,None] - .5) * intensity / .5
#             else:
#                 tiled_img = make_drifting_grating_stimulus(row_size=100,col_size=174,moving_flag=False, image_duration=im_slice, cpd = 0.05, temporal_f = 2, theta = orientation, phase = None, contrast = 1.0)
#                 tiled_img = tiled_img[...,None]

#             # add an empty period before a period of real image for continuing classification
#             z1 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (pre_delay, 1, 1, 1))
#             z2 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (post_delay, 1, 1, 1))
#             videos = tf.concat((z1, tiled_img, z2), 0)
#             if from_lgn:
#                 spatial = lgn.spatial_response(videos)
#                 firing_rates = lgn.firing_rates_from_spatial(*spatial)
#             else:
#                 firing_rates = tf.reshape(videos, [-1,17400])
#             # sample rate
#             # assuming dt = 1 ms
#             _p = 1 - tf.exp(-firing_rates / 1000.)
#             # _z = tf.cast(fixed_noise < _p, dtype)
#             if current_input:
#                 _z = _p * 1.3
#                 if not from_lgn:
#                     _z = _z * mimc_lgn_std
#                     _z = (_z - tf.reduce_mean(_z)) / tf.math.reduce_std(_z) * mimc_lgn_std + mimc_lgn_mean
#             else:
#                 _z = tf.cast(tf.random.uniform(tf.shape(_p)) < _p, tf.float32)

#             yield _z

#     output_dtypes = (tf.float32)
#     # when using generator for dataset, it should not contain the batch dim
#     output_shapes = (tf.TensorShape((seq_len, 17400)))
#     data_set = tf.data.Dataset.from_generator(_g, output_dtypes, output_shapes=output_shapes).map(lambda _a:
#                 tf.cast(_a, tf.float32))
#     return data_set

# def load_firing_rates(path='image_outputs'):
#     with open(path, 'rb') as f:
#         d = pkl.load(f)
#     try: # Franz's stuff
#         # inds = [0, 3, 5]
#         # rates = np.stack(list(d.values()))[inds]
#         rates = np.stack(list(d.values()))
#     except:
#         rates = d
#     return rates

# def load_firing_rates_tf(path):
#     with tf.device('/cpu'):
#         np_rates = load_firing_rates(path).astype(np.float32)
#         rates = tf.Variable(np_rates, trainable=False)
#     return rates

# def generate_pair(n_total, p_reappear=.1):
#     first_index = tf.cast(tf.random.uniform(()) * n_total, tf.int32)
#     logits = -tf.one_hot(first_index, n_total) * 1e9
#     second_index = tf.where(
#         tf.random.uniform(()) > p_reappear,
#         tf.cast(tf.random.categorical([logits], 1)[0, 0], tf.int32),
#         first_index)
#     return first_index, second_index

# def remove_first_dim(_x):
#     t_shp = _x.shape
#     tf_shp = tf.shape(_x)
#     shp = []
#     for i in range(len(t_shp)):
#         shp.append(t_shp[i] if t_shp[i] is not None else tf_shp[i])
#     new_shp = [shp[0] * shp[1], *shp[2:]]
#     return tf.reshape(_x, new_shp)

# def switch_time_and_batch(_x):
#     perm = np.arange(len(_x.shape))
#     perm[:2] = perm[:2][::-1]
#     return tf.transpose(_x, perm)

# def generate_data_set_continuing(path='image_outputs', batch_size=1, seq_len=1000, examples_in_epoch=50,
#                                  p_reappear=.1, im_slice=250, delay=500, n_images=8, dtype=tf.float32,
#                                  current_input=True, pre_chunks=4, resp_chunks=1):
#     if path.split('.')[-1] == 'pkl':
#         rates = load_firing_rates_tf(path)
#     elif path.split('.')[-1] == 'h5':
#         f = h5py.File(path, "r")
#         rates = f["rates"][()]
#         f.close()

#     n_chunks = int((im_slice + delay) / 50)
#     n_chunks_img = int(im_slice / 50)
#     t_chunk = int((im_slice + delay) / n_chunks)
#     assert n_chunks * 50 == im_slice + delay
#     fixed_noise = tf.random.uniform(shape=(seq_len, batch_size, rates.shape[-1]))

#     def concat(sub_seq, sub_label):
#         _im = tf.gather(rates, sub_seq)[:, 50:im_slice + delay] # what is the structure of rates? [image index, LGN neuron, 50-ms gray + 100-ms image + 850-ms gray]
#         _pause = tf.tile(rates[0, rates.shape[1] - 50:][None], (batch_size, 1, 1))
#         _seq = tf.concat((_pause, _im), 1)
#         _seq = tf.transpose(_seq, (1, 0, 2))

#         _seq = tf.reshape(_seq, (n_chunks, t_chunk, batch_size, -1)) # what are n_chunks, t_chunk for? t_chunk=50 ms, n_chunks is the pesudo-batch; it would be cut to slices by the second unbatch(); then use the batch(700/5) to cancate and then multiply first two together.
#         _tz = tf.zeros_like(sub_label)
#         _label = tf.stack([_tz] * pre_chunks + [sub_label] * resp_chunks + [_tz] * (n_chunks - pre_chunks - resp_chunks))
#         _img_label = tf.stack([_tz] + [sub_seq] * n_chunks_img + [_tz] * (n_chunks - n_chunks_img - 1))
#         _tz = tf.zeros_like(sub_label, dtype=dtype) + .05
#         _to = tf.ones_like(sub_label, dtype=dtype)
#         _weights = tf.stack([_tz] * pre_chunks + [_to] * resp_chunks + [_tz] * (n_chunks - pre_chunks - resp_chunks)) #?? why not for whole response window but only for the onset 50 ms? the _seq is 50-ms dealy + 100-ms image + 150-ms delay; each trunk is 50 ms
#         return _seq, _label, _img_label, _weights

#     def gen_seq(_):
#         # generate index for getting rate and label (diff or same)
#         a = tf.TensorArray(tf.int32, size=2 * examples_in_epoch + 1)
#         b = tf.TensorArray(tf.int32, size=2 * examples_in_epoch + 1)
#         current_index = tf.cast(tf.random.uniform((batch_size,)) * n_images, tf.int32)

#         a = a.write(0, current_index)
#         b = b.write(0, tf.zeros((batch_size,), tf.int32))

#         for i in tf.range(2 * examples_in_epoch):
#             logits = -tf.one_hot(current_index, n_images) * 1e9

#             change = tf.random.uniform((batch_size,)) > p_reappear
#             new_index = tf.cast(tf.random.categorical(logits, 1)[:, 0], tf.int32)
#             current_index = tf.where(
#                 change,
#                 new_index,
#                 current_index)
#             a = a.write(i + 1, current_index)
#             b = b.write(i + 1, tf.cast(change, tf.int32))
#         sequences = tf.reshape(a.stack()[:-1], (examples_in_epoch * 2, batch_size))
#         change = tf.reshape(b.stack()[:-1], (examples_in_epoch * 2, batch_size))
#         return sequences, change

#     def sample_poisson(_a):
#         # assuming dt = 1 ms
#         _p = 1 - tf.exp(-_a / 1000.)
#         # _z = tf.cast(fixed_noise < _p, dtype)
#         if current_input:
#             _z = _p * 1.3
#         else:
#             _z = tf.cast(tf.random.uniform(tf.shape(_p)) < _p, dtype)
#         return _z

#     def l1(_seq, _l, _i, _w):
#         return sample_poisson(remove_first_dim(_seq)), _l, _i, _w

#     def l2(*_x):
#         return tf.nest.map_structure(switch_time_and_batch, _x)
#     # this batch is just to generate two image pair not the real batch
#     data_set = tf.data.Dataset.from_tensor_slices([0]).map(gen_seq).unbatch().map(concat).unbatch().batch(
#         int(seq_len / 50)).map(l1).map(l2)
#     return data_set

# def generate_VCD_NI_from_path(path, intensity=2, im_slice=100, pre_delay=50, post_delay=150, p_reappear=0.5,
#                               pre_chunks=10, resp_chunks=1, post_chunks=1, current_input=True,
#                               batch_size=2, pairs_in_epoch=781,from_lgn=True):
#     # hard code lgn scale for the case from_lgn=False
#     mimc_lgn_std, mimc_lgn_mean = 0.01254, 0.01140


#     lgn = lgn_module.LGN()
#     seq_len = (pre_delay + im_slice + post_delay)*2
#     chunk_size = 50 # ms
#     n_chunks = int(seq_len / chunk_size)

#     assert n_chunks == 2*(resp_chunks + pre_chunks + post_chunks)

#     f = h5py.File(path, "r")
#     x_train = f["data"][()]
#     f.close()

#     num_imgs = x_train.shape[0]

#     if len(x_train.shape) > 3:
#         x_train = tf.image.rgb_to_grayscale(x_train) / 255
#     else:
#         x_train = x_train[...,None]/255

#     changes = np.random.uniform(size=[batch_size*pairs_in_epoch,2]) > p_reappear
#     for i in range(batch_size):
#         changes[i*pairs_in_epoch,0] = 0 # the first one cannot change

#     img_id_seq = []
#     for i, change in enumerate(changes):
#         if change[0]:
#             new_id = np.random.choice(num_imgs, 1)
#             while new_id == img_id_seq[-1]:
#                 new_id = np.random.choice(num_imgs, 1)
#             img_id_seq.append(new_id)
#         else:
#             if i < 1:
#                 img_id_seq.append(np.random.choice(num_imgs, 1))
#             else:
#                 img_id_seq.append(img_id_seq[-1])

#         if change[1]:
#             new_id = np.random.choice(num_imgs, 1)
#             while new_id == img_id_seq[-1]:
#                 new_id = np.random.choice(num_imgs, 1)
#             img_id_seq.append(new_id)
#         else:
#             if i < 1:
#                 img_id_seq.append(np.random.choice(num_imgs, 1))
#             else:
#                 img_id_seq.append(img_id_seq[-1])

#     img_id_seq = np.array(img_id_seq).reshape(batch_size, -1, 2)
#     changes = changes.reshape(batch_size, -1, 2)
#     # re-arrange for batches
#     temp_ids = []
#     temp_cha = []
#     for i in range(batch_size):
#         temp_ids.append(img_id_seq[i,...])
#         temp_cha.append(changes[i,...])

#     img_id_seq = np.concatenate(temp_ids, axis=1)
#     changes = np.concatenate(temp_cha, axis=1)
#     img_id_seq = img_id_seq.reshape(-1,2)
#     changes = changes.reshape(-1,2)

#     img_id_seq = tf.cast(tf.convert_to_tensor(img_id_seq), tf.float32)
#     changes = tf.cast(tf.convert_to_tensor(changes), tf.float32)

#     def gen_one_video(img_ind):
#         if from_lgn:
#             img = tf.image.resize_with_pad(x_train[tf.cast(img_ind,tf.int32)], 120, 240, method='lanczos5')
#             tiled_img = tf.tile(img[None,...], (im_slice, 1, 1, 1))
#             # make it in [-intensity, intensity]
#             tiled_img = (tiled_img - .5) * intensity / .5
#         else:
#             # to mimic the 17400 dim of LGN output
#             img = tf.image.resize_with_pad(x_train[tf.cast(img_ind,tf.int32)], 100, 174, method='lanczos5')
#             # maintain the images for a while
#             tiled_img = tf.tile(img[None,...], (im_slice, 1, 1, 1))

#         # add an empty period before a period of real image for continuing classification
#         z1 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (pre_delay, 1, 1, 1))
#         z2 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (post_delay, 1, 1, 1))
#         video = tf.concat((z1, tiled_img, z2), 0)
#         return video, img_ind

#     def _g():
#         for change, img_id in zip(changes, img_id_seq):
#             video1, img_id1 = gen_one_video(img_id[0])
#             video2, img_id2 = gen_one_video(img_id[1])

#             videos = tf.concat((video1, video2), 0)
#             if from_lgn:
#                 spatial = lgn.spatial_response(videos)
#                 firing_rates = lgn.firing_rates_from_spatial(*spatial)
#             else:
#                 firing_rates = tf.reshape(videos, [-1,17400])

#             # sample rate
#             # assuming dt = 1 ms
#             _p = 1 - tf.exp(-firing_rates / 1000.)
#             # _z = tf.cast(fixed_noise < _p, dtype)
#             if current_input:
#                 _z = _p * 1.3
#                 if not from_lgn:
#                     _z = _z * mimc_lgn_std
#                     _z = (_z - tf.reduce_mean(_z)) / tf.math.reduce_std(_z) * mimc_lgn_std + mimc_lgn_mean
#             else:
#                 _z = tf.cast(tf.random.uniform(tf.shape(_p)) < _p, tf.float32)

#             ground_truth = tf.cast(change, tf.float32)
#             label = tf.concat([tf.zeros(pre_chunks)] + [ground_truth[0]*tf.ones(resp_chunks)] + [tf.zeros(post_chunks)] +\
#                 [tf.zeros(pre_chunks)] + [ground_truth[1]*tf.ones(resp_chunks)] + [tf.zeros(post_chunks)],axis=0)
#             weight = tf.concat([0.0*tf.ones(pre_chunks)] + [tf.ones(resp_chunks)] + [0.0*tf.ones(post_chunks)] +\
#                                [0.0*tf.ones(pre_chunks)] + [tf.ones(resp_chunks)] + [0.0*tf.ones(post_chunks)], axis=0)
#             # for plotting, label the image when it holds on
#             image_label1 = tf.concat([tf.zeros(int(pre_delay/chunk_size))] + [img_id1*tf.ones(int(im_slice/chunk_size))] + [tf.zeros(int(post_delay/chunk_size))],axis=0)
#             image_label2 = tf.concat([tf.zeros(int(pre_delay/chunk_size))] + [img_id2*tf.ones(int(im_slice/chunk_size))] + [tf.zeros(int(post_delay/chunk_size))],axis=0)
#             image_labels = tf.concat([image_label1,image_label2],axis=0)
#             yield _z, label, image_labels, weight


#     output_dtypes = (tf.float32, tf.int32, tf.int32, tf.float32)
#     # when using generator for dataset, it should not contain the batch dim
#     output_shapes = (tf.TensorShape((seq_len, 17400)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)))
#     data_set = tf.data.Dataset.from_generator(_g, output_dtypes, output_shapes=output_shapes).map(lambda _a, _b, _c, _d:
#                 (tf.cast(_a, tf.float32), tf.cast(_b, tf.int32), tf.cast(_c, tf.int32), tf.cast(_d, tf.float32)))
#     return data_set

# def generate_pure_classification_data_set_from_generator(data_usage=0,intensity=1,im_slice=100, pre_delay=50, post_delay=150,
#                                                          pre_chunks=2, resp_chunks=1, post_chunks=1, current_input=True,
#                                                          dataset='mnist', std=0, path=None, imagenet_img_num=60000, rot90=False,
#                                                          from_lgn=True):
#     # hard code lgn scale for the case from_lgn=False
#     mimc_lgn_std, mimc_lgn_mean = 0.02082, 0.02
#     # data_usage: 0, train; 1, test

#     if dataset.lower() == 'cifar100':
#         all_ds = tf.keras.datasets.cifar100.load_data(label_mode="fine")
#     elif dataset.lower() == 'cifar10':
#         all_ds = tf.keras.datasets.cifar10.load_data()
#     elif dataset.lower() == 'mnist':
#         all_ds = tf.keras.datasets.mnist.load_data()
#     elif dataset.lower() == 'fashion_mnist':
#         all_ds = tf.keras.datasets.fashion_mnist.load_data()
#     elif dataset.lower() == 'imagenet': # for kernel quality and generalization property
#         if path.split('.')[-1] == 'npy':
#             x_train = np.load(path)
#         elif path.split('.')[-1] == 'h5':
#             f = h5py.File(path, "r")
#             x_train = f["data"][()]
#             f.close()

#         drawn_img_ind = np.random.choice(x_train.shape[0],1)
#         drawn_img = x_train[drawn_img_ind,...]
#         purt_imgs = np.tile(drawn_img,(imagenet_img_num,1,1)) + np.random.normal(0,std, (imagenet_img_num,x_train.shape[1],x_train.shape[2]))
#         purt_imgs = np.clip(purt_imgs, 0, 255)
#         all_ds = ((x_train[:imagenet_img_num,...],tf.range(imagenet_img_num, dtype=tf.float32)),(purt_imgs,tf.range(imagenet_img_num, dtype=tf.float32)))

#     if data_usage == 0:
#         images, labels = all_ds[data_usage]
#     else:
#         images, labels = all_ds[data_usage]
#         # choose fixed validation set to minimize the variance
#         # images = images[0:1280] # normally, the batch size is 64
#         # labels = labels[0:1280]

#     if std > 0:
#         images = images + np.random.randn(*images.shape)*std
#         # images = np.clip(images, 0, 255) # clip removes lots of noise
#         images = (images-np.mean(images))/np.std(images) # like pytorch normalize
#         images = (images - images.min()) / (images.max() - images.min()) # [0,1]
#         images = 255 * images # [0,255]

#     # LGN module only can receive gray-scale images with the value in [-intensity,intensity] from black to white
#     if len(images.shape) > 3:
#         images = tf.image.rgb_to_grayscale(images) / 255
#     else:
#         images = images[...,None]/255

#     if rot90:
#         images = tf.image.rot90(images)

#     lgn = lgn_module.LGN()
#     seq_len = pre_delay + im_slice + post_delay
#     chunk_size = 50 # ms
#     n_chunks = int(seq_len / chunk_size)

#     assert n_chunks == resp_chunks + pre_chunks + post_chunks

#     def _g():
#         for ind in range(images.shape[0]):
#             if from_lgn:
#                 # LGN model only receives 120 x 240, the core part only receives an eclipse TODO
#                 img = tf.image.resize_with_pad(images[ind], 120, 240, method='lanczos5')
#                 # maintain the images for a while
#                 tiled_img = tf.tile(img[None,...], (im_slice, 1, 1, 1))
#                 # make it in [-intensity, intensity]
#                 tiled_img = (tiled_img - .5) * intensity / .5
#             else:
#                 # to mimic the 17400 dim of LGN output
#                 img = tf.image.resize_with_pad(images[ind], 100, 174, method='lanczos5')
#                 # maintain the images for a while
#                 tiled_img = tf.tile(img[None,...], (im_slice, 1, 1, 1))

#             # add an empty period before a period of real image for continuing classification
#             z1 = tf.tile(tf.zeros_like(img)[None,...], (pre_delay, 1, 1, 1))
#             z2 = tf.tile(tf.zeros_like(img)[None,...], (post_delay, 1, 1, 1))
#             videos = tf.concat((z1, tiled_img, z2), 0)
#             if from_lgn:
#                 spatial = lgn.spatial_response(videos)
#                 firing_rates = lgn.firing_rates_from_spatial(*spatial)
#             else:
#                 firing_rates = tf.reshape(videos, [-1,17400])
#             # sample rate
#             # assuming dt = 1 ms
#             _p = 1 - tf.exp(-firing_rates / 1000.)
#             # _z = tf.cast(fixed_noise < _p, dtype)
#             if current_input:
#                 _z = _p * 1.3
#                 if not from_lgn:
#                     _z = _z * mimc_lgn_std
#                     _z = (_z - tf.reduce_mean(_z)) / tf.math.reduce_std(_z) * mimc_lgn_std + mimc_lgn_mean
#             else:
#                 _z = tf.cast(tf.random.uniform(tf.shape(_p)) < _p, tf.float32)
#             label = tf.concat([tf.zeros(pre_chunks)] + [labels[ind]*tf.ones(resp_chunks)] + [tf.zeros(post_chunks)],axis=0)
#             weight = tf.concat([0*tf.ones(pre_chunks)] + [tf.ones(resp_chunks)] + [0*tf.ones(post_chunks)],axis=0)
#             # for plotting, label the image when it holds on
#             image_labels = tf.concat([tf.zeros(int(pre_delay/chunk_size))] + [labels[ind]*tf.ones(int(im_slice/chunk_size))] + [tf.zeros(int(post_delay/chunk_size))],axis=0)
#             yield _z, label, image_labels, weight

#     output_dtypes = (tf.float32, tf.int32, tf.int32, tf.float32)
#     # when using generator for dataset, it should not contain the batch dim
#     output_shapes = (tf.TensorShape((seq_len, 17400)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)))
#     data_set = tf.data.Dataset.from_generator(_g, output_dtypes, output_shapes=output_shapes).map(lambda _a, _b, _c, _d:
#                 (tf.cast(_a, tf.float32), tf.cast(_b, tf.int32), tf.cast(_c, tf.int32), tf.cast(_d, tf.float32)))
#     return data_set

# def generate_fine_orientation_discrimination(from_lgn=True, intensity=10, im_slice=100, pre_delay=50, post_delay=50,
#                                                          pre_chunks=3, resp_chunks=1, post_chunks=0, current_input=True):
#     # hard code lgn scale for the case from_lgn=False
#     mimc_lgn_std, mimc_lgn_mean = 0.02855, 0.02146

#     lgn = lgn_module.LGN()
#     seq_len = pre_delay + im_slice + post_delay
#     chunk_size = 50 # ms
#     n_chunks = int(seq_len / chunk_size)

#     assert n_chunks == resp_chunks + pre_chunks + post_chunks

#     def _g():
#         while True:
#             orientation = 45 + tf.math.round(tf.random.uniform(shape=[1],minval=-0.5,maxval=0.5) * 40) / 10 # choose from [43,47] with the precision of 0.1
#             if from_lgn:
#                 tiled_img = make_drifting_grating_stimulus(moving_flag=False, image_duration=im_slice, cpd = 0.05, temporal_f = 2, theta = orientation, phase = None, contrast = 1.0)
#                 # make it in [-intensity, intensity]
#                 tiled_img = (tiled_img[...,None] - .5) * intensity / .5
#             else:
#                 tiled_img = make_drifting_grating_stimulus(row_size=100,col_size=174,moving_flag=False, image_duration=im_slice, cpd = 0.05, temporal_f = 2, theta = orientation, phase = None, contrast = 1.0)
#                 tiled_img = tiled_img[...,None]

#             # add an empty period before a period of real image for continuing classification
#             z1 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (pre_delay, 1, 1, 1))
#             z2 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (post_delay, 1, 1, 1))
#             videos = tf.concat((z1, tiled_img, z2), 0)
#             if from_lgn:
#                 spatial = lgn.spatial_response(videos)
#                 firing_rates = lgn.firing_rates_from_spatial(*spatial)
#             else:
#                 firing_rates = tf.reshape(videos, [-1,17400])
#             # sample rate
#             # assuming dt = 1 ms
#             _p = 1 - tf.exp(-firing_rates / 1000.)
#             # _z = tf.cast(fixed_noise < _p, dtype)
#             if current_input:
#                 _z = _p * 1.3
#                 if not from_lgn:
#                     _z = _z * mimc_lgn_std
#                     _z = (_z - tf.reduce_mean(_z)) / tf.math.reduce_std(_z) * mimc_lgn_std + mimc_lgn_mean
#             else:
#                 _z = tf.cast(tf.random.uniform(tf.shape(_p)) < _p, tf.float32)
#             ground_truth = tf.cast(orientation > 45, tf.float32)
#             label = tf.concat([tf.zeros(pre_chunks)] + [ground_truth*tf.ones(resp_chunks)] + [tf.zeros(post_chunks)],axis=0)
#             weight = tf.concat([0.0*tf.ones(pre_chunks)] + [tf.ones(resp_chunks)] + [0.0*tf.ones(post_chunks)],axis=0)
#             # for plotting, label the image when it holds on
#             image_labels = tf.concat([tf.zeros(int(pre_delay/chunk_size))] + [orientation*tf.ones(int(im_slice/chunk_size))] + [tf.zeros(int(post_delay/chunk_size))],axis=0)
#             yield _z, label, image_labels, weight

#     output_dtypes = (tf.float32, tf.int32, tf.float32, tf.float32)
#     # when using generator for dataset, it should not contain the batch dim
#     output_shapes = (tf.TensorShape((seq_len, 17400)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)))
#     data_set = tf.data.Dataset.from_generator(_g, output_dtypes, output_shapes=output_shapes).map(lambda _a, _b, _c, _d:
#                 (tf.cast(_a, tf.float32), tf.cast(_b, tf.int32), tf.cast(_c, tf.float32), tf.cast(_d, tf.float32)))
#     return data_set

# def generate_VCD_orientation(intensity=2, im_slice=100, pre_delay=50, post_delay=150, p_reappear=0.5, pairs_in_epoch=50,
#                                                         batch_size=2, current_input=True):

#     lgn = lgn_module.LGN()
#     seq_len = (pre_delay + im_slice + post_delay)*2
#     chunk_size = 50 # ms
#     n_chunks = int(seq_len / chunk_size)
#     resp_chunks = 1 # 50 ms response window
#     pre_chunks = 4 # include 50 ms predelay, 100 ms image, 50 ms post delay
#     post_chunks = 1 # 50 ms delay after response

#     assert n_chunks == 2*(resp_chunks + pre_chunks + post_chunks)

#     changes = np.random.uniform(size=[batch_size*pairs_in_epoch,2]) > p_reappear
#     for i in range(batch_size):
#         changes[i*pairs_in_epoch,0] = 0 # the first one cannot change

#     orientations = []
#     for i, change in enumerate(changes):
#         if change[0]:
#             new_ori = 135 + np.round(np.random.uniform(low=-0.5,high=0.5) * 300) / 10
#             while new_ori == orientations[-1]:
#                 # choose from [120,150] with the precision of 0.1
#                 new_ori = 135 + np.round(np.random.uniform(low=-0.5,high=0.5) * 300) / 10
#             orientations.append(new_ori)
#         else:
#             if i < 1:
#                 orientations.append(135 + np.round(np.random.uniform(low=-0.5,high=0.5) * 300) / 10)
#             else:
#                 orientations.append(orientations[-1])

#         if change[1]:
#             new_ori = 135 + np.round(np.random.uniform(low=-0.5,high=0.5) * 300) / 10
#             while new_ori == orientations[-1]:
#                 # choose from [120,150] with the precision of 0.1
#                 new_ori = 135 + np.round(np.random.uniform(low=-0.5,high=0.5) * 300) / 10
#             orientations.append(new_ori)
#         else:
#             orientations.append(orientations[-1])

#     orientations = np.array(orientations).reshape(batch_size, -1, 2)
#     changes = changes.reshape(batch_size, -1, 2)
#     # re-arrange for batches
#     temp_ori = []
#     temp_cha = []
#     for i in range(batch_size):
#         temp_ori.append(orientations[i,...])
#         temp_cha.append(changes[i,...])

#     orientations = np.concatenate(temp_ori, axis=1)
#     changes = np.concatenate(temp_cha, axis=1)
#     orientations = orientations.reshape(-1,2)
#     changes = changes.reshape(-1,2)

#     orientations = tf.cast(tf.convert_to_tensor(orientations), tf.float32)
#     changes = tf.cast(tf.convert_to_tensor(changes), tf.float32)

#     def gen_one_video(orientation):
#         tiled_img = make_drifting_grating_stimulus(moving_flag=False, image_duration=im_slice, cpd = 0.05, temporal_f = 2, theta = orientation, phase = None, contrast = 1.0)
#         # make it in [-intensity, intensity]
#         tiled_img = (tiled_img[...,None] - .5) * intensity / .5
#         # add an empty period before a period of real image for continuing classification
#         z1 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (pre_delay, 1, 1, 1))
#         z2 = tf.tile(tf.zeros_like(tiled_img[0,...])[None,...], (post_delay, 1, 1, 1))
#         video = tf.concat((z1, tiled_img, z2), 0)
#         return video, orientation

#     def _g():
#         for change, orientaion in zip(changes, orientations):
#             video1, orientation1 = gen_one_video(orientaion[0])
#             video2, orientation2 = gen_one_video(orientaion[1])

#             videos = tf.concat((video1, video2), 0)
#             spatial = lgn.spatial_response(videos)
#             firing_rates = lgn.firing_rates_from_spatial(*spatial)
#             # sample rate
#             # assuming dt = 1 ms
#             _p = 1 - tf.exp(-firing_rates / 1000.)
#             # _z = tf.cast(fixed_noise < _p, dtype)
#             if current_input:
#                 _z = _p * 1.3
#             else:
#                 _z = tf.cast(tf.random.uniform(tf.shape(_p)) < _p, tf.float32)
#             ground_truth = tf.cast(change, tf.float32)
#             label = tf.concat([tf.zeros(pre_chunks)] + [ground_truth[0]*tf.ones(resp_chunks)] + [tf.zeros(post_chunks)] +\
#                 [tf.zeros(pre_chunks)] + [ground_truth[1]*tf.ones(resp_chunks)] + [tf.zeros(post_chunks)],axis=0)
#             weight = tf.concat([0.0*tf.ones(pre_chunks)] + [tf.ones(resp_chunks)] + [0.0*tf.ones(post_chunks)] +\
#                                [0.0*tf.ones(pre_chunks)] + [tf.ones(resp_chunks)] + [0.0*tf.ones(post_chunks)], axis=0)
#             # for plotting, label the image when it holds on
#             image_label1 = tf.concat([tf.zeros(int(pre_delay/chunk_size))] + [orientation1*tf.ones(int(im_slice/chunk_size))] + [tf.zeros(int(post_delay/chunk_size))],axis=0)
#             image_label2 = tf.concat([tf.zeros(int(pre_delay/chunk_size))] + [orientation2*tf.ones(int(im_slice/chunk_size))] + [tf.zeros(int(post_delay/chunk_size))],axis=0)
#             image_labels = tf.concat([image_label1,image_label2],axis=0)
#             yield _z, label, image_labels, weight

#     output_dtypes = (tf.float32, tf.int32, tf.float32, tf.float32)
#     # when using generator for dataset, it should not contain the batch dim
#     output_shapes = (tf.TensorShape((seq_len, 17400)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)))
#     data_set = tf.data.Dataset.from_generator(_g, output_dtypes, output_shapes=output_shapes).map(lambda _a, _b, _c, _d:
#                 (tf.cast(_a, tf.float32), tf.cast(_b, tf.int32), tf.cast(_c, tf.float32), tf.cast(_d, tf.float32)))
#     return data_set

# def generate_evidence_accumulation(path, batch_size, seq_len=700, pause=200, n_cues=7, cue_len=30, interval_len=40, recall_len=80,
#         n_examples_per_epoch=100):
#     assert seq_len % 50 == 0
#     n_chunks_t = (seq_len - pause) // 50
#     n_chunks_p = pause // 50
#     with open(path, 'rb') as f:
#         firing_rates = pkl.load(f)
#     np_resting = firing_rates['resting'].astype(np.float32)
#     np_stimuli = np.stack((firing_rates['left'], firing_rates['right']), 0).astype(np.float32)
#     np_stimuli = np.tile(np_stimuli[:, None], (1, cue_len, 1))
#     np_stimuli = np.concatenate((np_stimuli, np.tile(np_resting[None, None], (2, interval_len - cue_len, 1))), 1)
#     np_recall = firing_rates['recall'].astype(np.float32)
#     with tf.device('/cpu'):
#         resting = tf.Variable(np_resting, trainable=False)
#         stimuli = tf.Variable(np_stimuli, trainable=False)
#         recall = tf.Variable(np_recall, trainable=False)

#     def gen_seq(_):
#         stim_id = tf.cast(tf.random.uniform((batch_size, n_cues)) * 2, tf.int32)
#         t_label = tf.cast(tf.reduce_mean(tf.cast(stim_id, tf.float32), 1) > .5, tf.int32)
#         t_label = tf.concat((
#             tf.zeros((batch_size, n_chunks_t - 1), tf.int32),
#             t_label[..., None], tf.zeros((batch_size, n_chunks_p), tf.int32)), -1)
#         t_w = tf.concat((
#             tf.zeros((batch_size, n_chunks_t - 1)), tf.ones((batch_size, 1)),
#             tf.zeros((batch_size, n_chunks_p))), -1)
#         t_stim = tf.gather(stimuli, stim_id, axis=0)
#         t_stim = tf.reshape(t_stim, (batch_size, interval_len * n_cues, -1))
#         t_pause = tf.tile(resting[None, None], (batch_size, seq_len - pause - n_cues * interval_len - recall_len, 1))
#         t_pause_2 = tf.tile(resting[None, None], (batch_size, pause, 1))
#         t_recall = tf.tile(recall[None, None], (batch_size, recall_len, 1))
#         t_task = tf.concat((t_stim, t_pause, t_recall, t_pause_2), 1)

#         t_task = 1 - tf.exp(-t_task / 1000.)
#         return t_task * 1.3, t_label, t_label, t_w

#     data_set = tf.data.Dataset.from_tensor_slices([0]).map(gen_seq).repeat(n_examples_per_epoch)
#     return data_set

# def generate_evidence_accumulation_via_LGN(file_name, seq_len=600, pause=250, n_cues=5, cue_len=50, interval_len=10, recall_len=50, post_chunks=0):

#     lgn = lgn_module.LGN()
#     assert seq_len % 50 == 0
#     assert seq_len == pause + n_cues*(cue_len + interval_len) + recall_len
#     n_chunks = seq_len // 50

#     f = h5py.File(file_name, 'r')
#     left_cue = f['left_cue'][()]
#     right_cue = f['right_cue'][()]
#     gap = f['gap'][()]
#     recall = f['recall'][()]
#     f.close()
#     left_cue = np.tile(left_cue[None,...,None], [cue_len,1,1,1])
#     right_cue = np.tile(right_cue[None,...,None], [cue_len,1,1,1])
#     gap_between_cues = np.tile(gap[None,...,None], [interval_len,1,1,1])
#     left_cue = np.concatenate((left_cue, gap_between_cues),axis=0)
#     right_cue = np.concatenate((right_cue, gap_between_cues),axis=0)
#     cues = tf.Variable(tf.stack((left_cue,right_cue),axis=0), trainable=False)

#     recall = np.tile(recall[None,...,None], [recall_len,1,1,1])
#     delay = np.tile(gap[None,...,None], [pause,1,1,1])


#     def gen_seq():
#         while True:
#             stim_id = tf.cast(tf.random.uniform((n_cues,)) * 2, tf.int32)
#             t_label = tf.cast(tf.reduce_mean(tf.cast(stim_id, tf.float32), 0) > .5, tf.int32)
#             t_label = tf.concat((tf.zeros(n_chunks - 1, tf.int32), t_label[..., None]), -1)
#             t_w = tf.concat((tf.zeros(n_chunks - post_chunks-1,), tf.ones(1), tf.zeros(post_chunks,)), -1)
#             t_stim = tf.reshape(tf.gather(cues, stim_id, axis=0), [-1,120,240,1])
#             t_task = tf.cast(tf.concat((t_stim, delay, recall), 0),tf.float32)
#             spatial = lgn.spatial_response(t_task)
#             firing_rates = lgn.firing_rates_from_spatial(*spatial)
#             _p = 1.3*(1 - tf.exp(-firing_rates / 1000.))
#             image_label = tf.concat([stim_id, tf.cast(tf.zeros(int((recall_len + pause + 50)/50)),tf.int32)],axis=0) # 50 is chunk size; stim_id span on 60*5 ms (not 50 ms chunk) so I conpensate it with an extra dummy zeros
#             yield _p, t_label, image_label, t_w

#     output_dtypes = (tf.float32, tf.int32, tf.int32, tf.float32)
#     output_shapes = (tf.TensorShape((seq_len, 17400)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)), tf.TensorShape((n_chunks)))
#     data_set = tf.data.Dataset.from_generator(gen_seq, output_dtypes, output_shapes=output_shapes).map(lambda _a, _b, _c, _d:
#                 (tf.cast(_a, tf.float32), tf.cast(_b, tf.int32), tf.cast(_c, tf.int32), tf.cast(_d, tf.float32)))
#     return data_set

def main():
    pass

if __name__ == '__main__':
    main()
