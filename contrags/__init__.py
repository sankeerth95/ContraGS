"""ContraGS: training 3D Gaussian splats with a color codebook and 16-bit storage."""

import os

# The default in current Triton versions. Setting it avoids a warning.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
