# Default intensity stats from the TAP-CT model card
DEFAULT_MEAN = -86.8086
DEFAULT_STD = 322.6347
DEFAULT_CLIP: tuple[float, float] = (-1008.0, 822.0)

EMBED_DIM = 768
PATCH_SIZE = (4, 8, 8)  # TAP-CT native patch size (depth, height, width)
MODEL_WINDOW_Z = 12
STRIDE_Z = 4
SCALES = [0.5, 1, 2, 4]
N_DEPTH_BINS = 4
SUBGRID_SHAPE = (16, 16, 16)  # resize target (matches training)
TARGET_XY = 224

SPECTRE_MM_XY = 128.0
SPECTRE_MM_Z = 128.0  # 64 voxels × 2 mm/voxel
SPECTRE_CROP_SIZE = (128, 128, 64)  # (X, Y, Z) in RAS at (1, 1, 2) mm
SPECTRE_TARGET_SPACING = (1.0, 1.0, 2.0)  # (sx, sy, sz) in RAS
SPECTRE_HU_MIN = -1000.0
SPECTRE_HU_MAX = 1000.0
