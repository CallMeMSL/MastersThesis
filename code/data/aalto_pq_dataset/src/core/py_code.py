import binascii

import numpy as np


def hex_string_to_array(hex_string: str, num_features: int) -> np.ndarray:
    return np.frombuffer(binascii.unhexlify(hex_string)).reshape(-1, num_features).astype(np.float32)
