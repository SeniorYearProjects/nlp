import functools

import torch


@functools.cache
def amp_dtype() -> torch.dtype:
    """bfloat16 on GPUs with native support (Ampere and newer, such as the A100); float16 on older ones (T4, P100),
    where bfloat16 is emulated and slow. float16 training needs loss scaling, which train.py adds."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16
