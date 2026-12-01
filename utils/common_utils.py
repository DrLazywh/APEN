import logging
import os


def select_cuda_devices(gpu_ids):
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids


def get_logger(level_print, level_save, path_file, name_logger="logger"):
    logger = logging.getLogger(name_logger)
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    for handler, level in (
        (logging.FileHandler(path_file), level_save), (logging.StreamHandler(), level_print),
    ):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
