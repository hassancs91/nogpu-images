"""NoGPU Images: AI pictures made on the processor alone. Start it with: python -m nogpu_images"""

import logging

__version__ = "1.0.0"
# until the app sets up its log file, nothing of the log is printed
logging.getLogger("nogpu_images").addHandler(logging.NullHandler())
