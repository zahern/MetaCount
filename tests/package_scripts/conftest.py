"""Manual benchmark and recovery scripts moved out of the import package.

They run directly under ``__main__`` (several do real work or reconfigure JAX
at import time), so pytest must not collect them even though they keep their
historical ``test_`` file names.
"""

collect_ignore_glob = ["test_*.py"]
