import io
import os

from setuptools import find_packages, setup

NAME = "ygoai"
IMPORT_NAME = "ygoai"
DESCRIPTION = "TPU-scale imperfect-information RL, belief modeling, and PIMC tree search for modern TCGs in pure JAX/Flax/Optax."
URL = "https://github.com/WarmyWind/YGOAI"
AUTHOR = "WarmyWind (built upon ygo-agent by Hastur)"
REQUIRES_PYTHON = ">=3.10.0"

REQUIRED = [
    "numpy<2",
    "flax>=0.8.5",
    "optax>=0.2.5",
    "tyro",
    "scipy",
    "rich",
    "tqdm",
    "dm-env",
    "gymnasium",
    "optree",
]

here = os.path.dirname(os.path.abspath(__file__))
try:
    with io.open(os.path.join(here, "README.md"), encoding="utf-8") as f:
        long_description = "\n" + f.read()
except FileNotFoundError:
    long_description = DESCRIPTION

about = {}
with open(os.path.join(here, IMPORT_NAME, "_version.py"), encoding="utf-8") as f:
    exec(f.read(), about)

setup(
    name=NAME,
    version=about["__version__"],
    description=DESCRIPTION,
    long_description=long_description,
    long_description_content_type="text/markdown",
    author=AUTHOR,
    python_requires=REQUIRES_PYTHON,
    url=URL,
    packages=find_packages(include=["ygoai*"]),
    install_requires=REQUIRED,
    license="MIT",
)
