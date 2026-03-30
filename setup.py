from setuptools import setup, find_packages

setup(
    name="egoadapt",
    version="0.1.0",
    description="EgoAdapt: Adaptive Multisensory Distillation and Policy Learning "
                "for Efficient Egocentric Perception (ICCV 2025) — fixed reproduction",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.13",
        "torchvision",
        "torchaudio",
    ],
    extras_require={
        "dev": ["pytest", "black", "isort"],
    },
)
