from setuptools import setup, find_packages

setup(
    name="floor-plan-analyzer",
    version="0.1.0",
    description="AI-powered floor plan void detection and area calculation",
    author="Your Team",
    author_email="your-email@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "segmentation-models-pytorch>=0.3.3",
        "fiftyone>=0.21.0",
        "opencv-python>=4.8.0",
        "albumentations>=1.3.0",
        "PyMuPDF>=1.23.0",
        "easyocr>=1.7.0",
        "shapely>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.7.0",
            "flake8>=6.0.0",
            "isort>=5.12.0",
        ],
    },
)
