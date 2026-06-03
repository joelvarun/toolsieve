from setuptools import setup, find_packages

setup(
    name="toolsieve",
    version="0.1.0",
    description="Dynamic tool definition pruning for LLM agents",
    author="Joshua Nishanth Tarun A",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "tiktoken>=0.5.0",
    ],
    extras_require={
        "benchmark": ["matplotlib>=3.7.0", "numpy>=1.24.0"],
    },
)
