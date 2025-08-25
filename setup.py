from setuptools import setup, find_packages

setup(
    name="rl_algorithms",
    version="0.1.0",
    packages=find_packages(include=['algorithms', 'algorithms.*', 'lunar_lander', 'lunar_lander.*']),
    install_requires=[
        "gymnasium==1.1.1",
        "box2d-py==2.3.8",
        "numpy",
        "tensorflow",  # For TensorBoard
        "torch",     # For TensorBoard SummaryWriter
    ],
    python_requires=">=3.7",
)
