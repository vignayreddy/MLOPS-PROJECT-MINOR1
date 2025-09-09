from setuptools import setup,find_packages # type: ignore

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="MLOPS-MINOR1",
    version="0.1",
    author="Vignay Reddy",
    packages=find_packages(),
    install_requires=requirements,

)
