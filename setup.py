from setuptools import setup, find_packages

setup(
    name="ebgtrack",
    version="0.1.0",
    packages=find_packages(),
    package_data={"ebgtrack": ["configs/*.json"]},
    install_requires=[
        "numpy",
        "nibabel",
        "SimpleITK",
        "vtk",
        "termcolor",
        "pyvista",
        "pandas",        
        "scikit-learn",  
        "scipy",  
        "torch>=1.10.0", 
        "monai>=0.9.0",  
    ],   
    author="Francesco Correnti",
    author_email="francesco.correnti@meyer.it",
    description="A unified package for tracking fetal and neonatal brain growth using MRI data",
    keywords="brain, MRI, growth tracking, fetal, neonatal",
    classifiers=[
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
)