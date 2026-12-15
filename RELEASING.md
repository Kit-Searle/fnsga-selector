# Build and publish a release

Run commands from the package directory containing `pyproject.toml`. Use a fresh Python 3.11+ environment. Set the release version in `pyproject.toml` and `recipe/recipe.yaml`. Use a new version for each PyPI release and increment the conda build number for a recipe-only rebuild.

## Build and test PyPI distributions

The included GitHub Actions workflow runs when this package directory is the root of a GitHub repository. It builds the wheel on Linux, Windows and macOS and tests a conda build on Linux.

```text
python -m pip install build twine
python -m build
python -m twine check --strict dist/fnsga_selector-0.2.0-py3-none-any.whl dist/fnsga_selector-0.2.0.tar.gz
```

The default build creates a source distribution and builds the wheel from it. In a fresh environment install the wheel and run the tests from the source tree. For version 0.2.0 the commands are

```text
python -m pip install "dist/fnsga_selector-0.2.0-py3-none-any.whl[test]"
python -m pytest -q tests
```

## Build and test the conda package

Install the conda builder with `conda install -c conda-forge rattler-build`. Set the output directory outside the package source tree. The recipe builds a noarch Python package and runs the core tests in a fresh environment.

```text
rattler-build build --recipe recipe/recipe.yaml -c conda-forge --no-include-recipe --output-dir ../conda-output
```

## Upload the reviewed files

When ready, use a PyPI account authorized for the project and an Anaconda.org account authorized for the target channel. Twine accepts a PyPI API token as its password with username `__token__`. The Anaconda CLI prompts for credentials at login. Use a clean dist directory containing only the intended release.

```text
python -m twine upload dist/fnsga_selector-0.2.0-py3-none-any.whl dist/fnsga_selector-0.2.0.tar.gz
anaconda login
anaconda upload --user YOUR_CHANNEL ../conda-output/noarch/fnsga-selector-0.2.0-pyh4616a5c_0.conda
```

Use the exact filename printed by rattler-build for the upload. Install the released package using `python -m pip install fnsga-selector==0.2.0` or `conda install --override-channels -c YOUR_CHANNEL -c conda-forge fnsga-selector=0.2.0`.

[PyPI publishing guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/) · [Anaconda.org package uploads](https://www.anaconda.com/docs/tools/anaconda-org/user-guide/packages/uploading-packages)
