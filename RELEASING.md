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

For PyPI, use a project-scoped API token as the Twine password with username `__token__`.

```text
python -m twine upload dist/fnsga_selector-0.2.0-py3-none-any.whl dist/fnsga_selector-0.2.0.tar.gz
```

For Anaconda.org, install the current client in a publishing environment and run the following commands one at a time. The browser login supports **Continue with Google**. The second login authorizes package uploads. Check the account shown by `whoami` before uploading to its public channel.

```text
python -m pip install --upgrade anaconda-client
anaconda login
anaconda org login
anaconda org whoami
anaconda org upload --label main ../conda-output/noarch/fnsga-selector-0.2.0-pyh4616a5c_0.conda
```

Use the exact filename printed by rattler-build. Check that the file appears under the package's **Files** tab on Anaconda.org. To test the release, create a fresh environment with the publishing channel and conda-forge.

[PyPI publishing guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/) · [Anaconda.org package uploads](https://anaconda.com/docs/anaconda-org/maintainer-guide/upload-packages)
