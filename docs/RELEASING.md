# Releasing

A version is published by pushing its tag: `.github/workflows/release.yml`
then builds the package and publishes it on PyPI, and once it is there creates
the GitHub release with the changelog's entry and pushes the image to ghcr.io.
Each of these is a job of its own: one that fails leaves the others as they
are.

## Once, before the first release

1. On [pypi.org](https://pypi.org), with the maintainer's account: Your
   projects, Publishing, "Add a new pending publisher": PyPI project name
   `whenframe`, owner `qthullie`, repository `whenframe`, workflow
   `release.yml`, environment `pypi`. PyPI then trusts that workflow for that
   project, and no token is stored anywhere.
2. On GitHub: Settings, Environments, New environment `pypi`. Requiring a
   reviewer there makes every release wait for a click.
3. The image's package, `whenframe` on the GitHub profile: in its Package
   settings, Manage Actions access must give the repository `whenframe` the
   Write role (a package first pushed from elsewhere has none, and the push
   is denied), and its visibility must be public, so that `docker pull`
   works without logging in.

## Each release

1. The version in `whenframe/__init__.py` (the package reads it from there).
2. Its entry in `CHANGELOG.md`, headed `## 0.2.0` with the version alone: the
   workflow refuses a tag without one.
3. `ruff check .`, `ruff format --check .`, `mypy` and `pytest`, then commit,
   then:

```bash
git tag v0.2.0
git push origin v0.2.0
```

A version cannot be published twice on PyPI: a mistake found after the push
is fixed by the next version.

Once the image's package on ghcr.io is public (step 3 above), the Docker
lines of the README and of docs/TUTORIAL.md can become
`docker pull ghcr.io/qthullie/whenframe`.

## A release that stopped halfway

Once what stopped it is fixed (the image's access to its package, say), "Re-run
failed jobs" on the tag's run runs the jobs that failed, and those alone.

A tag pushed before the jobs were split, or whose run is gone, is finished
from Actions, Release, "Run workflow", with the version's tag (`v0.3.0`): the
workflow builds that tag again and finishes its release. What is already
published is left as it is: the files already on PyPI, and the GitHub
release if it exists.
