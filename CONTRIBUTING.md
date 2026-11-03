# Contributing to Dynamic Shells
We want to make contributing to this project as easy and transparent as
possible.

## Our Development Process
Dynamic Shells is the code of a research paper. This repository is updated with releases of our internal
development; we fix reported bugs, and we welcome pull requests that fix bugs or make the code easier to use.
Changes to the method itself (its terms, weights and schedules in `configs/recipe.yaml`) change the paper's
results, so we keep them for discussion in an issue first.

## Pull Requests
We actively welcome your pull requests.

1. Fork the repo and create your branch from `main`.
2. If you've changed APIs, update the documentation.
3. If you haven't already, complete the Contributor License Agreement ("CLA").

## Contributor License Agreement ("CLA")
In order to accept your pull request, we need you to submit a CLA. You only need
to do this once to work on any of Meta's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## Issues
We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

Meta has a [bounty program](https://bugbounty.meta.com/) for the safe
disclosure of security bugs. In those cases, please go through the process
outlined on that page and do not file a public issue.

## Coding Style
* 4 spaces for indentation rather than tabs
* 120 character line length
* One module per term: the math in `dynamic_shells/<group>/<leaf>.py`, its flags and hooks in that group's
  `modules.py` (see `docs/code.md`)

## License
By contributing to Dynamic Shells, you agree that your contributions will be licensed
under the LICENSE file in the root directory of this source tree.
