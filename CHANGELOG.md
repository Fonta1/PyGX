# Changelog

All notable changes to PyGX are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

## [2.1.0] - 2026-12-09

### Added
- KernelSHAP explainer (`KernelShap`): node-level Shapley values via the constrained KernelSHAP regression, with subsets sampled from the Shapley kernel; absent nodes have their features set to zero. Validated against exact Shapley values on a small graph.
- `explain.masking.build_masked_batch`: batches masked copies of a graph for
  perturbation-based explainers.
- Example notebook `kernel_shap_example.ipynb`: compares KernelSHAP with the other
  explainers on the `Example_HO_1` model (plausibility and an example graph).
- A commented-out `KernelShap` entry in the experiment configs.
- KernelSHAP in the README's list of explainability methods.

### Changed
- `LocalExplainer` moved to `explain.base` (still importable from `explain.localExplainers`).
- The `Example_HO_1` explanations (`expl.pt`) were regenerated with all explainers, including KernelSHAP. They were computed with the pooling fix from v2.0.0.
- The example notebooks were rerun on the regenerated explanations; their outputs and figures differ from v2.0.0.
- LICENSE and README clarify the copyright of the code up to v1.0.0 and of later changes.

### Fixed
- Explaining a GPU-trained model on a CPU-only machine failed: the explanation generator and the example notebooks now load checkpoints with `map_location`.


## [2.0.0] - 2026-11-20

### Added
- Test suite (pytest) covering models, discretizers, data splits and training steps.
  Runs on CPU in seconds, without a GPU or W&B.
- `build_model`: a single function that builds a model from a grid-search config,
  used by both the trainer and the explanation generator.
- `requirements-test.txt`: minimal CPU-only dependencies for running the tests.
- Continuous integration with GitHub Actions: Ruff and pytest run on every push and pull request.
- README section "Supported options per model".

### Changed
- `TopPercK` now keeps `ceil(n × topK)` nodes instead of `floor(n × topK)`, so a 
  non-zero fraction always selects at least one node. Explanation metrics that use
  `TopPercK` (e.g. fidelity) can differ from v1.0.0.
- `GraphConvCheb` and `GraphConvARMA` now raise a `ValueError` for `dropout > 0` or
  `graphNorm=True`, because their iterations are not separate layers. Previously these
  options were silently ignored.
- Unknown activation functions (`aF`) now raise a `ValueError`. Previously any value
  other than `Tanh` silently fell back to `ReLU`.
- Initial weights of `GraphConvCheb` and `GraphConvARMA` differ from v1.0.0 for the
  same random seed.

### Fixed
- Dropout was never applied: setting `dropout > 0` created no dropout layers.
- `GraphConvCheb` and `GraphConvARMA` ignored the `pooling` option and always used sum pooling.
- The explanation generator rebuilt models without the `pooling` option, so models
  trained with mean pooling were explained as sum-pooling models.
- Validation and test losses were logged at twice their real value.
- Discretizers (`TopPercK`, `PerfectK`, `LargestExplanationK`) selected every node
  when asked to select none, e.g. for an empty ground truth.

### Known issues
- Cached data splits do not depend on the dataset's contents: if a dataset changes
  but keeps the same root and split settings, the old splits are loaded silently.
- Requires PyTorch Geometric 2.3.x; newer versions reject the `train_data` argument
  that the trainer passes to every model.

## [1.0.0] - 2026-11-17

Final version of PyGX at the end of the Ph.D., as used for the thesis.

[Unreleased]: https://github.com/Fonta1/PyGX/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/Fonta1/PyGX/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/Fonta1/PyGX/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/Fonta1/PyGX/releases/tag/v1.0.0