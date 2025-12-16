# CLAUDE.md - AI Assistant Guide for PhysicsNeMo

## Project Overview

**NVIDIA PhysicsNeMo** (formerly Modulus) is an open-source deep-learning framework for building, training, fine-tuning, and inferring Physics AI models. It provides optimized implementations of physics-informed machine learning methods for AI4Science and engineering applications.

- **Package name**: `nvidia-physicsnemo`
- **Import**: `import physicsnemo`
- **Python**: >= 3.10
- **Primary dependency**: PyTorch >= 2.4.0
- **License**: Apache-2.0

## Repository Structure

```
physicsnemo/
├── physicsnemo/          # Main source code
│   ├── models/           # Neural network architectures (FNO, GNN, Diffusion, etc.)
│   ├── datapipes/        # Data loading and preprocessing pipelines
│   ├── distributed/      # Multi-GPU/node distributed training utilities
│   ├── deploy/           # Model deployment (ONNX export)
│   ├── launch/           # Training utilities (logging, checkpointing)
│   ├── metrics/          # Evaluation metrics
│   ├── utils/            # General utilities (capture, filesystem, etc.)
│   ├── registry/         # Model registry system
│   ├── active_learning/  # Active learning components
│   └── experimental/     # Experimental features (excluded from linting)
├── examples/             # Training recipes by domain
│   ├── cfd/              # Computational fluid dynamics
│   ├── weather/          # Weather/climate forecasting
│   ├── healthcare/       # Medical applications
│   ├── generative/       # Generative models
│   └── ...               # Other domains
├── test/                 # Unit tests (mirrors physicsnemo/ structure)
├── docs/                 # Documentation
└── .github/              # GitHub workflows and templates
```

## Key Components

### Models (`physicsnemo.models`)
All models inherit from `physicsnemo.Module` (extends `torch.nn.Module`):
- **Neural Operators**: FNO, DeepONet, DoMINO
- **Graph Neural Networks**: MeshGraphNet, GraphCast
- **Transformers**: Transolver, Pangu, Fengwu
- **Diffusion Models**: DDPM, CorrDiff, EDMPrecond
- **Others**: AFNO, DLWP, SwinRNN, Pix2Pix, UNet

**Important**: Model `__init__` arguments must be JSON-serializable for checkpoint saving/loading.

### Data Pipelines (`physicsnemo.datapipes`)
- `Datapipe` base class for custom data loaders
- Domain-specific pipelines: climate, benchmarks, GNN data, HEALPix

### Distributed Training (`physicsnemo.distributed`)
- `DistributedManager`: Initialize once per script with `DistributedManager.initialize()`
- Supports multi-GPU and multi-node training
- ShardTensor utilities for model parallelism

### Launch Utilities (`physicsnemo.launch`)
- `PythonLogger`, `LaunchLogger`: Logging with MLFlow/W&B integration
- `load_checkpoint`, `save_checkpoint`: Model persistence
- Hydra configuration support

## Development Workflow

### Setup
```bash
# Install with dev dependencies
pip install -e .[dev]

# Set up pre-commit hooks (REQUIRED)
pip install pre-commit
pre-commit install
```

### Running Tests
```bash
# Run all tests
pytest test/

# Run with coverage
make pytest
make doctest
make coverage

# Multi-GPU tests
pytest --multigpu-static   # Static initialization
pytest --multigpu-dynamic  # Dynamic initialization

# Get test data (NVIDIA internal)
export TEST_DATA_DIR=/path/to/data
make get-data
```

### Code Quality
```bash
# Format code
make black              # or: ruff format

# Run linter
make lint               # or: ruff check --fix

# Check docstrings
make interrogate

# Check license headers
make license
```

### Building
```bash
# Install locally
make install

# Build Docker containers
make container-deploy
make container-ci
```

## Code Style and Conventions

### Required License Header
Every Python file must start with:
```python
# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
```

### Linting Rules (Ruff)
- **Enabled**: flake8/pycodestyle (E), Pyflakes (F), flake8-bandit (S), isort (I), performance (PERF)
- **Ignored**: E501 (line length), S311 (random generators)
- **Excluded**: `docs/`, `physicsnemo/experimental/`
- Imports auto-fixed with `ruff check --fix`

### Documentation Requirements
- **99% docstring coverage required** (enforced by `interrogate`)
- Exceptions: `__init__`, private/semiprivate, magic methods, `forward`, `reset_parameters`, `extra_repr`, `MetaData`
- Include doctest examples where practical

### Commit Requirements
- **Sign-off required**: Use `git commit -s` (Developer Certificate of Origin)
- Link to GitHub issue
- Update `CHANGELOG.md`

## Testing Conventions

### Test File Organization
Tests mirror the source structure in `test/`:
```
test/
├── models/          # Model tests
├── datapipes/       # Datapipe tests
├── distributed/     # Distributed tests
├── utils/           # Utility tests
└── conftest.py      # Pytest configuration
```

### Handling Optional Dependencies
Use the `@import_or_fail` decorator to skip tests when dependencies are missing:
```python
from pytest_utils import import_or_fail

@import_or_fail("warp")
def test_warp_feature(pytestconfig):
    import warp
    # test code
```

### Multi-GPU Tests
Mark tests appropriately:
```python
@pytest.mark.multigpu_static   # Can use static DM initialization
@pytest.mark.multigpu_dynamic  # Requires dynamic DM initialization
```

## Example Training Pattern

```python
import hydra
from omegaconf import DictConfig
from physicsnemo.models.fno import FNO
from physicsnemo.distributed import DistributedManager
from physicsnemo.launch.logging import PythonLogger, LaunchLogger
from physicsnemo.launch.utils import load_checkpoint, save_checkpoint

@hydra.main(version_base="1.3", config_path=".", config_name="config.yaml")
def train(cfg: DictConfig):
    # Initialize distributed (call ONCE)
    DistributedManager.initialize()
    dist = DistributedManager()

    # Setup logging
    log = PythonLogger(name="my_model")
    LaunchLogger.initialize()

    # Create model on correct device
    model = FNO(...).to(dist.device)

    # Training loop
    for epoch in range(cfg.epochs):
        # ... training code
        pass

    # Save checkpoint
    save_checkpoint("checkpoint.pt", model, optimizer, scheduler)

if __name__ == "__main__":
    train()
```

## Common Patterns

### Creating a New Model
1. Inherit from `physicsnemo.Module`
2. Ensure `__init__` args are JSON-serializable
3. Add entry point in `pyproject.toml` under `[project.entry-points."physicsnemo.models"]`
4. Add tests in `test/models/`
5. Document with docstrings (99% coverage required)

### Converting PyTorch Models
```python
from physicsnemo.models.module import Module

# Convert existing torch.nn.Module to PhysicsNeMo Module
MyPhysicsNeMoModel = Module.from_torch(MyTorchModel)
```

## CI Pipeline Checks

All PRs must pass:
1. **format**: Code formatting (ruff format)
2. **lint**: Static analysis (ruff check, markdownlint)
3. **interrogate**: Docstring coverage (99%)
4. **license**: License header check
5. **pytest**: Unit tests
6. **doctest**: Docstring examples
7. **coverage**: Code coverage (60% minimum)

## Key Files for Reference

- `pyproject.toml`: Dependencies, build config, ruff settings
- `.pre-commit-config.yaml`: Pre-commit hook configuration
- `Makefile`: Common development commands
- `CONTRIBUTING.md`: Full contribution guidelines
- `examples/README.md`: Example index by domain
- `test/conftest.py`: Pytest fixtures and configuration

## Domain-Specific Examples

| Domain | Directory | Key Models |
|--------|-----------|------------|
| CFD | `examples/cfd/` | FNO, MeshGraphNet, DoMINO |
| Weather | `examples/weather/` | GraphCast, AFNO, DLWP, Pangu |
| Healthcare | `examples/healthcare/` | MeshGraphNet, FNO |
| Generative | `examples/generative/` | Diffusion models |
| Structural | `examples/structural_mechanics/` | MeshGraphNet |

## Notes for AI Assistants

1. **Always include license headers** in new Python files
2. **Run pre-commit** before suggesting commits: `pre-commit run -a`
3. **Check docstring coverage** after adding new functions/classes
4. **Use `physicsnemo.Module`** as base class for new models, not `torch.nn.Module`
5. **Initialize `DistributedManager` only once** at script entry point
6. **Update CHANGELOG.md** when making significant changes
7. **Link issues** in PR descriptions with "closes #123"
8. **Sign commits** with `-s` flag
9. **Examples use Hydra** for configuration - check for `config.yaml` files
10. **Experimental code** in `physicsnemo/experimental/` is excluded from linting
