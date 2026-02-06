# EcoEvoDevox Project Memory

## Key Learnings

### JAX/Equinox Patterns
- **Params access**: When using `jax.flatten_util.ravel_pytree`, the reconstructed pytree preserves structure. Access via attributes (`params.w_forward`), not dict keys (`params['w_forward']`).
- **JIT fusion**: Fusing multiple JAX operations into a single `@jax.jit` decorated function dramatically reduces XLA dispatch overhead (40x speedup observed in evolutionary loop).
- **CUDA availability**: If CUDA unavailable, prefix commands with `JAX_PLATFORMS=cpu`.

### Codebase Architecture
- **Parallel systems**: New experiment types (like habituation) can be implemented as parallel systems without modifying core code. Just add new files + registry entries.
- **Registry pattern**: Components registered in `__init__.py` dicts, selected by string keys from YAML config.
- **State structures**: All use Flax `PyTreeNode` for JAX compatibility.

### Habituation Experiment (Feb 2026)
- Full implementation of Todd & Miller (1990) completed
- 420-run sweep matches paper's predictions (U-shaped curves, asymmetric ravine)
- Key files: `sequential.py`, `sequential_simulator.py`, `simple_recurrent.py`, `fitness_proportionate.py`
- Visualization scripts: `plot_sweep_surface.py`, `plot_sweep_heatmaps.py`

## Common Issues & Fixes
| Issue | Solution |
|-------|----------|
| `'Module' object is not subscriptable` | Use attribute access (`.attr`) not dict access (`['key']`) for Equinox modules |
| Slow evolutionary loop | JIT-compile entire generation step, not individual functions |
| CUDA not found | `JAX_PLATFORMS=cpu python ...` |

## File References
- Main CLAUDE.md: [CLAUDE.md](../../CLAUDE.md)
- Architectural patterns: [architectural_patterns.md](architectural_patterns.md)
- Habituation docs: [habituation_implementation_plan.md](habituation_implementation_plan.md)
