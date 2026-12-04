# Isolated random stream contract

`ingot.simulation.random_streams.RandomStreamSpec` is an immutable, unwired Gaussian stream specification. Its supported algorithm is `numpy-pcg64-step-factor-path-v1`: NumPy `Generator(PCG64(seed)).standard_normal((factor_count, base_path_count))` is called once for each step. Factors follow the declared `factor_order`; path IDs are contiguous from zero. Antithetic paths append the negatives of the first `ceil(path_count/2)` draws, then truncate to the declared count. This matches the existing simulator's PCG64 draw order for a fixed grid and factor layout.

`draws(path_start, path_count)` returns read-only arrays shaped `(steps, factors, selected_paths)`. Every request replays the same complete stream before selecting its path interval. Chunk boundaries and request order therefore preserve values, while each chunk costs a full replay. Changing seed, step count, factor order, or total path count defines a different stream.

The pinned PythonORE source at `e2dff507ce68d30a8f23aa067f4a7112270bf635` constructs `SobolBrownianGenerator` with QuantLib's Sobol direction integers and Brownian bridge ordering in `src/pythonore/compute/lgm.py`. This module does not implement that algorithm or claim Sobol sequence parity. Unsupported names fail at construction. No simulation entry point is wired to this module yet.
