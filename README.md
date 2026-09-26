# adventure - A Minimal Automatic Differentiation Library for C++

[![CI](https://github.com/buech/adventure/actions/workflows/ci-linux.yml/badge.svg)](https://github.com/buech/adventure/actions/workflows/ci-linux.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22991133.svg)](https://doi.org/10.5281/zenodo.22991133)

adventure is a fast and lightweight C++20 library providing forward- and
reverse-mode automatic differentiation using expression templates.

## Features
- first-order reverse-mode derivatives using Jacobi tapes
- first-order forward-mode derivatives including vector mode
- expression templates
- thread-local tapes
- header-only
- C++20

## Quick Start
### Forward
Include `adventure/forward.hpp` and use the `adventure::Forward` API:

```cpp
#include <iostream>

#include "adventure/forward.hpp"

namespace ad = adventure;

int main() {
  ad::Forward<double> x(2.0);
  x.grad()[0] = 1.0;

  ad::Forward<double> y = x * x;

  double dy = y.grad()[0]; // gradient dy/dx

  std::cout << "y.grad()[0] = " << dy << std::endl;
}
```

### Reverse
Include `adventure/reverse.hpp` and use the `adventure::Reverse` API:

```cpp
#include <iostream>

#include "adventure/reverse.hpp"

namespace ad = adventure;

int main() {
  auto &tape = ad::get_tape<double>();
  ad::Reverse<double> x(2.0);

  tape.register_input(x);
  ad::Reverse<double> y = x * x;
  tape.register_output(y);

  y.grad() = 1.0;          // seed output
  tape.compute_adjoints();
  double dx = x.grad();    // gradient dy/dx

  std::cout << "x.grad() = " << dx << std::endl;
}
```

Visit [Read the Docs](https://adventure-autodiff.readthedocs.io/en/latest/) for
the full documentation.

## Building and Running Tests and Benchmarks
### Build
Configure and build in a separate directory:

```bash
cmake -S . -B build
cmake --build build
```

### Unit Tests
After building, run the tests with `ctest`:

```bash
ctest --test-dir build --output-on-failure
```

### Benchmarks
Benchmarks are optional but enabled by default. After building, run the
benchmark executables in `build/benchmarks/` (e.g. `benchmark_ad`).

### Documentation
Documentation uses Doxygen and [mkdocs](https://www.mkdocs.org/) with
[mkdoxy](https://mkdoxy.kubaandrysek.cz/) to generate Markdown files from the
Doxygen output and can be built by running
```bash
mkdocs build
```
from the root of the repository. This will build the documentation site under
`site/`.

Pure Doxygen can be built using
```bash
cmake --build build --target doc
```
which will put the documentation into `build/docs/`.

## License
adventure is licensed under the Apache License, Version 2.0 (see
[LICENSE-APACHE](LICENSE-APACHE)), or, at your option, the MIT License (see
[LICENSE-MIT](LICENSE-MIT)).
