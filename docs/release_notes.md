# Release Notes

## v1.0.0
### Breaking Changes
- renamed `adventure::Variable` to `adventure::Reverse` and the public header from `adventure/variable.hpp` to `adventure/reverse.hpp`
- renamed `Tape::backward()` to `Tape::compute_adjoints()`
- renamed `Tape::size()` to `Tape::get_num_nodes()`
- renamed the tape index macro and type from `ADVENTURE_INDEX_TYPE` and `adventure::index_t` to `ADVENTURE_TAPE_INDEX_TYPE` and `adventure::tape_index_t`
- renamed the internal derivative traversal API from `derivative()` to `write_derivatives()`
- removed the `ADVENTURE_SHALLOW_COPY` option
- removed internal edge merging and `EdgeWriter`
- removed `as_expr()` helper
- moved `parent_count` and all ops in `ops.hpp` to namespace `detail`
- renamed `StorageType` to `expression_storage_t` and moved to namespace `detail`
- made expression subexpression storage configurable with `ADVENTURE_STORE_SUBEXPRESSIONS_BY_REFERENCE`, which is enabled by default
- moved all operator overloads to free non-member functions

### Features
- added CMake options for forced inlining and thread-local global tape storage
- added support for storing expression subexpressions by reference or by value, defaults to references
- added version information macro definitions in `config.hpp`

## v0.2.3
### Documentation
- updated and extended documentation
- **Read the Docs**: Documentation is now available on [Read the Docs](https://adventure-autodiff.readthedocs.io/en/latest/). The Read the Docs site is generated using mkdocs with mkdoxy from the Doxygen output.

## v0.2.2
### Fixes
- remove `__attribute__((tls_model("initial-exec")))` from `ADVENTURE_THREAD_LOCAL`
### Misc
- fix automatic Zenodo DOI creation by adding a minimal .zenodo.json file

## v0.2.1
### Minor Fixes
- fixed some unused-parameter warnings that pop up when enabling `-Wextra`
- fixed `-Wunknown-pragmas` with gcc
### Misc
- added CFF citation file
- added ubuntu-26.04 CI pipeline and removed redundant dependency installation steps
- updated Google benchmark to v1.10.0
- updated googletest to v1.18.0
- moved additional compile/warning flags from global scope to unit test and benchmark scope

## v0.2.0
### Features
- **Support for multiple tapes**: You can now create tapes as you like and are no longer limited to the global static tape instance. The global static tape instance still exists for convenience but may be removed in future releases. Variables registered with different tape instances must not be mixed.
- **Tape re-evaluation**: Tapes can now be re-evaluated using different seeds. Re-evaluation using modified primal inputs is not supported.
