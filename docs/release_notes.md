# Release Notes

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
