# `project_dir` follows symbolic links

- **Problem**: `in_project()` resolved `..` and `~` but not links. A link inside a project dir that leads elsewhere made the `project-writes` rule approve, without a model or a human, a write that lands outside (external review, 2026-12-23).
- **Decision**: `os.path.realpath` on the path and on each project dir. A path is judged by where it leads; the part that does not exist yet is kept, so creating a file still matches.
- **Consequence**: a file of the project that is itself a link to another place (a `CLAUDE.md` kept in a dotfiles repository) no longer matches the rule and goes down the chain. Add its real directory to `project_dirs` to approve it again.
- **Limit**: links are read on sup7's machine when it decides. A mesh on another host, or a link changed between the decision and the call, is not covered.
- **Where**: `in_project` in `src/sup7/rules.py`; `test_project_dir_follows_symlinks` in `tests/test_rules.py`.
