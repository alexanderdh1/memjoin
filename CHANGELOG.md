# Changelog

One line per change a user notices, newest first.

## 0.2.0 (2026-12): the first public version

- memjoin as it runs every day for its author: the session card, the per-prompt hints, nightly consolidation with `memjoin revert`, levels with their evidence, measured task times with corrected estimates, `memjoin forget`, and the `sysbackup` command.
- The estimate correction can be switched off with `[estimates] correct = false` in `config.toml`. Time is still measured.
- Several machines sharing one memory through `memjoin serve` is included but hasn't been tried on a real server yet.
