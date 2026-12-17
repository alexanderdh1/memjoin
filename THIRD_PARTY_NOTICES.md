# Third-party notices

memjoin borrows ideas and patterns from these projects. Each is credited again in a comment where it is used.

| Project | Licence | What memjoin takes | Where |
|---|---|---|---|
| [gitleaks](https://github.com/gitleaks/gitleaks), (c) 2019 Zachary Rice | MIT | secret patterns: AWS, GitHub, Anthropic, private-key block, JWT | `src/memjoin/core/checks.py` |
| [clawsouls/scan-rules](https://github.com/clawsouls/scan-rules) (SoulScan) | Apache-2.0 | instruction-override, shell and fetch patterns (SEC001–006/008, SEC030, SEC040, SEC042) | `src/memjoin/core/checks.py` |
| [pi-eta](https://github.com/alasano/house-of-pi) (`packages/pi-eta`) | MIT | the formulas for correcting estimates | `src/memjoin/core/calibration.py` |

Programs that `sysbackup` runs but doesn't include: [restic](https://github.com/restic/restic) (BSD-2-Clause) and [rclone](https://github.com/rclone/rclone) (MIT).
