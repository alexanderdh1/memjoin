"""sysbackup: one encrypted off-machine backup for every data folder of the system.

A part of its own (design "The system backup"): stdlib only, it imports nothing from
`memjoin` and `memjoin` imports nothing from it, so it can move to `hub` as a folder.
It drives restic (and, through restic, rclone) as external programs found on PATH.
"""

__version__ = "0.1.0"
