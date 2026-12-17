"""Exceptions shared across core modules."""


class StorageError(Exception):
    """A problem with the database or its schema."""


class MigrationError(StorageError):
    """A migration file is invalid or failed to apply."""


class SchemaTooNewError(StorageError):
    """The database was migrated by a newer memjoin; no downgrades."""

    def __init__(self, db_version: int, code_version: int) -> None:
        super().__init__(
            f"database schema v{db_version} is newer than this memjoin (v{code_version}); "
            "update memjoin"
        )
        self.db_version = db_version
        self.code_version = code_version


class MovedError(SchemaTooNewError):
    """The memory is on another machine now; this is the old one (`core.moving`)."""

    def __init__(self) -> None:
        StorageError.__init__(
            self, "this memory has moved to another machine: nothing is stored here any more"
        )


class NotYet(Exception):
    """The work can't be done now, through no fault of its own: the same work may succeed
    later (`db.is_temporary`)."""


class RecordNotFound(LookupError):
    """No record with that id."""


class InvalidOperation(ValueError):
    """The operation would break a memory rule; nothing was written."""
