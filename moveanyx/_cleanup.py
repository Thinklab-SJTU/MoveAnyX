"""Run independent cleanup steps while preserving the primary error."""


def cleanup_all(*actions, primary=None):
    error = primary
    for action in actions:
        try:
            action()
        except Exception as failure:
            if error is None:
                error = failure
            elif failure is not error:
                error.add_note(f"Cleanup also failed: {failure!r}")
    if primary is None and error is not None:
        raise error
