"""Exclusive output-directory lock shared by the pipeline."""
import os, contextlib

class BusyOutputError(ValueError):
    pass

@contextlib.contextmanager
def output_lock(out):
    """OS-held lock: interrupted runs release it, concurrent resumes cannot write together."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.pipeline.lock').open('a+b') as handle:
        handle.seek(0)
        handle.write(b'0')
        handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise BusyOutputError('This output directory already has an active run; do not resume it concurrently') from None
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
