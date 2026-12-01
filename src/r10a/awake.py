"""Human choice biases live only until NREM; verified experience is separate."""
from pathlib import Path
import threading

_values={}
_lock=threading.RLock()

def memory(path):
    key=str(Path(path).resolve())
    with _lock:return _values.setdefault(key,{})

def forget(path):
    # Clear in place: active learners may hold the same mapping.
    with _lock:memory(path).clear()
