"""Independent R10 knowledge entrypoint; never starts the desktop application."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from r10a.knowledge_cli import main

if __name__=='__main__':main()
