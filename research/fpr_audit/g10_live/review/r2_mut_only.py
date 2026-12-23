# -*- coding: utf-8 -*-
import os, runpy, sys
os.environ["MUT_ONLY"] = sys.argv[1]
os.environ.setdefault("QR_RESEARCH_DIR", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.argv = ["mutants.py"] + sys.argv[2:]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mutants.py"), run_name="__main__")
