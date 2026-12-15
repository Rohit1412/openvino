from pathlib import Path
import openvino.tools
import sys
import unittest
tools = Path.cwd() / 'tools/benchmark_tool'
openvino.tools.__path__ = [str(tools/'openvino/tools'), *openvino.tools.__path__]
import openvino.tools.benchmark.main as bm
print(bm.__file__,flush=True)
assert Path(bm.__file__).is_relative_to(tools)
if sys.argv[1]=='test':
    tests = unittest.TestLoader().discover(str(tools/'unit_tests'))
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful())
sys.exit(bm.main() or 0)
