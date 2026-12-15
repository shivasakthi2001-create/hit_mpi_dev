import argparse
import ast
from pathlib import Path
import unittest

class AnalysisCliTests(unittest.TestCase):
    def test_interleaved_reduced_inputs(self):
        source = Path(__file__).resolve().parents[1] / 'tools' / 'mpi_analyze_reduced_ic.py'
        tree = ast.parse(source.read_text())
        parser = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parser')
        namespace = {'argparse': argparse, '__doc__': 'MPI analysis'}
        exec(compile(ast.Module(body=[parser], type_ignores=[]), str(source), 'exec'), namespace)
        args = namespace['parser']().parse_intermixed_args([
            'N32.h5', '--output', 'comparison', '--tile', '32',
            'N64.h5', '--spectra-only'])
        self.assertEqual(args.inputs, ['N32.h5', 'N64.h5'])
        self.assertTrue(args.spectra_only)
        self.assertEqual(args.output, 'comparison')

if __name__ == '__main__': unittest.main()
